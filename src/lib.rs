//! Fast, cross-platform scene-cut detection library driven by an FFmpeg subprocess.
//!
//! `framecut` can be used both as a CLI (`cargo install framecut`) and as a Rust
//! library crate for Computer Vision, automated video editing, and ML pipelines.
//!
//! # High-level usage
//!
//! ```no_run
//! use std::path::Path;
//! use framecut::{detect_scenes, DetectionOptions};
//!
//! let opts = DetectionOptions::default();
//! let result = detect_scenes(Path::new("video.mp4"), &opts, None)?;
//! for scene in &result.scenes {
//!     println!(
//!         "scene {}: {:.3}s -> {:.3}s (frame {}..{})",
//!         scene.index, scene.start_pts, scene.end_pts, scene.start_frame, scene.end_frame
//!     );
//! }
//! # Ok::<(), framecut::FramecutError>(())
//! ```
//!
//! # Cargo features
//!
//! * `cli` (default): the `framecut` program. Library users can leave out its
//!   dependencies with `default-features = false`.
//! * `webp-lossy` (default): lossy WebP output through libwebp.

pub mod decoder;
pub mod detector;
pub mod error;
pub mod exporter;
pub mod progress;

use std::path::Path;
use std::sync::mpsc;
use std::thread;

use rayon::prelude::*;

use decoder::{DecodedFrame, FfmpegTools, FrameStream, VideoInfo};
use detector::{
    laplacian_variance, scene_score, Cut, DetectorConfig, FrameFeatures, ScoreParts, ShotDetector,
};
use error::Result;
use exporter::SceneJob;

pub use error::FramecutError;
pub use progress::ProgressReporter;

/// Frames handed from the decoder thread to the analysis stage at once.
const BATCH_SIZE: usize = 64;
/// Batches buffered between decoding and analysis.
const BATCH_QUEUE: usize = 4;

/// Configuration for the scene-detection pass.
#[derive(Debug, Clone)]
pub struct DetectionOptions {
    pub tools: FfmpegTools,
    /// Hybrid score (`0.0..=1.0`) a frame must reach to start a new scene.
    pub threshold: f32,
    /// Sensitivity (`0.0..=1.0`) for gradual transitions such as fades and dissolves
    /// (`0.0` disables gradual-transition detection; higher values detect subtler or slower transitions).
    pub transition_sensitivity: f32,
    /// Minimum scene duration in seconds.
    pub min_scene_len: f64,
    /// Maximum flash duration in seconds (`0.0` disables flash suppression).
    pub flash_len: f64,
    /// Weight of the color-histogram term (`0.0..=1.0`); block-SAD gets `1.0 - hist_weight`.
    pub hist_weight: f32,
    /// Width of the low-resolution stream used for detection.
    pub analysis_width: u32,
    /// Candidate frames after each cut evaluated for sharpness (`1` disables).
    pub sharpest_window: u32,
    /// Optional start timestamp in seconds (`None` starts from the beginning).
    pub start_time: Option<f64>,
    /// Optional end timestamp in seconds (`None` analyzes until the end).
    pub end_time: Option<f64>,
}

impl Default for DetectionOptions {
    fn default() -> Self {
        Self {
            tools: FfmpegTools {
                ffmpeg: "ffmpeg".into(),
                ffprobe: "ffprobe".into(),
                hwaccel: false,
            },
            threshold: 0.32,
            transition_sensitivity: 0.5,
            min_scene_len: 0.5,
            flash_len: 0.2,
            hist_weight: 0.5,
            analysis_width: 320,
            sharpest_window: 3,
            start_time: None,
            end_time: None,
        }
    }
}

/// Output of the detection pass.
#[derive(Debug, Clone)]
pub struct DetectionResult {
    pub info: VideoInfo,
    pub analysis_width: u32,
    pub analysis_height: u32,
    pub total_frames: u64,
    pub scenes: Vec<SceneJob>,
}

/// Raw output of frame-level analysis before grouping into scenes.
struct Analysis {
    pts: Vec<f64>,
    /// Sharpness of every frame; empty when the sharpness window is 1.
    sharpness: Vec<f64>,
    /// Indices of the source keyframes, in increasing order.
    keyframes: Vec<u64>,
    cuts: Vec<Cut>,
}

/// Probes `input`, runs the low-resolution shot-boundary detection pass, and
/// returns the detected scenes with exact frame indices and timestamps.
///
/// `progress` is told how many frames have been analyzed; it can be a closure such
/// as `Some(&|frames| println!("+{frames}"))`, or `None` to run silently.
pub fn detect_scenes(
    input: &Path,
    opts: &DetectionOptions,
    progress: Option<&dyn ProgressReporter>,
) -> Result<DetectionResult> {
    if !input.is_file() {
        return Err(FramecutError::InputNotFound(input.to_path_buf()));
    }

    let info = decoder::probe(&opts.tools, input).map_err(|source| FramecutError::Probe {
        path: input.to_path_buf(),
        source,
    })?;
    detect_scenes_with_info(input, info, opts, progress)
}

/// Same as [`detect_scenes`], for callers that already ran [`decoder::probe`] on `input`.
pub fn detect_scenes_with_info(
    input: &Path,
    info: VideoInfo,
    opts: &DetectionOptions,
    progress: Option<&dyn ProgressReporter>,
) -> Result<DetectionResult> {
    let start_offset = opts.start_time.unwrap_or(0.0).max(0.0);
    if let Some(end) = opts.end_time {
        if !end.is_finite() || end <= start_offset {
            return Err(FramecutError::InvalidTimeRange {
                start: start_offset,
                end,
            });
        }
    }

    let (aw, ah) = info.analysis_size(opts.analysis_width);

    let analysis = analyze(input, opts, &info, aw, ah, progress)?;
    let total_frames = analysis.pts.len() as u64;
    if total_frames == 0 {
        return Err(FramecutError::NoFrames(input.to_path_buf()));
    }

    let scenes = build_scene_jobs(
        &analysis,
        &info,
        opts.sharpest_window as usize,
        start_offset,
    );
    Ok(DetectionResult {
        info,
        analysis_width: aw,
        analysis_height: ah,
        total_frames,
        scenes,
    })
}

fn analyze(
    input: &Path,
    opts: &DetectionOptions,
    info: &VideoInfo,
    aw: u32,
    ah: u32,
    progress: Option<&dyn ProgressReporter>,
) -> Result<Analysis> {
    let start_offset = opts.start_time.unwrap_or(0.0).max(0.0);
    let stream = FrameStream::analysis_range(
        &opts.tools,
        input,
        aw,
        ah,
        opts.start_time,
        opts.end_time,
    )?;
    let (w, h) = (stream.width() as usize, stream.height() as usize);

    let (tx, rx) = mpsc::sync_channel::<Vec<DecodedFrame>>(BATCH_QUEUE);
    // Analyzed batches go back to the reader so that it reuses their buffers.
    let (recycle_tx, recycle_rx) = mpsc::channel::<Vec<DecodedFrame>>();
    let reader = thread::Builder::new()
        .name("ffmpeg-reader".into())
        .spawn(move || -> decoder::Result<u64> {
            let mut stream = stream;
            let mut batch = Vec::with_capacity(BATCH_SIZE);
            let mut spare: Vec<DecodedFrame> = Vec::new();
            loop {
                let buffer = spare.pop().map(|f| f.data).unwrap_or_default();
                let Some(frame) = stream.next_frame(buffer)? else {
                    break;
                };
                batch.push(frame);
                if batch.len() == BATCH_SIZE {
                    // `spare` is empty by now: keep its storage for the next batch.
                    let next = std::mem::take(&mut spare);
                    let full = std::mem::replace(&mut batch, next);
                    spare = recycle_rx.try_recv().unwrap_or_default();
                    if tx.send(full).is_err() {
                        return Ok(stream.frames_read());
                    }
                }
            }
            if !batch.is_empty() {
                let _ = tx.send(batch);
            }
            drop(tx);
            stream.finish()
        })
        .map_err(FramecutError::DecoderThread)?;

    let mut detector = ShotDetector::new(
        DetectorConfig {
            threshold: opts.threshold,
            min_scene_len: opts.min_scene_len,
        },
        opts.hist_weight,
        opts.flash_len,
    )
    .with_transition_sensitivity(opts.transition_sensitivity);
    let mut pts_table: Vec<f64> = Vec::with_capacity(
        info.estimated_frames_in_range(opts.start_time, opts.end_time)
            .unwrap_or(0) as usize
            + 16,
    );
    let evaluate_sharpness = opts.sharpest_window > 1;
    let mut sharpness_table: Vec<f64> = Vec::new();
    let mut keyframes = Vec::new();
    let mut cuts = Vec::new();
    // Work buffers shared by all batches. `features[0]` holds the last frame of the
    // previous batch, and frame `i` of the current one is at `features[i + 1]`.
    let mut features = vec![FrameFeatures::default(); BATCH_SIZE + 1];
    let mut scores: Vec<Option<ScoreParts>> = Vec::with_capacity(BATCH_SIZE);
    let fps = info.fps;
    let hist_weight = opts.hist_weight;

    for batch in rx {
        let len = batch.len();
        let has_previous = !pts_table.is_empty();
        features[1..=len]
            .par_iter_mut()
            .zip(&batch)
            .for_each(|(f, frame)| f.update(&frame.data, w, h));

        if evaluate_sharpness {
            let done = sharpness_table.len();
            sharpness_table.resize(done + len, 0.0);
            sharpness_table[done..]
                .par_iter_mut()
                .zip(&features[1..=len])
                .for_each(|(s, f)| *s = laplacian_variance(&f.luma, w, h));
        }

        (0..len)
            .into_par_iter()
            .map(|i| {
                (i > 0 || has_previous)
                    .then(|| scene_score(&features[i], &features[i + 1], hist_weight))
            })
            .collect_into_vec(&mut scores);

        for (i, (frame, score)) in batch.iter().zip(&scores).enumerate() {
            let pts = frame.pts.unwrap_or(start_offset + frame.index as f64 / fps);
            pts_table.push(pts);
            if frame.keyframe {
                keyframes.push(frame.index);
            }
            match score {
                Some(s) => {
                    let (before, current) = (&features[i], &features[i + 1]);
                    if let Some(cut) = detector.push(frame.index, pts, before, current, *s) {
                        cuts.push(cut);
                    }
                }
                None => detector.start(pts),
            }
        }

        if let Some(progress) = progress {
            progress.advance(len as u64);
        }
        features.swap(0, len);
        // The reader may have finished already; then the buffers are just dropped.
        let _ = recycle_tx.send(batch);
    }

    cuts.extend(detector.finish());
    reader
        .join()
        .map_err(|_| FramecutError::DecoderPanicked)?
        .map_err(FramecutError::Decoding)?;

    Ok(Analysis {
        pts: pts_table,
        sharpness: sharpness_table,
        keyframes,
        cuts,
    })
}

/// Turns the cut list into per-scene export jobs.
fn build_scene_jobs(
    analysis: &Analysis,
    info: &VideoInfo,
    window: usize,
    start_offset: f64,
) -> Vec<SceneJob> {
    let pts = &analysis.pts;
    let total = pts.len() as u64;
    let frame_dur = 1.0 / info.fps;

    let mut starts: Vec<(u64, Option<ScoreParts>)> = vec![(0, None)];
    starts.extend(analysis.cuts.iter().map(|c| (c.frame, Some(c.score))));

    starts
        .iter()
        .enumerate()
        .map(|(i, &(start, score))| {
            let end = starts.get(i + 1).map_or(total, |&(f, _)| f);
            let start_pts = pts[start as usize];
            let end_pts = if end < total {
                pts[end as usize]
            } else {
                pts[total as usize - 1] + frame_dur
            };
            let len = ((end - start) as usize).min(window.max(1));
            let (frame, sharpness) = sharpest_frame(&analysis.sharpness, start, len);
            let frame_pts = pts[frame as usize];
            // Seek halfway between the previous frame and the exported one so that rounding
            // in the container timestamps cannot land on the wrong frame. When `frame == 0`
            // and `--start` was requested, reuse the exact seek timestamp from the analysis pass.
            let seek = if frame == 0 {
                start_offset
            } else {
                let prev = pts[frame as usize - 1];
                (prev + (frame_pts - prev) * 0.5).max(0.0)
            };
            let next_key = analysis.keyframes.partition_point(|&k| k <= frame);
            let gop_start = next_key.checked_sub(1).map_or(0, |k| analysis.keyframes[k]);
            SceneJob {
                index: i + 1,
                start_frame: start,
                start_pts,
                end_frame: end,
                end_pts,
                score,
                frame,
                frame_pts,
                sharpness,
                seek,
                gop_start,
            }
        })
        .collect()
}

/// Picks the sharpest of the `len` frames starting at `start`; the earliest one wins ties.
/// Returns `start` without a sharpness value when there is nothing to compare.
fn sharpest_frame(sharpness: &[f64], start: u64, len: usize) -> (u64, Option<f64>) {
    let first = start as usize;
    if len < 2 || sharpness.is_empty() {
        return (start, None);
    }
    let mut best = first;
    for i in first + 1..first + len {
        if sharpness[i] > sharpness[best] {
            best = i;
        }
    }
    (best as u64, Some(sharpness[best]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn sharpest_frame_stays_in_window() {
        let sharpness = [1.0, 5.0, 5.0, 9.0];
        assert_eq!(sharpest_frame(&sharpness, 0, 3), (1, Some(5.0)));
        assert_eq!(sharpest_frame(&sharpness, 2, 2), (3, Some(9.0)));
        assert_eq!(sharpest_frame(&sharpness, 2, 1), (2, None));
        assert_eq!(sharpest_frame(&[], 2, 3), (2, None));
    }

    #[test]
    fn rejects_invalid_time_range() {
        let info = VideoInfo {
            width: 320,
            height: 180,
            coded_width: 320,
            coded_height: 180,
            fps: 25.0,
            duration: Some(10.0),
            frame_count: Some(250),
            codec: "h264".into(),
            rotation: 0,
        };
        let opts = DetectionOptions {
            start_time: Some(5.0),
            end_time: Some(5.0),
            ..DetectionOptions::default()
        };
        assert!(matches!(
            detect_scenes_with_info(Path::new("unused.mp4"), info, &opts, None),
            Err(FramecutError::InvalidTimeRange { .. })
        ));
    }

    #[test]
    fn detects_and_exports_time_subrange() {
        let dir = std::env::temp_dir().join(format!("framecut-range-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let video = dir.join("four_shots.mp4");

        // Four 1s color shots: red (0..1s), green (1..2s), blue (2..3s), yellow (3..4s).
        let status = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=160x90:r=10:d=1",
                "-f",
                "lavfi",
                "-i",
                "color=c=green:s=160x90:r=10:d=1",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=160x90:r=10:d=1",
                "-f",
                "lavfi",
                "-i",
                "color=c=yellow:s=160x90:r=10:d=1",
                "-filter_complex",
                "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0,format=yuv420p",
                "-c:v",
                "libx264",
                "-g",
                "15",
            ])
            .arg(&video)
            .status();
        let Ok(st) = status else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        assert!(st.success());

        let opts = DetectionOptions {
            start_time: Some(1.2),
            end_time: Some(2.8),
            sharpest_window: 2,
            ..DetectionOptions::default()
        };
        let res = detect_scenes(&video, &opts, None).unwrap();
        assert_eq!(res.scenes.len(), 2, "scenes: {:?}", res.scenes);
        assert!((res.scenes[0].start_pts - 1.2).abs() < 0.05);
        assert!((res.scenes[1].start_pts - 2.0).abs() < 0.05);

        let out_dir = dir.join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let exported = exporter::export_all(
            &res.scenes,
            &exporter::ExportSettings {
                tools: opts.tools.clone(),
                input: video,
                out_dir: out_dir.clone(),
                format: exporter::OutputFormat::Png,
                quality: 90,
                width: res.info.width,
                height: res.info.height,
                resize: false,
            },
            None,
        )
        .unwrap();
        assert_eq!(exported.len(), 2);

        // First exported frame (around 1.2s) must be predominantly green; second (around 2.0s) blue.
        let img1 = image::open(out_dir.join(exported[0].file.as_ref().unwrap()))
            .unwrap()
            .to_rgb8();
        let p1 = img1.get_pixel(80, 45).0;
        assert!(p1[1] > p1[0] + 80 && p1[1] > p1[2] + 80, "expected green, got {p1:?}");

        let img2 = image::open(out_dir.join(exported[1].file.as_ref().unwrap()))
            .unwrap()
            .to_rgb8();
        let p2 = img2.get_pixel(80, 45).0;
        assert!(p2[2] > p2[0] + 80 && p2[2] > p2[1] + 80, "expected blue, got {p2:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
