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
//! # Ok::<(), anyhow::Error>(())
//! ```

pub mod decoder;
pub mod detector;
pub mod exporter;

use std::path::Path;
use std::sync::mpsc;
use std::thread;

use anyhow::{anyhow, bail, Context, Result};
use indicatif::ProgressBar;
use rayon::prelude::*;

use decoder::{DecodedFrame, FfmpegTools, FrameStream, VideoInfo};
use detector::{
    laplacian_variance, scene_score, Cut, DetectorConfig, FrameFeatures, ScoreParts, ShotDetector,
};
use exporter::SceneJob;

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
            min_scene_len: 0.5,
            flash_len: 0.2,
            hist_weight: 0.5,
            analysis_width: 320,
            sharpest_window: 3,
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
/// Pass `Some(&progress)` to drive an `indicatif::ProgressBar` during analysis,
/// or `None` to run silently.
pub fn detect_scenes(
    input: &Path,
    opts: &DetectionOptions,
    progress: Option<&ProgressBar>,
) -> Result<DetectionResult> {
    if !input.is_file() {
        bail!("input file not found: {}", input.display());
    }

    let info = decoder::probe(&opts.tools, input)
        .with_context(|| format!("could not probe {}", input.display()))?;
    detect_scenes_with_info(input, info, opts, progress)
}

/// Same as [`detect_scenes`], for callers that already ran [`decoder::probe`] on `input`.
pub fn detect_scenes_with_info(
    input: &Path,
    info: VideoInfo,
    opts: &DetectionOptions,
    progress: Option<&ProgressBar>,
) -> Result<DetectionResult> {
    let (aw, ah) = info.analysis_size(opts.analysis_width);

    let analysis = analyze(input, opts, &info, aw, ah, progress)?;
    let total_frames = analysis.pts.len() as u64;
    if total_frames == 0 {
        bail!("ffmpeg decoded no frames from {}", input.display());
    }

    let scenes = build_scene_jobs(&analysis, &info, opts.sharpest_window as usize);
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
    progress: Option<&ProgressBar>,
) -> Result<Analysis> {
    let stream = FrameStream::analysis(&opts.tools, input, aw, ah)?;
    let (w, h) = (stream.width() as usize, stream.height() as usize);

    let (tx, rx) = mpsc::sync_channel::<Vec<DecodedFrame>>(BATCH_QUEUE);
    let reader = thread::Builder::new()
        .name("ffmpeg-reader".into())
        .spawn(move || -> decoder::Result<u64> {
            let mut stream = stream;
            let mut batch = Vec::with_capacity(BATCH_SIZE);
            while let Some(frame) = stream.next_frame()? {
                batch.push(frame);
                if batch.len() == BATCH_SIZE {
                    let full = std::mem::replace(&mut batch, Vec::with_capacity(BATCH_SIZE));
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
        .context("could not start the decoder thread")?;

    let mut detector = ShotDetector::new(
        DetectorConfig {
            threshold: opts.threshold,
            min_scene_len: opts.min_scene_len,
        },
        opts.hist_weight,
        opts.flash_len,
    );
    let mut pts_table: Vec<f64> =
        Vec::with_capacity(info.estimated_frames().unwrap_or(0) as usize + 16);
    let evaluate_sharpness = opts.sharpest_window > 1;
    let mut sharpness_table = Vec::new();
    let mut keyframes = Vec::new();
    let mut cuts = Vec::new();
    let mut prev: Option<FrameFeatures> = None;
    let fps = info.fps;
    let hist_weight = opts.hist_weight;

    for batch in rx {
        let mut features: Vec<FrameFeatures> = batch
            .par_iter()
            .map(|f| FrameFeatures::from_rgb(&f.data, w, h))
            .collect();

        if evaluate_sharpness {
            sharpness_table.par_extend(
                features
                    .par_iter()
                    .map(|f| laplacian_variance(&f.luma, w, h)),
            );
        }

        let scores: Vec<Option<ScoreParts>> = (0..features.len())
            .into_par_iter()
            .map(|i| {
                let before = if i == 0 {
                    prev.as_ref()
                } else {
                    Some(&features[i - 1])
                };
                before.map(|p| scene_score(p, &features[i], hist_weight))
            })
            .collect();

        for (i, (frame, score)) in batch.iter().zip(scores).enumerate() {
            let pts = frame.pts.unwrap_or(frame.index as f64 / fps);
            pts_table.push(pts);
            if frame.keyframe {
                keyframes.push(frame.index);
            }
            let before = if i == 0 {
                prev.as_ref()
            } else {
                Some(&features[i - 1])
            };
            match (before, score) {
                (Some(p), Some(s)) => {
                    if let Some(cut) = detector.push(frame.index, pts, p, &features[i], s) {
                        cuts.push(cut);
                    }
                }
                _ => detector.start(pts),
            }
        }

        if let Some(pb) = progress {
            pb.inc(batch.len() as u64);
            if pb.length().is_some_and(|len| pb.position() > len) {
                pb.set_length(pb.position());
            }
        }
        prev = features.pop();
    }

    cuts.extend(detector.finish());
    if let Some(pb) = progress {
        pb.finish_and_clear();
    }
    reader
        .join()
        .map_err(|_| anyhow!("decoder thread panicked"))?
        .context("decoding failed")?;

    Ok(Analysis {
        pts: pts_table,
        sharpness: sharpness_table,
        keyframes,
        cuts,
    })
}

/// Turns the cut list into per-scene export jobs.
fn build_scene_jobs(analysis: &Analysis, info: &VideoInfo, window: usize) -> Vec<SceneJob> {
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
            // in the container timestamps cannot land on the wrong frame.
            let seek = if frame == 0 {
                0.0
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

    #[test]
    fn sharpest_frame_stays_in_window() {
        let sharpness = [1.0, 5.0, 5.0, 9.0];
        assert_eq!(sharpest_frame(&sharpness, 0, 3), (1, Some(5.0)));
        assert_eq!(sharpest_frame(&sharpness, 2, 2), (3, Some(9.0)));
        assert_eq!(sharpest_frame(&sharpness, 2, 1), (2, None));
        assert_eq!(sharpest_frame(&[], 2, 3), (2, None));
    }
}
