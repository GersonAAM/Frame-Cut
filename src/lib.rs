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
mod nle;
pub mod progress;
mod visual;

use std::collections::VecDeque;
use std::path::Path;
use std::sync::mpsc;
use std::thread;

use rayon::prelude::*;

use decoder::{DecodedFrame, FfmpegTools, FrameStream, VideoInfo};
use detector::{
    is_blank_luma, laplacian_variance, scene_score, Cut, DetectorConfig, FrameFeatures, ScoreParts,
    ShotDetector,
};
use error::Result;
use exporter::SceneJob;

pub use error::FramecutError;
pub use progress::ProgressReporter;

/// Frames handed from the decoder thread to the analysis stage at once.
const BATCH_SIZE: usize = 64;
/// Batches buffered between decoding and analysis.
const BATCH_QUEUE: usize = 4;
/// Maximum seconds to scan forward inside a scene when the initial keyframe window is blank.
const MAX_BLANK_LOOKAHEAD_SECS: f64 = 3.0;
/// Extra safety margin (beyond `flash_len`) covering gradual-transition settling before
/// evicting analyzed frame metadata from the streaming ring buffer.
const STREAM_CUT_HORIZON_MARGIN_SECS: f64 = 2.5;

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
    /// Relative position inside each scene (`0.0..=1.0`) where the keyframe window starts
    /// (`0.0` = scene start, `0.2` = 20% into the scene).
    pub keyframe_pos: f32,
    /// Discard scenes whose frames are entirely black or featureless.
    pub skip_blank: bool,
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
            keyframe_pos: 0.0,
            skip_blank: false,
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

/// Summary returned by [`detect_scenes_streaming`] and [`detect_scenes_with_info_streaming`].
#[derive(Debug, Clone)]
pub struct DetectionSummary {
    pub info: VideoInfo,
    pub analysis_width: u32,
    pub analysis_height: u32,
    pub total_frames: u64,
    pub scene_count: usize,
}

/// Per-frame metadata retained in the bounded streaming ring buffer until its scene
/// keyframe and cut boundaries are finalized.
#[derive(Debug, Clone, Copy)]
struct FrameMeta {
    pts: f64,
    prev_pts: f64,
    sharpness: f64,
    blank: bool,
    gop_start: u64,
}

#[derive(Debug, Clone, Copy)]
struct LockedKeyframe {
    frame: u64,
    frame_pts: f64,
    sharpness: Option<f64>,
    seek: f64,
    gop_start: u64,
}

/// Builds [`SceneJob`]s incrementally as frames and cuts arrive, evicting old per-frame
/// metadata so memory stays bounded even on multi-hour videos or continuous streams.
struct StreamingSceneBuilder {
    fps: f64,
    window: usize,
    evaluate_sharpness: bool,
    keyframe_pos: f32,
    skip_blank: bool,
    start_offset: f64,
    cut_horizon_secs: f64,
    /// Buffered frames starting at global frame index `buf_base`.
    buffer: VecDeque<FrameMeta>,
    buf_base: u64,
    total_frames: u64,
    last_pts: f64,
    last_keyframe: u64,
    /// Currently open scene awaiting its closing cut (or end of stream).
    open_start: u64,
    open_start_pts: f64,
    open_score: Option<ScoreParts>,
    evicted_all_blank: bool,
    locked_keyframe: Option<LockedKeyframe>,
    next_scene_index: usize,
}

impl StreamingSceneBuilder {
    fn new(opts: &DetectionOptions, fps: f64, start_offset: f64) -> Self {
        let window = (opts.sharpest_window as usize).max(1);
        Self {
            fps,
            window,
            evaluate_sharpness: window > 1,
            keyframe_pos: opts.keyframe_pos.clamp(0.0, 1.0),
            skip_blank: opts.skip_blank,
            start_offset,
            cut_horizon_secs: opts.flash_len.max(0.0) + STREAM_CUT_HORIZON_MARGIN_SECS,
            buffer: VecDeque::with_capacity(256),
            buf_base: 0,
            total_frames: 0,
            last_pts: start_offset,
            last_keyframe: 0,
            open_start: 0,
            open_start_pts: start_offset,
            open_score: None,
            evicted_all_blank: true,
            locked_keyframe: None,
            next_scene_index: 1,
        }
    }

    fn push_frame(&mut self, index: u64, pts: f64, keyframe: bool, sharpness: f64, blank: bool) {
        if keyframe || index == 0 {
            if keyframe {
                self.last_keyframe = index;
            }
        }
        let prev_pts = if index == 0 {
            self.start_offset
        } else {
            self.last_pts
        };
        if index == 0 {
            self.open_start = 0;
            self.open_start_pts = pts;
        }
        self.buffer.push_back(FrameMeta {
            pts,
            prev_pts,
            sharpness,
            blank,
            gop_start: self.last_keyframe,
        });
        self.last_pts = pts;
        self.total_frames = index + 1;
    }

    /// Closes the open scene at `cut.frame` and opens the next scene, returning the
    /// finalized [`SceneJob`] unless `--skip-blank` discarded it.
    fn on_cut(&mut self, cut: Cut) -> Option<SceneJob> {
        if cut.frame <= self.open_start || cut.frame < self.buf_base {
            return None;
        }
        let cut_rel = (cut.frame - self.buf_base) as usize;
        if cut_rel >= self.buffer.len() {
            return None;
        }

        let end_pts = self.buffer[cut_rel].pts;
        let job = self.finalize_open_scene(cut.frame, end_pts, cut_rel);

        // Drop all frames belonging to the closed scene so `buf_base == cut.frame`.
        for _ in 0..cut_rel {
            self.buffer.pop_front();
        }
        self.buf_base = cut.frame;
        self.open_start = cut.frame;
        self.open_start_pts = end_pts;
        self.open_score = Some(cut.score);
        self.evicted_all_blank = true;
        self.locked_keyframe = None;

        job
    }

    /// Locks the open scene's keyframe and evicts old frames once they are safely behind
    /// both the keyframe selection window and the detector's confirmation horizon.
    fn evict_settled(&mut self) {
        // When `keyframe_pos > 0`, the anchor depends on the scene's final length, so
        // frames of the open scene are kept until `on_cut` closes it.
        if self.keyframe_pos > 0.0 || self.buffer.is_empty() {
            return;
        }

        let min_cut_pts = self.last_pts - self.cut_horizon_secs;
        // Find how many buffered frames sit strictly before `min_cut_pts` (leaving at least 1).
        let max_evict = self.buffer.len().saturating_sub(1);
        let mut safe_rel = 0usize;
        while safe_rel < max_evict && self.buffer[safe_rel].pts < min_cut_pts {
            safe_rel += 1;
        }
        if safe_rel == 0 {
            return;
        }

        if self.locked_keyframe.is_none() {
            debug_assert_eq!(self.buf_base, self.open_start);
            if !self.can_lock_keyframe(safe_rel) {
                return;
            }
            self.locked_keyframe = Some(self.compute_keyframe_in_prefix(safe_rel));
        }

        for _ in 0..safe_rel {
            if let Some(popped) = self.buffer.pop_front() {
                self.evicted_all_blank &= popped.blank;
                self.buf_base += 1;
            }
        }
    }

    /// Whether `buffer[0..safe_rel]` already contains every frame that `pick_scene_keyframe`
    /// could ever inspect for `open_start..end` for any `end >= buf_base + safe_rel`.
    fn can_lock_keyframe(&self, safe_rel: usize) -> bool {
        if safe_rel < self.window {
            return false;
        }
        if self.buffer.range(..self.window).any(|m| !m.blank) {
            return true;
        }
        for idx in self.window..safe_rel {
            let meta = &self.buffer[idx];
            if meta.pts - self.open_start_pts > MAX_BLANK_LOOKAHEAD_SECS + 1e-6 {
                return true;
            }
            if !meta.blank {
                return idx + self.window <= safe_rel;
            }
        }
        false
    }

    fn compute_keyframe_in_prefix(&self, end_rel: usize) -> LockedKeyframe {
        let scene_frames = (end_rel as u64).max(1);
        let pos = self.keyframe_pos as f64;
        let anchor_rel = ((((scene_frames - 1) as f64) * pos).round() as usize).min(end_rel - 1);
        let (chosen_rel, sharpness) = self.pick_from_deque(anchor_rel, end_rel);
        let meta = &self.buffer[chosen_rel];
        let frame = self.buf_base + chosen_rel as u64;
        let seek = if frame == 0 {
            self.start_offset
        } else {
            (meta.prev_pts + (meta.pts - meta.prev_pts) * 0.5).max(0.0)
        };
        LockedKeyframe {
            frame,
            frame_pts: meta.pts,
            sharpness,
            seek,
            gop_start: meta.gop_start,
        }
    }

    fn pick_from_deque(&self, anchor_rel: usize, end_rel: usize) -> (usize, Option<f64>) {
        let init_len = (end_rel - anchor_rel).min(self.window);
        if let Some(choice) = self.sharpest_non_blank_in_deque(anchor_rel, init_len) {
            return choice;
        }

        let anchor_pts = self.buffer[anchor_rel].pts;
        let scan_start = (anchor_rel + init_len).min(end_rel);
        let mut first_non_blank = None;
        for idx in scan_start..end_rel {
            if self.buffer[idx].pts - anchor_pts > MAX_BLANK_LOOKAHEAD_SECS + 1e-6 {
                break;
            }
            if !self.buffer[idx].blank {
                first_non_blank = Some(idx);
                break;
            }
        }

        if let Some(good_start) = first_non_blank {
            let good_len = (end_rel - good_start).min(self.window);
            if let Some(choice) = self.sharpest_non_blank_in_deque(good_start, good_len) {
                return choice;
            }
        }

        self.sharpest_any_in_deque(anchor_rel, init_len)
    }

    fn sharpest_non_blank_in_deque(&self, start_rel: usize, len: usize) -> Option<(usize, Option<f64>)> {
        let mut best: Option<usize> = None;
        for i in start_rel..start_rel + len {
            let meta = &self.buffer[i];
            if meta.blank {
                continue;
            }
            match best {
                None => best = Some(i),
                Some(prev)
                    if self.evaluate_sharpness && meta.sharpness > self.buffer[prev].sharpness =>
                {
                    best = Some(i);
                }
                _ => {}
            }
        }
        let chosen = best?;
        let sharp = (self.evaluate_sharpness && len >= 2).then(|| self.buffer[chosen].sharpness);
        Some((chosen, sharp))
    }

    fn sharpest_any_in_deque(&self, start_rel: usize, len: usize) -> (usize, Option<f64>) {
        if !self.evaluate_sharpness || len < 2 {
            return (start_rel, None);
        }
        let mut best = start_rel;
        for i in start_rel + 1..start_rel + len {
            if self.buffer[i].sharpness > self.buffer[best].sharpness {
                best = i;
            }
        }
        (best, Some(self.buffer[best].sharpness))
    }

    fn finalize_open_scene(&mut self, end_frame: u64, end_pts: f64, end_rel: usize) -> Option<SceneJob> {
        let all_blank = self.evicted_all_blank && self.buffer.range(..end_rel).all(|m| m.blank);
        if self.skip_blank && all_blank {
            return None;
        }

        let lk = self
            .locked_keyframe
            .take()
            .unwrap_or_else(|| self.compute_keyframe_in_prefix(end_rel));
        let index = self.next_scene_index;
        self.next_scene_index += 1;
        Some(SceneJob {
            index,
            start_frame: self.open_start,
            start_pts: self.open_start_pts,
            end_frame,
            end_pts,
            score: self.open_score,
            frame: lk.frame,
            frame_pts: lk.frame_pts,
            sharpness: lk.sharpness,
            seek: lk.seek,
            gop_start: lk.gop_start,
        })
    }

    fn finish(mut self, trailing_cut: Option<Cut>, mut emit: impl FnMut(SceneJob)) -> u64 {
        if self.total_frames == 0 {
            return 0;
        }
        if let Some(cut) = trailing_cut {
            if let Some(job) = self.on_cut(cut) {
                emit(job);
            }
        }
        let end_pts = self.last_pts + 1.0 / self.fps;
        let end_rel = self.buffer.len();
        if end_rel > 0 || self.locked_keyframe.is_some() {
            if let Some(job) = self.finalize_open_scene(self.total_frames, end_pts, end_rel) {
                emit(job);
            }
        }
        self.total_frames
    }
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
    let mut scenes = Vec::new();
    let summary =
        detect_scenes_with_info_streaming(input, info, opts, progress, |job| scenes.push(job))?;
    Ok(DetectionResult {
        info: summary.info,
        analysis_width: summary.analysis_width,
        analysis_height: summary.analysis_height,
        total_frames: summary.total_frames,
        scenes,
    })
}

/// Probes `input` and streams each detected [`SceneJob`] to `on_scene` as soon as its
/// closing cut is confirmed, keeping per-frame memory bounded instead of buffering
/// frame tables for the entire video.
pub fn detect_scenes_streaming<F>(
    input: &Path,
    opts: &DetectionOptions,
    progress: Option<&dyn ProgressReporter>,
    on_scene: F,
) -> Result<DetectionSummary>
where
    F: FnMut(SceneJob),
{
    if !input.is_file() {
        return Err(FramecutError::InputNotFound(input.to_path_buf()));
    }

    let info = decoder::probe(&opts.tools, input).map_err(|source| FramecutError::Probe {
        path: input.to_path_buf(),
        source,
    })?;
    detect_scenes_with_info_streaming(input, info, opts, progress, on_scene)
}

/// Same as [`detect_scenes_streaming`], for callers that already ran [`decoder::probe`].
pub fn detect_scenes_with_info_streaming<F>(
    input: &Path,
    info: VideoInfo,
    opts: &DetectionOptions,
    progress: Option<&dyn ProgressReporter>,
    mut on_scene: F,
) -> Result<DetectionSummary>
where
    F: FnMut(SceneJob),
{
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
    let mut scene_count = 0usize;
    let total_frames = analyze_streaming(input, opts, &info, aw, ah, progress, |job| {
        scene_count += 1;
        on_scene(job);
    })?;
    if total_frames == 0 {
        return Err(FramecutError::NoFrames(input.to_path_buf()));
    }

    Ok(DetectionSummary {
        info,
        analysis_width: aw,
        analysis_height: ah,
        total_frames,
        scene_count,
    })
}

fn analyze_streaming<F>(
    input: &Path,
    opts: &DetectionOptions,
    info: &VideoInfo,
    aw: u32,
    ah: u32,
    progress: Option<&dyn ProgressReporter>,
    mut on_scene: F,
) -> Result<u64>
where
    F: FnMut(SceneJob),
{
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
    let evaluate_sharpness = opts.sharpest_window > 1;
    let mut builder = StreamingSceneBuilder::new(opts, info.fps, start_offset);

    // Work buffers reused across every batch (bounded O(BATCH_SIZE) allocations).
    let mut features = vec![FrameFeatures::default(); BATCH_SIZE + 1];
    let mut batch_sharpness = vec![0.0f64; BATCH_SIZE];
    let mut batch_blank = vec![false; BATCH_SIZE];
    let mut scores: Vec<Option<ScoreParts>> = Vec::with_capacity(BATCH_SIZE);
    let fps = info.fps;
    let hist_weight = opts.hist_weight;
    let mut seen_any = false;

    for batch in rx {
        let len = batch.len();
        let has_previous = seen_any;
        features[1..=len]
            .par_iter_mut()
            .zip(&batch)
            .for_each(|(f, frame)| f.update(&frame.data, w, h));

        batch_blank[..len]
            .par_iter_mut()
            .zip(&features[1..=len])
            .for_each(|(b, f)| *b = is_blank_luma(&f.luma));

        if evaluate_sharpness {
            batch_sharpness[..len]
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
            let sharp = if evaluate_sharpness {
                batch_sharpness[i]
            } else {
                0.0
            };
            builder.push_frame(frame.index, pts, frame.keyframe, sharp, batch_blank[i]);

            match score {
                Some(s) => {
                    let (before, current) = (&features[i], &features[i + 1]);
                    if let Some(cut) = detector.push(frame.index, pts, before, current, *s) {
                        if let Some(job) = builder.on_cut(cut) {
                            on_scene(job);
                        }
                    }
                }
                None => detector.start(pts),
            }
        }
        builder.evict_settled();
        seen_any = true;

        if let Some(progress) = progress {
            progress.advance(len as u64);
        }
        features.swap(0, len);
        // The reader may have finished already; then the buffers are just dropped.
        let _ = recycle_tx.send(batch);
    }

    let trailing_cut = detector.finish();
    let total_frames = builder.finish(trailing_cut, &mut on_scene);
    reader
        .join()
        .map_err(|_| FramecutError::DecoderPanicked)?
        .map_err(FramecutError::Decoding)?;

    Ok(total_frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn pick_scene_keyframe(
        sharpness: &[f64],
        blank: &[bool],
        pts: &[f64],
        anchor: u64,
        end: u64,
        window: usize,
    ) -> (u64, Option<f64>) {
        let init_len = ((end - anchor) as usize).min(window.max(1));
        if blank.is_empty() {
            return sharpest_frame(sharpness, anchor, init_len);
        }
        if let Some(choice) = sharpest_non_blank(sharpness, blank, anchor, init_len) {
            return choice;
        }
        let anchor_pts = pts.get(anchor as usize).copied().unwrap_or(0.0);
        let scan_start = (anchor as usize + init_len).min(end as usize);
        let mut first_non_blank = None;
        for idx in scan_start..end as usize {
            if let Some(&p) = pts.get(idx) {
                if p - anchor_pts > MAX_BLANK_LOOKAHEAD_SECS + 1e-6 {
                    break;
                }
            }
            if !blank[idx] {
                first_non_blank = Some(idx as u64);
                break;
            }
        }
        if let Some(good_start) = first_non_blank {
            let good_len = ((end - good_start) as usize).min(window.max(1));
            if let Some(choice) = sharpest_non_blank(sharpness, blank, good_start, good_len) {
                return choice;
            }
        }
        sharpest_frame(sharpness, anchor, init_len)
    }

    fn sharpest_non_blank(
        sharpness: &[f64],
        blank: &[bool],
        start: u64,
        len: usize,
    ) -> Option<(u64, Option<f64>)> {
        let first = start as usize;
        let end = first + len;
        let mut best: Option<usize> = None;
        for i in first..end {
            if blank.get(i).copied().unwrap_or(false) {
                continue;
            }
            match best {
                None => best = Some(i),
                Some(prev) if !sharpness.is_empty() && sharpness[i] > sharpness[prev] => {
                    best = Some(i);
                }
                _ => {}
            }
        }
        let chosen = best?;
        let sharp = (!sharpness.is_empty() && len >= 2).then(|| sharpness[chosen]);
        Some((chosen as u64, sharp))
    }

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

    #[test]
    fn sharpest_frame_stays_in_window() {
        let sharpness = [1.0, 5.0, 5.0, 9.0];
        assert_eq!(sharpest_frame(&sharpness, 0, 3), (1, Some(5.0)));
        assert_eq!(sharpest_frame(&sharpness, 2, 2), (3, Some(9.0)));
        assert_eq!(sharpest_frame(&sharpness, 2, 1), (2, None));
        assert_eq!(sharpest_frame(&[], 2, 3), (2, None));
    }

    #[test]
    fn keyframe_picker_skips_leading_blank_frames_and_respects_lookahead() {
        // Frames 0..5 are blank, frames 5..8 are visible with frame 6 sharpest.
        let blank = [true, true, true, true, true, false, false, false];
        let sharpness = [0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 45.0, 20.0];
        let pts: Vec<f64> = (0..8).map(|i| i as f64 * 0.1).collect();
        assert_eq!(
            pick_scene_keyframe(&sharpness, &blank, &pts, 0, 8, 3),
            (6, Some(45.0))
        );

        // If the first non-blank frame is past MAX_BLANK_LOOKAHEAD_SECS, fall back to initial window.
        let far_pts = [0.0, 0.1, 0.2, 1.0, 2.0, 4.5, 4.6, 4.7];
        assert_eq!(
            pick_scene_keyframe(&sharpness, &blank, &far_pts, 0, 8, 3),
            (0, Some(0.0))
        );
    }

    #[test]
    fn build_jobs_supports_skip_blank_and_keyframe_pos() {
        let opts = DetectionOptions {
            sharpest_window: 2,
            keyframe_pos: 0.5,
            skip_blank: true,
            ..DetectionOptions::default()
        };
        let mut builder = StreamingSceneBuilder::new(&opts, 10.0, 0.0);
        let sharpness = [10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 15.0, 50.0, 25.0];
        // Scene 1 (0..4): visible; Scene 2 (4..7): all blank; Scene 3 (7..10): visible.
        let blank = [
            false, false, false, false, true, true, true, false, false, false,
        ];
        let mut jobs = Vec::new();
        for i in 0..10u64 {
            builder.push_frame(
                i,
                i as f64 * 0.1,
                i == 0,
                sharpness[i as usize],
                blank[i as usize],
            );
            if i == 4 {
                if let Some(job) = builder.on_cut(Cut {
                    frame: 4,
                    pts: 0.4,
                    score: ScoreParts {
                        hist: 0.8,
                        spatial: 0.8,
                        combined: 0.8,
                    },
                }) {
                    jobs.push(job);
                }
            } else if i == 7 {
                if let Some(job) = builder.on_cut(Cut {
                    frame: 7,
                    pts: 0.7,
                    score: ScoreParts {
                        hist: 0.9,
                        spatial: 0.9,
                        combined: 0.9,
                    },
                }) {
                    jobs.push(job);
                }
            }
        }
        builder.finish(None, |job| jobs.push(job));

        // All-blank middle scene (4..7) is dropped; remaining scenes are re-indexed 1 and 2.
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].index, 1);
        // Scene 1 has 4 frames (0..4); pos 0.5 anchors at round(3 * 0.5) = frame 2, sharpest of (2,3) is 3.
        assert_eq!(jobs[0].frame, 3);
        assert_eq!(jobs[1].index, 2);
        assert_eq!(jobs[1].start_frame, 7);
        assert_eq!(jobs[1].frame, 8);
    }

    #[test]
    fn streaming_builder_bounds_memory_on_long_scenes() {
        let opts = DetectionOptions {
            sharpest_window: 3,
            flash_len: 0.2,
            skip_blank: true,
            ..DetectionOptions::default()
        };
        let mut builder = StreamingSceneBuilder::new(&opts, 25.0, 0.0);
        let mut jobs = Vec::new();

        // Simulate 5,000 frames (200s @ 25fps): leading 10 blank frames, then visible frames,
        // with one cut at frame 2,500 followed by 2,500 all-blank frames.
        for i in 0..5_000u64 {
            let pts = i as f64 / 25.0;
            let is_blank = i < 10 || i >= 2_500;
            let sharp = if is_blank { 0.0 } else { (i % 17) as f64 + 5.0 };
            builder.push_frame(i, pts, i % 50 == 0, sharp, is_blank);
            if i == 2_505 {
                // Delayed confirmation (5 frames = 0.20s after cut at 2,500).
                if let Some(job) = builder.on_cut(Cut {
                    frame: 2_500,
                    pts: 100.0,
                    score: ScoreParts {
                        hist: 0.7,
                        spatial: 0.7,
                        combined: 0.7,
                    },
                }) {
                    jobs.push(job);
                }
            }
            if i % 64 == 63 {
                builder.evict_settled();
                // Even over thousands of frames without a cut, the ring buffer stays tiny.
                assert!(
                    builder.buffer.len() < 160,
                    "unbounded buffer len {} at frame {i}",
                    builder.buffer.len()
                );
            }
        }
        let total = builder.finish(None, |job| jobs.push(job));
        assert_eq!(total, 5_000);
        // Second scene (2,500..5,000) was entirely blank and dropped by `skip_blank`.
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].start_frame, 0);
        assert_eq!(jobs[0].end_frame, 2_500);
        // Leading 10 blank frames (0..10) were skipped; sharpest of (10, 11, 12) is frame 12 (12 % 17 + 5 = 17).
        assert_eq!(jobs[0].frame, 12);
        assert_eq!(jobs[0].gop_start, 0);
    }

    #[test]
    fn streaming_eviction_matches_full_retention_identically() {
        let opts = DetectionOptions {
            sharpest_window: 4,
            flash_len: 0.2,
            skip_blank: true,
            ..DetectionOptions::default()
        };
        let mut evicted = StreamingSceneBuilder::new(&opts, 25.0, 5.0);
        let mut retained = StreamingSceneBuilder::new(&opts, 25.0, 5.0);
        let mut jobs_evicted = Vec::new();
        let mut jobs_retained = Vec::new();

        // Cuts at frames 300, 320 (blank hold 300..320), 900 (leading blanks 900..918), 1800.
        let cuts = [300u64, 320, 900, 1800];
        for i in 0..2_200u64 {
            let pts = 5.0 + i as f64 / 25.0;
            let is_blank = (300..320).contains(&i) || (900..918).contains(&i);
            let sharp = ((i * 37 + 11) % 97) as f64;
            let kf = i % 48 == 0;
            evicted.push_frame(i, pts, kf, sharp, is_blank);
            retained.push_frame(i, pts, kf, sharp, is_blank);

            for &c in &cuts {
                if i == c + 6 {
                    let cut = Cut {
                        frame: c,
                        pts: 5.0 + c as f64 / 25.0,
                        score: ScoreParts {
                            hist: 0.6,
                            spatial: 0.6,
                            combined: 0.6,
                        },
                    };
                    if let Some(j) = evicted.on_cut(cut) {
                        jobs_evicted.push(j);
                    }
                    if let Some(j) = retained.on_cut(cut) {
                        jobs_retained.push(j);
                    }
                }
            }
            evicted.evict_settled();
        }
        evicted.finish(None, |j| jobs_evicted.push(j));
        retained.finish(None, |j| jobs_retained.push(j));

        assert_eq!(jobs_evicted.len(), jobs_retained.len());
        for (a, b) in jobs_evicted.iter().zip(&jobs_retained) {
            assert_eq!(
                (a.index, a.start_frame, a.end_frame, a.frame, a.gop_start, a.sharpness),
                (b.index, b.start_frame, b.end_frame, b.frame, b.gop_start, b.sharpness)
            );
            assert!((a.seek - b.seek).abs() < 1e-9);
            assert!((a.frame_pts - b.frame_pts).abs() < 1e-9);
        }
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
