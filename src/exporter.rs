//! Full-quality frame extraction, parallel image encoding and the JSON report.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder, ImageError, ImageResult};
use rayon::prelude::*;
use serde::Serialize;

use crate::decoder::{FfmpegTools, FrameStream, VideoInfo};
use crate::detector::ScoreParts;
use crate::error::{FramecutError, Result};
use crate::progress::ProgressReporter;

pub use crate::nle::{
    format_smpte_timecode, split_video_scenes, write_csv_report, write_edl_report, SplitMode,
    SplitSettings,
};
pub use crate::visual::{write_contact_sheet, write_html_report, ContactSheetOptions};

/// Frames worth decoding and discarding to reach the next GOP instead of starting
/// another ffmpeg process.
const MERGE_GAP_FRAMES: u64 = 48;
/// Maximum number of scenes extracted by one ffmpeg process.
const MAX_GROUP_SCENES: usize = 64;

/// Supported output image formats for exported keyframes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputFormat {
    Jpg,
    Png,
    Webp,
}

impl OutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            OutputFormat::Jpg => "jpg",
            OutputFormat::Png => "png",
            OutputFormat::Webp => "webp",
        }
    }
}

/// Everything needed to export one scene.
#[derive(Debug, Clone)]
pub struct SceneJob {
    /// 1-based scene number.
    pub index: usize,
    /// First frame of the scene.
    pub start_frame: u64,
    /// Timestamp of the first frame, in seconds.
    pub start_pts: f64,
    /// One past the last frame of the scene.
    pub end_frame: u64,
    /// Timestamp where the scene ends (start of the next one, or end of video).
    pub end_pts: f64,
    /// Score of the cut that opened the scene (`None` for the first scene).
    pub score: Option<ScoreParts>,
    /// Frame to export: the sharpest one of the window that starts at `start_frame`.
    pub frame: u64,
    /// Timestamp of `frame`, in seconds.
    pub frame_pts: f64,
    /// Laplacian variance of `frame` at analysis resolution (`None` if not evaluated).
    pub sharpness: Option<f64>,
    /// Seek position that lands exactly on `frame`.
    pub seek: f64,
    /// Source keyframe from which `frame` is decoded.
    pub gop_start: u64,
}

/// Settings shared by every export.
#[derive(Debug, Clone)]
pub struct ExportSettings {
    pub tools: FfmpegTools,
    pub input: PathBuf,
    pub out_dir: PathBuf,
    pub format: OutputFormat,
    pub quality: u8,
    pub width: u32,
    pub height: u32,
    /// Whether the export size differs from the decoded frame size.
    pub resize: bool,
}

/// Metadata of a detected or exported scene, as written to `scenes.json`.
#[derive(Debug, Clone, Serialize)]
pub struct ExportedScene {
    pub index: usize,
    /// Frame actually exported (may follow the cut when the sharpest frame is chosen).
    pub frame: u64,
    pub timestamp: String,
    pub seconds: f64,
    /// First frame of the scene.
    pub cut_frame: u64,
    pub cut_timestamp: String,
    pub cut_seconds: f64,
    /// Hybrid score of the cut; `null` for the first scene.
    pub score: Option<f32>,
    pub hist_diff: Option<f32>,
    pub spatial_diff: Option<f32>,
    /// Laplacian variance of the exported frame at analysis resolution; `null` when the window is 1 or in `--json-only` mode.
    pub sharpness: Option<f64>,
    pub end_frame: u64,
    pub end_timestamp: String,
    pub end_seconds: f64,
    pub duration: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
}

/// Converts detected `SceneJob`s into `ExportedScene` metadata without exporting images.
pub fn scenes_without_export(scenes: &[SceneJob]) -> Vec<ExportedScene> {
    scenes
        .iter()
        .map(|job| ExportedScene {
            index: job.index,
            frame: job.frame,
            timestamp: format_timestamp(job.frame_pts),
            seconds: round_ms(job.frame_pts),
            cut_frame: job.start_frame,
            cut_timestamp: format_timestamp(job.start_pts),
            cut_seconds: round_ms(job.start_pts),
            score: job.score.map(|s| round4(s.combined)),
            hist_diff: job.score.map(|s| round4(s.hist)),
            spatial_diff: job.score.map(|s| round4(s.spatial)),
            sharpness: None,
            end_frame: job.end_frame,
            end_timestamp: format_timestamp(job.end_pts),
            end_seconds: round_ms(job.end_pts),
            duration: round_ms((job.end_pts - job.start_pts).max(0.0)),
            file: None,
        })
        .collect()
}

/// Exports all scenes. Scenes that are close together share one ffmpeg process.
/// Results are sorted by scene index, and `progress` is told about every scene
/// written.
///
/// Work runs on the current rayon thread pool, whose size sets how many scenes are
/// processed at once; no pool is created per call. To use a different limit,
/// build one `rayon::ThreadPool` and call this function inside its `install`.
pub fn export_all(
    scenes: &[SceneJob],
    settings: &ExportSettings,
    progress: Option<&dyn ProgressReporter>,
) -> Result<Vec<ExportedScene>> {
    let jobs = rayon::current_num_threads();
    let groups = group_scenes(scenes, jobs);
    // With fewer groups than workers, each group encodes several frames at once.
    let batch = jobs.div_ceil(groups.len().max(1));
    let exported = groups
        .par_iter()
        .map(|group| export_group(group, settings, batch, progress))
        .collect::<Result<Vec<_>>>()?;

    let mut results: Vec<ExportedScene> = exported.into_iter().flatten().collect();

    results.sort_by_key(|s| s.index);
    Ok(results)
}

/// Splits the scenes into runs that are extracted by a single ffmpeg process.
///
/// Scenes whose frames depend on the same GOP stay together, since separate
/// processes would decode it repeatedly. Neighbouring GOPs are merged too while
/// the gap is short and there is still enough work for every worker.
fn group_scenes(scenes: &[SceneJob], jobs: usize) -> Vec<&[SceneJob]> {
    let share = scenes.len().div_ceil(jobs.max(1));
    let mut groups = Vec::new();
    let mut first = 0;
    for i in 1..scenes.len() {
        let (prev, cur) = (&scenes[i - 1], &scenes[i]);
        let len = i - first;
        let same_gop = cur.gop_start <= prev.frame;
        let near = cur.gop_start.saturating_sub(prev.frame) <= MERGE_GAP_FRAMES;
        if len >= MAX_GROUP_SCENES || !(same_gop || (near && len < share)) {
            groups.push(&scenes[first..i]);
            first = i;
        }
    }
    if first < scenes.len() {
        groups.push(&scenes[first..]);
    }
    groups
}

/// Extracts one full-quality frame per scene of `group` with a single ffmpeg
/// process and writes them to disk, encoding up to `batch` frames in parallel.
fn export_group(
    group: &[SceneJob],
    settings: &ExportSettings,
    batch: usize,
    progress: Option<&dyn ProgressReporter>,
) -> Result<Vec<ExportedScene>> {
    let first = &group[0];
    let offsets: Vec<u64> = group.iter().map(|job| job.frame - first.frame).collect();
    let mut stream = FrameStream::extraction(
        &settings.tools,
        &settings.input,
        first.seek,
        &offsets,
        settings.width,
        settings.height,
        settings.resize,
    )?;

    let mut exported = Vec::with_capacity(group.len());
    for chunk in group.chunks(batch.max(1)) {
        let mut frames = Vec::with_capacity(chunk.len());
        for job in chunk {
            let Some(frame) = stream.next_frame(Vec::new())? else {
                stream
                    .finish()
                    .map_err(|e| FramecutError::from(e).in_scene(job.index))?;
                let missing = FramecutError::MissingFrame {
                    timestamp: format_timestamp(job.frame_pts),
                    frame: job.frame,
                };
                return Err(missing.in_scene(job.index));
            };
            frames.push((job, frame.data));
        }
        let written = frames
            .par_iter()
            .map(|(job, pixels)| {
                let res = write_scene(job, pixels, settings).map_err(|e| e.in_scene(job.index));
                if let Some(progress) = progress {
                    progress.advance(1);
                }
                res
            })
            .collect::<Result<Vec<_>>>()?;
        exported.extend(written);
    }
    stream.finish()?;
    Ok(exported)
}

/// Encodes the frame chosen for a scene and returns its metadata.
fn write_scene(job: &SceneJob, pixels: &[u8], settings: &ExportSettings) -> Result<ExportedScene> {
    let file_name = format!(
        "{}.{}",
        file_stem(job.index, job.start_pts),
        settings.format.extension()
    );
    let path = settings.out_dir.join(&file_name);
    write_image(
        &path,
        pixels,
        settings.width,
        settings.height,
        settings.format,
        settings.quality,
    )?;

    Ok(ExportedScene {
        index: job.index,
        frame: job.frame,
        timestamp: format_timestamp(job.frame_pts),
        seconds: round_ms(job.frame_pts),
        cut_frame: job.start_frame,
        cut_timestamp: format_timestamp(job.start_pts),
        cut_seconds: round_ms(job.start_pts),
        score: job.score.map(|s| round4(s.combined)),
        hist_diff: job.score.map(|s| round4(s.hist)),
        spatial_diff: job.score.map(|s| round4(s.spatial)),
        sharpness: job.sharpness.map(|s| (s * 100.0).round() / 100.0),
        end_frame: job.end_frame,
        end_timestamp: format_timestamp(job.end_pts),
        end_seconds: round_ms(job.end_pts),
        duration: round_ms((job.end_pts - job.start_pts).max(0.0)),
        file: Some(file_name),
    })
}

/// Encodes packed RGB24 pixels to `path` in the requested format.
pub fn write_image(
    path: &Path,
    rgb: &[u8],
    width: u32,
    height: u32,
    format: OutputFormat,
    quality: u8,
) -> Result<()> {
    encode_image(path, rgb, width, height, format, quality).map_err(|e| FramecutError::WriteFile {
        path: path.to_path_buf(),
        source: match e {
            ImageError::IoError(e) => e,
            e => io::Error::other(e),
        },
    })
}

fn encode_image(
    path: &Path,
    rgb: &[u8],
    width: u32,
    height: u32,
    format: OutputFormat,
    quality: u8,
) -> ImageResult<()> {
    let file = File::create(path)?;
    let mut out = BufWriter::new(file);
    match format {
        OutputFormat::Jpg => JpegEncoder::new_with_quality(&mut out, quality).write_image(
            rgb,
            width,
            height,
            ExtendedColorType::Rgb8,
        )?,
        OutputFormat::Png => {
            PngEncoder::new(&mut out).write_image(rgb, width, height, ExtendedColorType::Rgb8)?
        }
        OutputFormat::Webp => write_webp(&mut out, rgb, width, height, quality)?,
    }
    out.flush()?;
    Ok(())
}

#[cfg(feature = "webp-lossy")]
fn write_webp<W: Write>(
    out: &mut W,
    rgb: &[u8],
    width: u32,
    height: u32,
    quality: u8,
) -> ImageResult<()> {
    let encoder = webp::Encoder::from_rgb(rgb, width, height);
    let data = if quality >= 100 {
        encoder.encode_lossless()
    } else {
        encoder.encode(quality as f32)
    };
    out.write_all(&data)?;
    Ok(())
}

#[cfg(not(feature = "webp-lossy"))]
fn write_webp<W: Write>(
    out: &mut W,
    rgb: &[u8],
    width: u32,
    height: u32,
    _quality: u8,
) -> ImageResult<()> {
    image::codecs::webp::WebPEncoder::new_lossless(out).write_image(
        rgb,
        width,
        height,
        ExtendedColorType::Rgb8,
    )?;
    Ok(())
}

/// Whether `--quality` affects WebP output in this build.
pub const WEBP_IS_LOSSY: bool = cfg!(feature = "webp-lossy");

/// Formats seconds as `HH:MM:SS.mmm`.
pub fn format_timestamp(seconds: f64) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let s = (total_ms / 1000) % 60;
    let m = (total_ms / 60_000) % 60;
    let h = total_ms / 3_600_000;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

/// File name without extension: `scene_0001_00m12s`, or `scene_0001_01h02m03s`
/// for videos longer than an hour.
pub fn file_stem(index: usize, seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    let (h, m, s) = (total / 3600, (total / 60) % 60, total % 60);
    if h > 0 {
        format!("scene_{index:04}_{h:02}h{m:02}m{s:02}s")
    } else {
        format!("scene_{index:04}_{m:02}m{s:02}s")
    }
}

fn round_ms(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f32) -> f32 {
    (v * 10_000.0).round() / 10_000.0
}

fn is_zero_f32(v: &f32) -> bool {
    v.abs() <= f32::EPSILON
}

/// Parameters recorded in the report.
#[derive(Debug, Serialize)]
pub struct ReportSettings {
    pub threshold: f32,
    pub transition_sensitivity: f32,
    pub min_scene_len: f64,
    pub flash_len: f64,
    pub hist_weight: f32,
    pub sharpest_window: u32,
    #[serde(skip_serializing_if = "is_zero_f32")]
    pub keyframe_pos: f32,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub skip_blank: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
    pub analysis_width: u32,
    pub analysis_height: u32,
    pub export_width: u32,
    pub export_height: u32,
    pub format: &'static str,
    pub quality: u8,
    pub hwaccel: bool,
}

#[derive(Debug, Serialize)]
struct Report<'a> {
    tool: &'static str,
    version: &'static str,
    input: String,
    video: &'a VideoInfo,
    settings: &'a ReportSettings,
    total_frames: u64,
    scene_count: usize,
    scenes: &'a [ExportedScene],
}

/// Writes the JSON report to any [`Write`] sink (e.g. a file or `std::io::stdout()`).
pub fn write_report_to_writer<W: Write>(
    mut writer: W,
    input: &Path,
    video: &VideoInfo,
    settings: &ReportSettings,
    total_frames: u64,
    scenes: &[ExportedScene],
) -> Result<()> {
    let report = Report {
        tool: env!("CARGO_PKG_NAME"),
        version: env!("CARGO_PKG_VERSION"),
        input: input.display().to_string(),
        video,
        settings,
        total_frames,
        scene_count: scenes.len(),
        scenes,
    };
    serde_json::to_writer_pretty(&mut writer, &report)
        .map_err(io::Error::from)
        .and_then(|()| writer.write_all(b"\n"))
        .and_then(|()| writer.flush())
        .map_err(FramecutError::WriteReport)
}

/// Writes `scenes.json` into `out_dir` and returns its path.
pub fn write_report(
    out_dir: &Path,
    input: &Path,
    video: &VideoInfo,
    settings: &ReportSettings,
    total_frames: u64,
    scenes: &[ExportedScene],
) -> Result<PathBuf> {
    let path = out_dir.join("scenes.json");
    write_report_file(&path, input, video, settings, total_frames, scenes)?;
    Ok(path)
}

/// Writes the JSON report to `path`, creating parent directories if needed.
pub fn write_report_file(
    path: &Path,
    input: &Path,
    video: &VideoInfo,
    settings: &ReportSettings,
    total_frames: u64,
    scenes: &[ExportedScene],
) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|source| FramecutError::CreateDir {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let file = File::create(path).map_err(|source| FramecutError::WriteFile {
        path: path.to_path_buf(),
        source,
    })?;
    let out = BufWriter::new(file);
    write_report_to_writer(out, input, video, settings, total_frames, scenes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps() {
        assert_eq!(format_timestamp(0.0), "00:00:00.000");
        assert_eq!(format_timestamp(12.3456), "00:00:12.346");
        assert_eq!(format_timestamp(3725.5), "01:02:05.500");
        assert_eq!(format_timestamp(59.9996), "00:01:00.000");
        assert_eq!(format_timestamp(-1.0), "00:00:00.000");
    }

    #[test]
    fn file_stems() {
        assert_eq!(file_stem(1, 12.9), "scene_0001_00m12s");
        assert_eq!(file_stem(42, 754.0), "scene_0042_12m34s");
        assert_eq!(file_stem(7, 3723.0), "scene_0007_01h02m03s");
    }

    fn job(index: usize, frame: u64, gop_start: u64) -> SceneJob {
        SceneJob {
            index,
            start_frame: frame,
            start_pts: 0.0,
            end_frame: frame + 1,
            end_pts: 0.0,
            score: None,
            frame,
            frame_pts: 0.0,
            sharpness: None,
            seek: 0.0,
            gop_start,
        }
    }

    fn group_sizes(scenes: &[SceneJob], jobs: usize) -> Vec<usize> {
        group_scenes(scenes, jobs).iter().map(|g| g.len()).collect()
    }

    #[test]
    fn groups_scenes_by_gop() {
        // Three scenes in one GOP, a nearby GOP and a distant one.
        let scenes = [
            job(1, 0, 0),
            job(2, 60, 0),
            job(3, 200, 0),
            job(4, 260, 240),
            job(5, 900, 890),
        ];
        assert_eq!(group_sizes(&scenes, 1), vec![4, 1]);
        // With more workers, neighbouring GOPs are extracted in parallel.
        assert_eq!(group_sizes(&scenes, 4), vec![3, 1, 1]);
        assert!(group_sizes(&[], 4).is_empty());
    }

    #[test]
    fn groups_have_a_maximum_size() {
        let scenes: Vec<SceneJob> = (0..100).map(|i| job(i + 1, i as u64 * 20, 0)).collect();
        assert_eq!(group_sizes(&scenes, 4), vec![64, 36]);
    }

    #[test]
    fn writes_every_format() {
        let dir = std::env::temp_dir().join(format!("framecut-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (w, h) = (16u32, 8u32);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        for fmt in [OutputFormat::Jpg, OutputFormat::Png, OutputFormat::Webp] {
            let path = dir.join(format!("t.{}", fmt.extension()));
            write_image(&path, &rgb, w, h, fmt, 80).unwrap();
            let img = image::open(&path).unwrap();
            assert_eq!((img.width(), img.height()), (w, h));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
