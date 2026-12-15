//! Full-quality frame extraction, sharpest-frame selection, parallel image
//! encoding and the JSON report.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder};
use indicatif::ProgressBar;
use rayon::prelude::*;
use serde::Serialize;

use crate::decoder::{FfmpegTools, FrameStream, VideoInfo};
use crate::detector::{laplacian_variance, rgb_to_luma, ScoreParts};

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
    /// Seek position that lands exactly on `start_frame`.
    pub seek: f64,
    /// Timestamps of the candidate frames for the sharpness window,
    /// starting at `start_frame`.
    pub window_pts: Vec<f64>,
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
    /// Hybrid score of the cut; `null` for the first scene.
    pub score: Option<f32>,
    pub hist_diff: Option<f32>,
    pub spatial_diff: Option<f32>,
    /// Laplacian variance of the exported frame; `null` when the window is 1 or in `--json-only` mode.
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
            frame: job.start_frame,
            timestamp: format_timestamp(job.start_pts),
            seconds: round_ms(job.start_pts),
            cut_frame: job.start_frame,
            cut_timestamp: format_timestamp(job.start_pts),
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

/// Exports all scenes using `jobs` worker threads. Results are sorted by scene index.
pub fn export_all(
    scenes: &[SceneJob],
    settings: &ExportSettings,
    jobs: usize,
    progress: &ProgressBar,
) -> Result<Vec<ExportedScene>> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs.max(1))
        .thread_name(|i| format!("export-{i}"))
        .build()
        .context("could not create the export thread pool")?;

    let mut results = pool.install(|| {
        scenes
            .par_iter()
            .map(|job| {
                let res = export_scene(job, settings)
                    .with_context(|| format!("failed to export scene {}", job.index));
                progress.inc(1);
                res
            })
            .collect::<Result<Vec<_>>>()
    })?;

    results.sort_by_key(|s| s.index);
    Ok(results)
}

/// Extracts the candidate frames of one scene at full quality, keeps the
/// sharpest one and writes it to disk.
pub fn export_scene(job: &SceneJob, settings: &ExportSettings) -> Result<ExportedScene> {
    let count = job.window_pts.len().max(1);
    let evaluate = count > 1;
    let (w, h) = (settings.width as usize, settings.height as usize);

    let mut stream = FrameStream::extraction(
        &settings.tools,
        &settings.input,
        job.seek,
        count,
        settings.width,
        settings.height,
    )?;

    let mut best: Option<(usize, f64, Vec<u8>)> = None;
    let mut offset = 0usize;
    while offset < count {
        let Some(frame) = stream.next_frame()? else {
            break;
        };
        let sharpness = if evaluate {
            laplacian_variance(&rgb_to_luma(&frame.data), w, h)
        } else {
            0.0
        };
        if best.as_ref().map_or(true, |(_, s, _)| sharpness > *s) {
            best = Some((offset, sharpness, frame.data));
        }
        offset += 1;
    }
    stream.finish()?;

    let Some((best_offset, sharpness, pixels)) = best else {
        bail!(
            "ffmpeg returned no frame at {} (frame {})",
            format_timestamp(job.start_pts),
            job.start_frame
        );
    };

    let frame = job.start_frame + best_offset as u64;
    let seconds = job
        .window_pts
        .get(best_offset)
        .copied()
        .unwrap_or(job.start_pts);

    let file_name = format!(
        "{}.{}",
        file_stem(job.index, job.start_pts),
        settings.format.extension()
    );
    let path = settings.out_dir.join(&file_name);
    write_image(
        &path,
        &pixels,
        settings.width,
        settings.height,
        settings.format,
        settings.quality,
    )
    .with_context(|| format!("could not write {}", path.display()))?;

    Ok(ExportedScene {
        index: job.index,
        frame,
        timestamp: format_timestamp(seconds),
        seconds: round_ms(seconds),
        cut_frame: job.start_frame,
        cut_timestamp: format_timestamp(job.start_pts),
        score: job.score.map(|s| round4(s.combined)),
        hist_diff: job.score.map(|s| round4(s.hist)),
        spatial_diff: job.score.map(|s| round4(s.spatial)),
        sharpness: evaluate.then(|| (sharpness * 100.0).round() / 100.0),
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
) -> Result<()> {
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
) -> Result<()> {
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

/// Parameters recorded in the report.
#[derive(Debug, Serialize)]
pub struct ReportSettings {
    pub threshold: f32,
    pub min_scene_len: f64,
    pub flash_len: f64,
    pub hist_weight: f32,
    pub sharpest_window: u32,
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
    serde_json::to_writer_pretty(&mut writer, &report)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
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
        std::fs::create_dir_all(parent)
            .with_context(|| format!("could not create directory {}", parent.display()))?;
    }
    let file =
        File::create(path).with_context(|| format!("could not create {}", path.display()))?;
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
