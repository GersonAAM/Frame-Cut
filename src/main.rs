mod cli;
mod decoder;
mod detector;
mod exporter;

use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;

use cli::{Cli, OutputFormat};
use decoder::{DecodedFrame, FfmpegTools, FrameStream, VideoInfo};
use detector::{scene_score, Cut, DetectorConfig, FrameFeatures, ScoreParts, ShotDetector};
use exporter::{ExportSettings, ReportSettings, SceneJob};

/// Frames handed from the decoder thread to the analysis stage at once.
const BATCH_SIZE: usize = 64;
/// Batches buffered between decoding and analysis.
const BATCH_QUEUE: usize = 4;

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

/// Output of the detection pass.
struct Analysis {
    /// Presentation time of every decoded frame, by index.
    pts: Vec<f64>,
    cuts: Vec<Cut>,
}

fn run(cli: Cli) -> Result<()> {
    let started = Instant::now();

    if !cli.input.is_file() {
        bail!("input file not found: {}", cli.input.display());
    }

    let tools = FfmpegTools {
        ffmpeg: cli.ffmpeg.clone(),
        ffprobe: cli.ffprobe.clone(),
        hwaccel: cli.hwaccel,
    };
    let ffmpeg_version = tools.verify()?;

    let info = decoder::probe(&tools, &cli.input)
        .with_context(|| format!("could not probe {}", cli.input.display()))?;
    let (aw, ah) = info.analysis_size(cli.analysis_width);
    let (ew, eh) = info.export_size(cli.max_width);

    std::fs::create_dir_all(&cli.output)
        .with_context(|| format!("could not create output directory {}", cli.output.display()))?;

    if cli.format == OutputFormat::Webp && !exporter::WEBP_IS_LOSSY && !cli.quiet {
        eprintln!("note: this build writes lossless WebP; --quality is ignored");
    }

    if !cli.quiet {
        eprintln!("{ffmpeg_version}");
        eprintln!(
            "input: {} | {} {}x{} @ {:.3} fps{}{}",
            cli.input.display(),
            info.codec,
            info.width,
            info.height,
            info.fps,
            info.duration
                .map(|d| format!(" | {}", exporter::format_timestamp(d)))
                .unwrap_or_default(),
            if info.rotation != 0 {
                format!(" | rotated {}°", info.rotation)
            } else {
                String::new()
            },
        );
        eprintln!(
            "analysis {aw}x{ah} | export {ew}x{eh} {} | threshold {:.2} | min scene {:.2}s | flash {:.2}s",
            cli.format.extension(),
            cli.threshold,
            cli.min_scene_len,
            cli.flash_len
        );
    }

    // Pass 1: low-resolution detection.
    let analysis = analyze(&cli, &tools, &info, aw, ah)?;
    let total_frames = analysis.pts.len() as u64;
    if total_frames == 0 {
        bail!("ffmpeg decoded no frames from {}", cli.input.display());
    }

    // Pass 2: full-quality extraction of one frame per scene.
    let scenes = build_scene_jobs(&analysis, &info, cli.sharpest_window as usize);
    let jobs = cli.jobs.map(|j| j as usize).unwrap_or_else(default_jobs);
    let settings = ExportSettings {
        tools,
        input: cli.input.clone(),
        out_dir: cli.output.clone(),
        format: cli.format,
        quality: cli.quality,
        width: ew,
        height: eh,
    };

    let progress = make_bar(scenes.len() as u64, "export", "scenes", cli.quiet);
    let exported = exporter::export_all(&scenes, &settings, jobs, &progress)?;
    progress.finish_and_clear();

    let report_path = if cli.json {
        let report_settings = ReportSettings {
            threshold: cli.threshold,
            min_scene_len: cli.min_scene_len,
            flash_len: cli.flash_len,
            hist_weight: cli.hist_weight,
            sharpest_window: cli.sharpest_window,
            analysis_width: aw,
            analysis_height: ah,
            export_width: ew,
            export_height: eh,
            format: cli.format.extension(),
            quality: cli.quality,
            hwaccel: cli.hwaccel,
        };
        Some(exporter::write_report(
            &cli.output,
            &cli.input,
            &info,
            &report_settings,
            total_frames,
            &exported,
        )?)
    } else {
        None
    };

    if !cli.quiet {
        let elapsed = started.elapsed().as_secs_f64();
        println!(
            "{} scenes from {} frames in {:.2}s ({:.0} fps) -> {}",
            exported.len(),
            total_frames,
            elapsed,
            total_frames as f64 / elapsed.max(1e-6),
            cli.output.display()
        );
        if let Some(path) = report_path {
            println!("report: {}", path.display());
        }
    }
    Ok(())
}

/// Decodes the low-resolution stream and runs the cut detector.
///
/// A dedicated thread reads frames from ffmpeg and hands them over in batches;
/// features and pairwise scores of each batch are computed in parallel, and the
/// threshold/cooldown logic runs sequentially in frame order.
fn analyze(cli: &Cli, tools: &FfmpegTools, info: &VideoInfo, aw: u32, ah: u32) -> Result<Analysis> {
    let stream = FrameStream::analysis(tools, &cli.input, aw, ah)?;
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
                        // The consumer stopped; dropping the stream kills ffmpeg.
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

    let progress = match info.estimated_frames() {
        Some(n) => make_bar(n, "analyze", "frames", cli.quiet),
        None => make_spinner("analyze", cli.quiet),
    };

    let mut detector = ShotDetector::new(
        DetectorConfig {
            threshold: cli.threshold,
            min_scene_len: cli.min_scene_len,
        },
        cli.hist_weight,
        cli.flash_len,
    );
    let mut pts_table: Vec<f64> =
        Vec::with_capacity(info.estimated_frames().unwrap_or(0) as usize + 16);
    let mut cuts = Vec::new();
    let mut prev: Option<FrameFeatures> = None;
    let fps = info.fps;
    let hist_weight = cli.hist_weight;

    for batch in rx {
        let mut features: Vec<FrameFeatures> = batch
            .par_iter()
            .map(|f| FrameFeatures::from_rgb(&f.data, w, h))
            .collect();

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

        progress.inc(batch.len() as u64);
        if progress
            .length()
            .is_some_and(|len| progress.position() > len)
        {
            progress.set_length(progress.position());
        }
        prev = features.pop();
    }

    cuts.extend(detector.finish());
    progress.finish_and_clear();
    reader
        .join()
        .map_err(|_| anyhow!("decoder thread panicked"))?
        .context("decoding failed")?;

    Ok(Analysis {
        pts: pts_table,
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
            // Seek halfway between the previous frame and the cut so that rounding
            // in the container timestamps cannot land on the wrong frame.
            let seek = if start == 0 {
                0.0
            } else {
                let prev = pts[start as usize - 1];
                (prev + (start_pts - prev) * 0.5).max(0.0)
            };
            let len = ((end - start) as usize).min(window.max(1));
            let window_pts = pts[start as usize..start as usize + len].to_vec();
            SceneJob {
                index: i + 1,
                start_frame: start,
                start_pts,
                end_frame: end,
                end_pts,
                score,
                seek,
                window_pts,
            }
        })
        .collect()
}

fn default_jobs() -> usize {
    thread::available_parallelism()
        .map(|n| (n.get() / 2).max(1))
        .unwrap_or(2)
}

fn bar_style(unit: &str) -> ProgressStyle {
    ProgressStyle::with_template(&format!(
        "{{prefix:>8}} [{{bar:36}}] {{pos}}/{{len}} {unit}  {{per_sec:>10}}  {{elapsed_precise}} eta {{eta}}"
    ))
    .expect("valid progress template")
    .progress_chars("=> ")
}

fn make_bar(len: u64, prefix: &'static str, unit: &str, quiet: bool) -> ProgressBar {
    if quiet {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new(len)
        .with_style(bar_style(unit))
        .with_prefix(prefix);
    pb.enable_steady_tick(Duration::from_millis(200));
    pb
}

fn make_spinner(prefix: &'static str, quiet: bool) -> ProgressBar {
    if quiet {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new_spinner()
        .with_style(
            ProgressStyle::with_template(
                "{prefix:>8} {spinner} {pos} frames  {per_sec}  {elapsed_precise}",
            )
            .expect("valid progress template")
            .tick_chars("-\\|/ "),
        )
        .with_prefix(prefix);
    pb.enable_steady_tick(Duration::from_millis(120));
    pb
}
