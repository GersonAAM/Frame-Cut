mod cli;

use std::io;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};

use cli::Cli;
use framecut::decoder::FfmpegTools;
use framecut::exporter::{self, ExportSettings, OutputFormat, ReportSettings};
use framecut::{detect_scenes_with_info, DetectionOptions};

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    let started = Instant::now();

    if !cli.input.is_file() {
        bail!("input file not found: {}", cli.input.display());
    }
    if cli.json_only && cli.contact_sheet {
        bail!("--contact-sheet cannot be used with --json-only because no images are exported");
    }

    let start_sec = cli.start.unwrap_or(0.0);
    if let Some(end_sec) = cli.end {
        if end_sec <= start_sec {
            bail!("--end ({end_sec:.3}s) must be greater than --start ({start_sec:.3}s)");
        }
    }

    let tools = FfmpegTools {
        ffmpeg: cli.ffmpeg.clone(),
        ffprobe: cli.ffprobe.clone(),
        hwaccel: cli.hwaccel,
    };
    let format: OutputFormat = cli.format.into();
    let want_json = cli.json || cli.json_only || cli.json_out.is_some();
    let writing_stdout = cli.json_out.as_deref() == Some(Path::new("-"));

    // Probe upfront so we can display video info and initialize the progress bar.
    let info = framecut::decoder::probe(&tools, &cli.input)
        .with_context(|| format!("could not probe {}", cli.input.display()))?;
    let (aw, ah) = info.analysis_size(cli.analysis_width);
    let (ew, eh) = info.export_size(cli.max_width);

    let needs_out_dir = !cli.json_only
        || (want_json && cli.json_out.is_none())
        || cli.html
        || cli.contact_sheet
        || cli.csv
        || cli.edl
        || cli.split_video;
    if needs_out_dir {
        std::fs::create_dir_all(&cli.output)
            .with_context(|| format!("could not create output directory {}", cli.output.display()))?;
    }

    if !cli.json_only && format == OutputFormat::Webp && !exporter::WEBP_IS_LOSSY && !cli.quiet {
        eprintln!("note: this build writes lossless WebP; --quality is ignored");
    }

    if !cli.quiet {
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
        let range_note = match (cli.start, cli.end) {
            (Some(s), Some(e)) => format!(
                " | range {}..{}",
                exporter::format_timestamp(s),
                exporter::format_timestamp(e)
            ),
            (Some(s), None) => format!(" | from {}", exporter::format_timestamp(s)),
            (None, Some(e)) => format!(" | until {}", exporter::format_timestamp(e)),
            (None, None) => String::new(),
        };
        eprintln!(
            "analysis {aw}x{ah} | export {} | threshold {:.2} | transitions {:.2} | min scene {:.2}s | flash {:.2}s{range_note}",
            if cli.json_only {
                "json-only".to_string()
            } else {
                format!("{ew}x{eh} {}", format.extension())
            },
            cli.threshold,
            cli.transition_sensitivity,
            cli.min_scene_len,
            cli.flash_len
        );
    }

    let analyze_pb = match info.estimated_frames_in_range(cli.start, cli.end) {
        Some(n) => make_bar(n, "analyze", "frames", cli.quiet),
        None => make_spinner("analyze", cli.quiet),
    };

    let opts = DetectionOptions {
        tools: tools.clone(),
        threshold: cli.threshold,
        transition_sensitivity: cli.transition_sensitivity,
        min_scene_len: cli.min_scene_len,
        flash_len: cli.flash_len,
        hist_weight: cli.hist_weight,
        analysis_width: cli.analysis_width,
        // Without image export there is no frame to choose.
        sharpest_window: if cli.json_only {
            1
        } else {
            cli.sharpest_window
        },
        keyframe_pos: cli.keyframe_pos,
        skip_blank: cli.skip_blank,
        start_time: cli.start,
        end_time: cli.end,
    };
    let detection = detect_scenes_with_info(
        &cli.input,
        info,
        &opts,
        Some(&|frames| {
            analyze_pb.inc(frames);
            // The frame count is an estimate and may fall short.
            if analyze_pb
                .length()
                .is_some_and(|len| analyze_pb.position() > len)
            {
                analyze_pb.set_length(analyze_pb.position());
            }
        }),
    )?;
    analyze_pb.finish_and_clear();

    let jobs = cli.jobs.map(|j| j as usize).unwrap_or_else(default_jobs);
    let export_pool = (!cli.json_only || cli.split_video)
        .then(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(jobs)
                .thread_name(|i| format!("export-{i}"))
                .build()
                .context("could not create the export thread pool")
        })
        .transpose()?;

    let exported = if cli.json_only {
        exporter::scenes_without_export(&detection.scenes)
    } else {
        let settings = ExportSettings {
            tools: tools.clone(),
            input: cli.input.clone(),
            out_dir: cli.output.clone(),
            format,
            quality: cli.quality,
            width: ew,
            height: eh,
            resize: !detection.info.is_native_size(ew, eh),
        };
        let progress = make_bar(detection.scenes.len() as u64, "export", "scenes", cli.quiet);
        let pool = export_pool.as_ref().expect("pool built for image export");
        let res = pool.install(|| {
            exporter::export_all(
                &detection.scenes,
                &settings,
                Some(&|scenes| progress.inc(scenes)),
            )
        })?;
        progress.finish_and_clear();
        res
    };

    let split_count = if cli.split_video {
        let split_settings = exporter::SplitSettings {
            tools,
            input: cli.input.clone(),
            out_dir: cli.output.clone(),
            mode: if cli.split_copy {
                exporter::SplitMode::Copy
            } else {
                exporter::SplitMode::Accurate
            },
        };
        let progress = make_bar(detection.scenes.len() as u64, "clips", "clips", cli.quiet);
        let pool = export_pool.as_ref().expect("pool built for clip export");
        let clips = pool.install(|| {
            exporter::split_video_scenes(
                &detection.scenes,
                &split_settings,
                Some(&|n| progress.inc(n)),
            )
        })?;
        progress.finish_and_clear();
        Some(clips.len())
    } else {
        None
    };

    let report_settings = ReportSettings {
        threshold: cli.threshold,
        transition_sensitivity: cli.transition_sensitivity,
        min_scene_len: cli.min_scene_len,
        flash_len: cli.flash_len,
        hist_weight: cli.hist_weight,
        sharpest_window: cli.sharpest_window,
        keyframe_pos: cli.keyframe_pos,
        skip_blank: cli.skip_blank,
        start: cli.start,
        end: cli.end,
        analysis_width: detection.analysis_width,
        analysis_height: detection.analysis_height,
        export_width: ew,
        export_height: eh,
        format: format.extension(),
        quality: cli.quality,
        hwaccel: cli.hwaccel,
    };

    let contact_sheet_path = if cli.contact_sheet {
        exporter::write_contact_sheet(
            &cli.output,
            &detection.info,
            &exported,
            &exporter::ContactSheetOptions {
                columns: cli.contact_cols,
                thumb_width: 360,
                format,
                quality: cli.quality,
            },
        )?
    } else {
        None
    };

    let html_path = if cli.html {
        Some(exporter::write_html_report(
            &cli.output,
            &cli.input,
            &detection.info,
            &report_settings,
            detection.total_frames,
            &exported,
        )?)
    } else {
        None
    };

    let csv_path = if cli.csv {
        Some(exporter::write_csv_report(&cli.output, &exported)?)
    } else {
        None
    };

    let edl_path = if cli.edl {
        Some(exporter::write_edl_report(
            &cli.output,
            &cli.input,
            &detection.info,
            &exported,
        )?)
    } else {
        None
    };

    let report_path = if want_json {
        match cli.json_out.as_deref() {
            Some(p) if p == Path::new("-") => {
                let stdout = io::stdout().lock();
                exporter::write_report_to_writer(
                    stdout,
                    &cli.input,
                    &detection.info,
                    &report_settings,
                    detection.total_frames,
                    &exported,
                )?;
                None
            }
            Some(path) => {
                exporter::write_report_file(
                    path,
                    &cli.input,
                    &detection.info,
                    &report_settings,
                    detection.total_frames,
                    &exported,
                )?;
                Some(path.to_path_buf())
            }
            None => Some(exporter::write_report(
                &cli.output,
                &cli.input,
                &detection.info,
                &report_settings,
                detection.total_frames,
                &exported,
            )?),
        }
    } else {
        None
    };

    if !cli.quiet {
        let elapsed = started.elapsed().as_secs_f64();
        let summary = if cli.json_only {
            format!(
                "{} scenes from {} frames in {:.2}s ({:.0} fps)",
                exported.len(),
                detection.total_frames,
                elapsed,
                detection.total_frames as f64 / elapsed.max(1e-6),
            )
        } else {
            format!(
                "{} scenes from {} frames in {:.2}s ({:.0} fps) -> {}",
                exported.len(),
                detection.total_frames,
                elapsed,
                detection.total_frames as f64 / elapsed.max(1e-6),
                cli.output.display()
            )
        };
        if writing_stdout {
            eprintln!("{summary}");
        } else {
            println!("{summary}");
            if let Some(path) = report_path {
                println!("report: {}", path.display());
            }
            if let Some(path) = html_path {
                println!("html: {}", path.display());
            }
            if let Some(path) = csv_path {
                println!("csv: {}", path.display());
            }
            if let Some(path) = edl_path {
                println!("edl: {}", path.display());
            }
            if let Some(path) = contact_sheet_path {
                println!("contact sheet: {}", path.display());
            }
            if let Some(n) = split_count {
                println!("video clips: {n} -> {}", cli.output.display());
            }
        }
    }
    Ok(())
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
