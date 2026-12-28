//! Editor timelines (CSV, CMX 3600 EDL) and per-scene video clip splitting.

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::decoder::{run_ffmpeg, FfmpegTools, VideoInfo};
use crate::error::{FramecutError, Result};
use crate::exporter::{file_stem, ExportedScene, SceneJob};
use crate::progress::ProgressReporter;

/// Writes `scenes.csv` into `out_dir` and returns its path.
pub fn write_csv_report(out_dir: &Path, scenes: &[ExportedScene]) -> Result<PathBuf> {
    let path = out_dir.join("scenes.csv");
    let file = File::create(&path).map_err(|source| FramecutError::WriteFile {
        path: path.clone(),
        source,
    })?;
    let mut out = BufWriter::new(file);
    write_csv_to_writer(&mut out, scenes).map_err(|source| FramecutError::WriteFile {
        path: path.clone(),
        source,
    })?;
    Ok(path)
}

fn write_csv_to_writer<W: Write>(w: &mut W, scenes: &[ExportedScene]) -> std::io::Result<()> {
    writeln!(
        w,
        "index,cut_frame,cut_timestamp,cut_seconds,end_frame,end_timestamp,end_seconds,duration,keyframe,keyframe_timestamp,keyframe_seconds,score,hist_diff,spatial_diff,sharpness,file"
    )?;
    for s in scenes {
        writeln!(
            w,
            "{idx},{cf},{cts},{cs:.3},{ef},{ets},{es:.3},{dur:.3},{kf},{kts},{ks:.3},{score},{hist},{spat},{sharp},{file}",
            idx = s.index,
            cf = s.cut_frame,
            cts = csv_cell(&s.cut_timestamp),
            cs = s.cut_seconds,
            ef = s.end_frame,
            ets = csv_cell(&s.end_timestamp),
            es = s.end_seconds,
            dur = s.duration,
            kf = s.frame,
            kts = csv_cell(&s.timestamp),
            ks = s.seconds,
            score = opt_f32(s.score, 4),
            hist = opt_f32(s.hist_diff, 4),
            spat = opt_f32(s.spatial_diff, 4),
            sharp = s.sharpness.map(|v| format!("{v:.2}")).unwrap_or_default(),
            file = csv_cell(s.file.as_deref().unwrap_or("")),
        )?;
    }
    w.flush()
}

fn opt_f32(v: Option<f32>, digits: usize) -> String {
    match v {
        Some(x) => format!("{x:.digits$}"),
        None => String::new(),
    }
}

fn csv_cell(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Writes a CMX 3600 `scenes.edl` timeline into `out_dir` and returns its path.
///
/// Compatible with DaVinci Resolve, Adobe Premiere Pro, Final Cut Pro, Avid, and Blender.
pub fn write_edl_report(
    out_dir: &Path,
    input: &Path,
    video: &VideoInfo,
    scenes: &[ExportedScene],
) -> Result<PathBuf> {
    let path = out_dir.join("scenes.edl");
    let file = File::create(&path).map_err(|source| FramecutError::WriteFile {
        path: path.clone(),
        source,
    })?;
    let mut out = BufWriter::new(file);
    write_edl_to_writer(&mut out, input, video.fps, scenes).map_err(|source| {
        FramecutError::WriteFile {
            path: path.clone(),
            source,
        }
    })?;
    Ok(path)
}

fn write_edl_to_writer<W: Write>(
    w: &mut W,
    input: &Path,
    fps: f64,
    scenes: &[ExportedScene],
) -> std::io::Result<()> {
    let clip_name = input
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| input.to_string_lossy());
    let title: String = input
        .file_stem()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| clip_name.clone())
        .chars()
        .filter(|c| !matches!(c, '\r' | '\n'))
        .take(70)
        .collect();
    let clean_clip: String = clip_name
        .chars()
        .filter(|c| !matches!(c, '\r' | '\n'))
        .collect();

    writeln!(w, "TITLE: {}", if title.is_empty() { "FRAMECUT" } else { &title })?;
    writeln!(w, "FCM: NON-DROP FRAME\n")?;

    let safe_fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        24.0
    };
    let nominal = safe_fps.round().max(1.0) as u64;
    let mut rec_frames: u64 = 0;

    for s in scenes {
        let src_in_frames = (s.cut_seconds.max(0.0) * safe_fps).round() as u64;
        let src_out_frames =
            ((s.end_seconds.max(s.cut_seconds) * safe_fps).round() as u64).max(src_in_frames + 1);
        let dur_frames = src_out_frames - src_in_frames;
        let rec_in_frames = rec_frames;
        let rec_out_frames = rec_in_frames + dur_frames;
        rec_frames = rec_out_frames;

        // CMX 3600 traditionally uses 3-digit event numbers, expanding cleanly beyond 999.
        let event = if s.index <= 999 {
            format!("{:03}", s.index)
        } else {
            format!("{}", s.index)
        };
        writeln!(
            w,
            "{event}  AX       V     C        {src_in} {src_out} {rec_in} {rec_out}",
            src_in = frames_to_smpte(src_in_frames, nominal),
            src_out = frames_to_smpte(src_out_frames, nominal),
            rec_in = frames_to_smpte(rec_in_frames, nominal),
            rec_out = frames_to_smpte(rec_out_frames, nominal),
        )?;
        writeln!(w, "* FROM CLIP NAME: {clean_clip}")?;
        if let Some(score) = s.score {
            writeln!(w, "* COMMENT: SCENE {} SCORE {:.4}", s.index, score)?;
        }
        writeln!(w)?;
    }

    w.flush()
}

/// Formats a frame count under a nominal integer timebase as SMPTE `HH:MM:SS:FF`.
pub fn format_smpte_timecode(seconds: f64, fps: f64) -> String {
    let safe_fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        24.0
    };
    let nominal = safe_fps.round().max(1.0) as u64;
    let total_frames = (seconds.max(0.0) * safe_fps).round() as u64;
    frames_to_smpte(total_frames, nominal)
}

fn frames_to_smpte(total_frames: u64, nominal_fps: u64) -> String {
    let base = nominal_fps.max(1);
    let ff = total_frames % base;
    let total_secs = total_frames / base;
    let ss = total_secs % 60;
    let mm = (total_secs / 60) % 60;
    let hh = total_secs / 3600;
    format!("{hh:02}:{mm:02}:{ss:02}:{ff:02}")
}

/// How per-scene video clips are produced by [`split_video_scenes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitMode {
    /// Re-encodes video (H.264) and audio (AAC) into `.mp4` for frame-accurate cuts.
    Accurate,
    /// Lossless stream copy (`-c copy`), keeping the source container extension; fast,
    /// though video boundaries snap to source GOP keyframes.
    Copy,
}

/// Settings for [`split_video_scenes`].
#[derive(Debug, Clone)]
pub struct SplitSettings {
    pub tools: FfmpegTools,
    pub input: PathBuf,
    pub out_dir: PathBuf,
    pub mode: SplitMode,
}

/// Splits `input` into one video clip per scene (`clip_0001_00m00s.<ext>`) in parallel
/// on the current `rayon` thread pool.
pub fn split_video_scenes(
    scenes: &[SceneJob],
    settings: &SplitSettings,
    progress: Option<&dyn ProgressReporter>,
) -> Result<Vec<PathBuf>> {
    let ext = match settings.mode {
        SplitMode::Accurate => "mp4".to_string(),
        SplitMode::Copy => settings
            .input
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .unwrap_or("mp4")
            .to_lowercase(),
    };

    let mut paths: Vec<(usize, PathBuf)> = scenes
        .par_iter()
        .map(|job| -> Result<(usize, PathBuf)> {
            let stem = file_stem(job.index, job.start_pts).replacen("scene_", "clip_", 1);
            let out_path = settings.out_dir.join(format!("{stem}.{ext}"));
            export_single_clip(job, settings, &out_path).map_err(|e| e.in_scene(job.index))?;
            if let Some(p) = progress {
                p.advance(1);
            }
            Ok((job.index, out_path))
        })
        .collect::<Result<Vec<_>>>()?;

    paths.sort_by_key(|(idx, _)| *idx);
    Ok(paths.into_iter().map(|(_, p)| p).collect())
}

fn export_single_clip(job: &SceneJob, settings: &SplitSettings, out_path: &Path) -> Result<()> {
    let duration = (job.end_pts - job.start_pts).max(0.001);
    let mut args: Vec<OsString> = [
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-loglevel",
        "error",
        "-y",
    ]
    .iter()
    .map(OsString::from)
    .collect();

    match settings.mode {
        SplitMode::Copy => {
            if job.start_pts > 0.0 {
                args.push("-ss".into());
                args.push(format!("{:.6}", job.start_pts).into());
            }
            args.push("-t".into());
            args.push(format!("{duration:.6}").into());
            args.push("-i".into());
            args.push(settings.input.as_os_str().to_owned());
            args.extend(
                ["-map", "0:v:0", "-map", "0:a?", "-c", "copy", "-avoid_negative_ts", "make_zero"]
                    .iter()
                    .map(OsString::from),
            );
        }
        SplitMode::Accurate => {
            if job.start_pts > 0.0 {
                args.push("-ss".into());
                args.push(format!("{:.6}", job.start_pts).into());
            }
            args.push("-t".into());
            args.push(format!("{duration:.6}").into());
            args.push("-i".into());
            args.push(settings.input.as_os_str().to_owned());
            args.extend(
                [
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a?",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-movflags",
                    "+faststart",
                ]
                .iter()
                .map(OsString::from),
            );
        }
    }
    args.push(out_path.as_os_str().to_owned());

    run_ffmpeg(&settings.tools, &args)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn sample_scenes() -> Vec<ExportedScene> {
        vec![
            ExportedScene {
                index: 1,
                frame: 0,
                timestamp: "00:00:00.000".into(),
                seconds: 0.0,
                cut_frame: 0,
                cut_timestamp: "00:00:00.000".into(),
                cut_seconds: 0.0,
                score: None,
                hist_diff: None,
                spatial_diff: None,
                sharpness: Some(100.0),
                end_frame: 24,
                end_timestamp: "00:00:01.000".into(),
                end_seconds: 1.0,
                duration: 1.0,
                file: Some("scene_0001_00m00s.jpg".into()),
            },
            ExportedScene {
                index: 2,
                frame: 25,
                timestamp: "00:00:01.042".into(),
                seconds: 1.042,
                cut_frame: 24,
                cut_timestamp: "00:00:01.000".into(),
                cut_seconds: 1.0,
                score: Some(0.8123),
                hist_diff: Some(0.75),
                spatial_diff: Some(0.8746),
                sharpness: Some(210.5),
                end_frame: 60,
                end_timestamp: "00:00:02.500".into(),
                end_seconds: 2.5,
                duration: 1.5,
                file: Some("name,with\"quote.jpg".into()),
            },
        ]
    }

    #[test]
    fn smpte_timecodes_format_accurately() {
        assert_eq!(format_smpte_timecode(0.0, 24.0), "00:00:00:00");
        assert_eq!(format_smpte_timecode(1.5, 24.0), "00:00:01:12");
        assert_eq!(format_smpte_timecode(61.0, 25.0), "00:01:01:00");
    }

    #[test]
    fn writes_valid_csv_and_edl() {
        let scenes = sample_scenes();
        let mut csv_buf = Vec::new();
        write_csv_to_writer(&mut csv_buf, &scenes).unwrap();
        let csv = String::from_utf8(csv_buf).unwrap();
        assert!(csv.starts_with("index,cut_frame,cut_timestamp,cut_seconds,"));
        assert!(csv.contains("\"name,with\"\"quote.jpg\""));
        assert!(csv.contains("0.8123"));

        let mut edl_buf = Vec::new();
        write_edl_to_writer(&mut edl_buf, Path::new("/clips/demo.mp4"), 24.0, &scenes).unwrap();
        let edl = String::from_utf8(edl_buf).unwrap();
        assert!(edl.contains("TITLE: demo"));
        assert!(edl.contains("001  AX       V     C        00:00:00:00 00:00:01:00 00:00:00:00 00:00:01:00"));
        assert!(edl.contains("002  AX       V     C        00:00:01:00 00:00:02:12 00:00:01:00 00:00:02:12"));
        assert!(edl.contains("* FROM CLIP NAME: demo.mp4"));
    }

    #[test]
    fn splits_video_into_scene_clips() {
        let dir = std::env::temp_dir().join(format!("framecut-split-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let video = dir.join("two_shots.mp4");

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
                "color=c=blue:s=160x90:r=10:d=1",
                "-filter_complex",
                "[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p",
                "-c:v",
                "libx264",
                "-g",
                "10",
            ])
            .arg(&video)
            .status();
        let Ok(st) = status else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        assert!(st.success());

        let opts = crate::DetectionOptions::default();
        let res = crate::detect_scenes(&video, &opts, None).unwrap();
        assert_eq!(res.scenes.len(), 2);

        let clips_dir = dir.join("clips");
        std::fs::create_dir_all(&clips_dir).unwrap();
        let clips = split_video_scenes(
            &res.scenes,
            &SplitSettings {
                tools: opts.tools,
                input: video,
                out_dir: clips_dir,
                mode: SplitMode::Accurate,
            },
            None,
        )
        .unwrap();
        assert_eq!(clips.len(), 2);
        for clip in &clips {
            assert!(clip.is_file());
            assert!(std::fs::metadata(clip).unwrap().len() > 256);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
