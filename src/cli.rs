use std::path::PathBuf;

use clap::{Parser, ValueEnum};

/// Detects shot changes in a video and exports one keyframe per scene.
#[derive(Debug, Parser)]
#[command(name = "framecut", version, about, long_about = None)]
pub struct Cli {
    /// Input video file.
    #[arg(short, long, value_name = "PATH")]
    pub input: PathBuf,

    /// Output directory (created if it does not exist).
    #[arg(short, long, value_name = "DIR", default_value = "scenes")]
    pub output: PathBuf,

    /// Cut sensitivity: hybrid score (0.0-1.0) a frame must reach to start a new scene.
    /// Lower values detect more cuts.
    #[arg(short, long, value_name = "FLOAT", default_value_t = 0.32, value_parser = parse_unit)]
    pub threshold: f32,

    /// Gradual transition sensitivity (0.0-1.0) for fades and dissolves.
    /// Higher values detect subtler or slower transitions (0 disables).
    #[arg(
        short = 's',
        long,
        alias = "sensitivity",
        value_name = "FLOAT",
        default_value_t = 0.5,
        value_parser = parse_unit
    )]
    pub transition_sensitivity: f32,

    /// Minimum scene duration in seconds; cuts closer than this to the previous one are ignored.
    #[arg(long, value_name = "SECONDS", default_value_t = 0.5, value_parser = parse_non_negative)]
    pub min_scene_len: f64,

    /// Maximum flash duration in seconds: a cut whose image returns to the previous
    /// shot within this time is discarded as a flash (0 disables the check).
    #[arg(long, value_name = "TIME", default_value_t = 0.2, value_parser = parse_non_negative)]
    pub flash_len: f64,

    /// Start analyzing at this timestamp (seconds or `[HH:]MM:SS[.mmm]`).
    #[arg(long, value_name = "TIME", value_parser = parse_timestamp)]
    pub start: Option<f64>,

    /// Stop analyzing at this timestamp (seconds or `[HH:]MM:SS[.mmm]`).
    #[arg(long, value_name = "TIME", value_parser = parse_timestamp)]
    pub end: Option<f64>,

    /// Output image format.
    #[arg(short, long, value_name = "EXT", value_enum, default_value_t = OutputFormat::Jpg)]
    pub format: OutputFormat,

    /// Compression quality for jpg/webp (1-100).
    #[arg(short, long, value_name = "1-100", default_value_t = 90,
          value_parser = clap::value_parser!(u8).range(1..=100))]
    pub quality: u8,

    /// Frames after each cut evaluated to keep the sharpest one (1 disables the analysis).
    #[arg(long, value_name = "N", default_value_t = 3,
          value_parser = clap::value_parser!(u32).range(1..=120))]
    pub sharpest_window: u32,

    /// Relative position inside each scene (0.0-1.0) where keyframe selection starts
    /// (e.g. 0.15 picks a frame 15% into the scene).
    #[arg(long, value_name = "FLOAT", default_value_t = 0.0, value_parser = parse_unit)]
    pub keyframe_pos: f32,

    /// Discard scenes whose frames are entirely black or featureless (e.g. fade-to-black holds).
    #[arg(long)]
    pub skip_blank: bool,

    /// Write scenes.json with per-scene metadata into the output directory.
    #[arg(long)]
    pub json: bool,

    /// Detect scenes and write JSON with timestamps without exporting keyframe images.
    #[arg(long)]
    pub json_only: bool,

    /// Write the JSON report to this path (use `-` for stdout; implies --json).
    #[arg(long, value_name = "PATH")]
    pub json_out: Option<PathBuf>,

    /// Write a tiled contact_sheet.<ext> overview image to the output directory.
    #[arg(long)]
    pub contact_sheet: bool,

    /// Number of columns in the contact sheet grid (used with --contact-sheet).
    #[arg(long, value_name = "N", default_value_t = 4,
          value_parser = clap::value_parser!(u32).range(1..=32))]
    pub contact_cols: u32,

    /// Write a self-contained visual scenes.html report to the output directory.
    #[arg(long)]
    pub html: bool,

    /// Write scenes.csv with per-scene timestamps and scores to the output directory.
    #[arg(long)]
    pub csv: bool,

    /// Write a CMX 3600 scenes.edl timeline (for DaVinci Resolve, Premiere, FCP) to the output directory.
    #[arg(long)]
    pub edl: bool,

    /// Split the input video into one video clip per detected scene (clip_0001_...mp4).
    #[arg(long)]
    pub split_video: bool,

    /// Use fast stream copy (-c copy) instead of frame-accurate H.264 re-encoding with --split-video.
    #[arg(long)]
    pub split_copy: bool,

    /// Enable FFmpeg hardware-accelerated decoding (-hwaccel auto) in the detection pass.
    #[arg(long)]
    pub hwaccel: bool,

    /// Width of the low-resolution stream used for detection (height keeps the aspect ratio).
    #[arg(long, value_name = "PX", default_value_t = 320,
          value_parser = clap::value_parser!(u32).range(32..=1920))]
    pub analysis_width: u32,

    /// Downscale exported frames so their width does not exceed this value.
    #[arg(long, value_name = "PX", value_parser = clap::value_parser!(u32).range(16..))]
    pub max_width: Option<u32>,

    /// Weight of the color-histogram term in the hybrid score; the block-SAD term gets the rest.
    #[arg(long, value_name = "FLOAT", default_value_t = 0.5, value_parser = parse_unit)]
    pub hist_weight: f32,

    /// Number of scenes extracted and encoded concurrently [default: half the CPU cores].
    #[arg(short, long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=256))]
    pub jobs: Option<u32>,

    /// Path to the ffmpeg executable.
    #[arg(
        long,
        value_name = "PATH",
        env = "FRAMECUT_FFMPEG",
        default_value = "ffmpeg"
    )]
    pub ffmpeg: PathBuf,

    /// Path to the ffprobe executable.
    #[arg(
        long,
        value_name = "PATH",
        env = "FRAMECUT_FFPROBE",
        default_value = "ffprobe"
    )]
    pub ffprobe: PathBuf,

    /// Suppress progress bars and informational output.
    #[arg(long)]
    pub quiet: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    #[value(alias = "jpeg")]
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

impl From<OutputFormat> for framecut::exporter::OutputFormat {
    fn from(fmt: OutputFormat) -> Self {
        match fmt {
            OutputFormat::Jpg => Self::Jpg,
            OutputFormat::Png => Self::Png,
            OutputFormat::Webp => Self::Webp,
        }
    }
}

fn parse_unit(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|_| format!("`{s}` is not a number"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{v} is outside the range 0.0-1.0"))
    }
}

fn parse_non_negative(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("`{s}` is not a number"))?;
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(format!("{v} must be a non-negative number"))
    }
}

/// Parses a non-negative timestamp in seconds (`90`, `12.5`) or `[HH:]MM:SS[.mmm]`.
pub fn parse_timestamp(s: &str) -> Result<f64, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("timestamp cannot be empty".into());
    }
    if !trimmed.contains(':') {
        return parse_non_negative(trimmed);
    }

    let parts: Vec<&str> = trimmed.split(':').collect();
    let (hours, mins, secs) = match parts.as_slice() {
        [m, sec] => (0u64, m, sec),
        [h, m, sec] => {
            let h: u64 = h
                .parse()
                .map_err(|_| format!("invalid hours in timestamp `{s}`"))?;
            (h, m, sec)
        }
        _ => {
            return Err(format!(
                "invalid timestamp `{s}`: expected seconds or [HH:]MM:SS[.mmm]"
            ))
        }
    };

    let mins: u64 = mins
        .parse()
        .map_err(|_| format!("invalid minutes in timestamp `{s}`"))?;
    if parts.len() == 3 && mins >= 60 {
        return Err(format!("minutes in `{s}` must be less than 60"));
    }

    let secs: f64 = secs
        .parse()
        .map_err(|_| format!("invalid seconds in timestamp `{s}`"))?;
    if !secs.is_finite() || !(0.0..60.0).contains(&secs) {
        return Err(format!("seconds in `{s}` must be in 0..60"));
    }

    Ok(hours as f64 * 3600.0 + mins as f64 * 60.0 + secs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn defaults() {
        let cli = Cli::try_parse_from(["framecut", "-i", "in.mp4"]).unwrap();
        assert_eq!(cli.threshold, 0.32);
        assert_eq!(cli.transition_sensitivity, 0.5);
        assert_eq!(cli.min_scene_len, 0.5);
        assert_eq!(cli.format, OutputFormat::Jpg);
        assert_eq!(cli.quality, 90);
        assert_eq!(cli.sharpest_window, 3);
        assert_eq!(cli.keyframe_pos, 0.0);
        assert!(!cli.skip_blank);
        assert!(cli.start.is_none() && cli.end.is_none());
        assert!(!cli.contact_sheet && cli.contact_cols == 4 && !cli.html);
        assert!(!cli.csv && !cli.edl && !cli.split_video && !cli.split_copy);
        assert!(!cli.json && !cli.json_only && cli.json_out.is_none() && !cli.hwaccel);
    }

    #[test]
    fn start_and_end_timestamps_parse() {
        let cli = Cli::try_parse_from([
            "framecut",
            "-i",
            "in.mp4",
            "--start",
            "01:30.5",
            "--end",
            "01:02:03.25",
        ])
        .unwrap();
        assert_eq!(cli.start, Some(90.5));
        assert_eq!(cli.end, Some(3723.25));

        let secs =
            Cli::try_parse_from(["framecut", "-i", "in.mp4", "--start", "12.5", "--end", "45"])
                .unwrap();
        assert_eq!(secs.start, Some(12.5));
        assert_eq!(secs.end, Some(45.0));

        assert!(Cli::try_parse_from(["framecut", "-i", "a", "--start", "01:60"]).is_err());
        assert!(Cli::try_parse_from(["framecut", "-i", "a", "--end", "01:60:00"]).is_err());
        assert!(Cli::try_parse_from(["framecut", "-i", "a", "--start", "-5"]).is_err());
    }

    #[test]
    fn transition_sensitivity_flags_parse() {
        let short = Cli::try_parse_from(["framecut", "-i", "in.mp4", "-s", "0.8"]).unwrap();
        assert_eq!(short.transition_sensitivity, 0.8);

        let long = Cli::try_parse_from([
            "framecut",
            "-i",
            "in.mp4",
            "--transition-sensitivity",
            "0",
        ])
        .unwrap();
        assert_eq!(long.transition_sensitivity, 0.0);

        let alias =
            Cli::try_parse_from(["framecut", "-i", "in.mp4", "--sensitivity", "0.65"]).unwrap();
        assert_eq!(alias.transition_sensitivity, 0.65);
    }

    #[test]
    fn json_flags_parse() {
        let cli = Cli::try_parse_from(["framecut", "-i", "in.mp4", "--json-only", "--json-out", "-"]).unwrap();
        assert!(cli.json_only);
        assert_eq!(cli.json_out, Some(PathBuf::from("-")));
    }

    #[test]
    fn rejects_out_of_range_values() {
        assert!(Cli::try_parse_from(["framecut", "-i", "a", "-t", "1.5"]).is_err());
        assert!(Cli::try_parse_from(["framecut", "-i", "a", "-s", "1.2"]).is_err());
        assert!(Cli::try_parse_from(["framecut", "-i", "a", "-s", "-0.1"]).is_err());
        assert!(Cli::try_parse_from(["framecut", "-i", "a", "-q", "0"]).is_err());
        assert!(Cli::try_parse_from(["framecut", "-i", "a", "--sharpest-window", "0"]).is_err());
        assert!(Cli::try_parse_from(["framecut", "-i", "a", "--keyframe-pos", "1.2"]).is_err());
        assert!(Cli::try_parse_from(["framecut", "-i", "a", "--min-scene-len", "-1"]).is_err());
    }
}
