//! FFmpeg subprocess management: probing with ffprobe and streaming raw RGB24
//! frames from ffmpeg's stdout.

use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Number of stderr lines kept to explain an ffmpeg failure.
const STDERR_TAIL_LINES: usize = 25;

/// Maximum time to wait for the `showinfo` timestamp of a frame that has
/// already arrived on stdout. The line is written before the frame, so this
/// only triggers if the log format is not what we expect.
const PTS_WAIT: Duration = Duration::from_secs(3);

#[derive(Debug, Error)]
pub enum DecoderError {
    #[error(
        "`{program}` was not found. Install FFmpeg and make sure it is on your PATH, \
         or point to it with --{flag} <PATH> (env FRAMECUT_{env})"
    )]
    ToolNotFound {
        program: String,
        flag: &'static str,
        env: &'static str,
    },

    #[error("failed to run `{program}`: {source}")]
    Spawn {
        program: String,
        #[source]
        source: io::Error,
    },

    #[error("`{program}` failed ({status}):\n{stderr}")]
    ToolFailed {
        program: String,
        status: String,
        stderr: String,
    },

    #[error("could not interpret ffprobe output: {0}")]
    ProbeParse(String),

    #[error("no decodable video stream found in {0}")]
    NoVideoStream(String),

    #[error("I/O error while reading frames from ffmpeg: {0}")]
    Io(#[from] io::Error),
}

pub type Result<T> = std::result::Result<T, DecoderError>;

#[derive(Debug, Clone, Copy)]
enum Tool {
    Ffmpeg,
    Ffprobe,
}

impl Tool {
    fn flag(self) -> &'static str {
        match self {
            Tool::Ffmpeg => "ffmpeg",
            Tool::Ffprobe => "ffprobe",
        }
    }

    fn env(self) -> &'static str {
        match self {
            Tool::Ffmpeg => "FFMPEG",
            Tool::Ffprobe => "FFPROBE",
        }
    }
}

/// Locations of the FFmpeg binaries plus decoding options shared by every call.
#[derive(Debug, Clone)]
pub struct FfmpegTools {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    pub hwaccel: bool,
}

impl FfmpegTools {
    fn program(&self, tool: Tool) -> &Path {
        match tool {
            Tool::Ffmpeg => &self.ffmpeg,
            Tool::Ffprobe => &self.ffprobe,
        }
    }
}

/// Builds a command with no stdin and, on Windows, without a console window.
fn base_command(program: &Path) -> Command {
    let mut cmd = Command::new(program);
    cmd.stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

fn spawn_error(program: &Path, tool: Tool, err: io::Error) -> DecoderError {
    let program = program.display().to_string();
    if err.kind() == io::ErrorKind::NotFound {
        DecoderError::ToolNotFound {
            program,
            flag: tool.flag(),
            env: tool.env(),
        }
    } else {
        DecoderError::Spawn {
            program,
            source: err,
        }
    }
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------

/// Properties of the first video stream, as needed by the pipeline.
#[derive(Debug, Clone, Serialize)]
pub struct VideoInfo {
    /// Display width: after rotation metadata and non-square pixels are applied.
    pub width: u32,
    /// Display height.
    pub height: u32,
    pub coded_width: u32,
    pub coded_height: u32,
    pub fps: f64,
    pub duration: Option<f64>,
    pub frame_count: Option<u64>,
    pub codec: String,
    pub rotation: i32,
}

impl VideoInfo {
    /// Best estimate of the number of frames, used for the progress bar.
    pub fn estimated_frames(&self) -> Option<u64> {
        self.estimated_frames_in_range(None, None)
    }

    /// Best estimate of the number of frames inside `[start, end)`.
    pub fn estimated_frames_in_range(&self, start: Option<f64>, end: Option<f64>) -> Option<u64> {
        let s = start.unwrap_or(0.0).max(0.0);
        if s == 0.0 && end.is_none() {
            return self
                .frame_count
                .filter(|&n| n > 0)
                .or_else(|| self.duration.map(|d| (d * self.fps).round() as u64))
                .filter(|&n| n > 0);
        }

        let effective_end = match (end, self.duration) {
            (Some(e), Some(d)) => e.min(d),
            (Some(e), None) => e,
            (None, Some(d)) => d,
            (None, None) => return None,
        };
        let span = (effective_end - s).max(0.0);
        let frames = (span * self.fps).round() as u64;
        (frames > 0).then_some(frames)
    }

    /// Size of the low-resolution analysis stream for a requested width.
    pub fn analysis_size(&self, requested_width: u32) -> (u32, u32) {
        scaled_size(self.width, self.height, requested_width)
    }

    /// Whether decoded frames already have this size, so no resizing is needed.
    pub fn is_native_size(&self, width: u32, height: u32) -> bool {
        let native = if self.rotation == 90 || self.rotation == 270 {
            (self.coded_height, self.coded_width)
        } else {
            (self.coded_width, self.coded_height)
        };
        (width, height) == native
    }

    /// Size of exported frames, optionally capped to `max_width`.
    pub fn export_size(&self, max_width: Option<u32>) -> (u32, u32) {
        match max_width {
            Some(max) if max < self.width => scaled_size(self.width, self.height, max),
            _ => (self.width, self.height),
        }
    }
}

/// Scales `(w, h)` down to `target_w`, keeping the aspect ratio. Never upscales.
fn scaled_size(w: u32, h: u32, target_w: u32) -> (u32, u32) {
    let tw = target_w.min(w).max(1);
    let th = ((h as f64) * (tw as f64) / (w as f64)).round().max(1.0) as u32;
    (tw, th)
}

#[derive(Debug, Deserialize)]
struct ProbeOutput {
    #[serde(default)]
    streams: Vec<ProbeStream>,
    format: Option<ProbeFormat>,
}

#[derive(Debug, Deserialize)]
struct ProbeStream {
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    nb_frames: Option<String>,
    duration: Option<String>,
    sample_aspect_ratio: Option<String>,
    #[serde(default)]
    tags: HashMap<String, serde_json::Value>,
    #[serde(default)]
    side_data_list: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct ProbeFormat {
    duration: Option<String>,
}

/// Runs a one-shot `ffmpeg` command to completion, returning a [`DecoderError::ToolFailed`]
/// with its stderr output if it exits with a non-zero status.
pub fn run_ffmpeg(tools: &FfmpegTools, args: &[OsString]) -> Result<()> {
    let program = tools.program(Tool::Ffmpeg);
    let out = base_command(program)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| spawn_error(program, Tool::Ffmpeg, e))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(DecoderError::ToolFailed {
            program: program.display().to_string(),
            status: out.status.to_string(),
            stderr: if stderr.is_empty() {
                "(no output)".into()
            } else {
                stderr
            },
        });
    }
    Ok(())
}

/// Runs ffprobe on the first video stream of `input`.
pub fn probe(tools: &FfmpegTools, input: &Path) -> Result<VideoInfo> {
    let program = tools.program(Tool::Ffprobe);
    let out = base_command(program)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
        ])
        .arg(input)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| spawn_error(program, Tool::Ffprobe, e))?;

    if !out.status.success() {
        return Err(DecoderError::ToolFailed {
            program: program.display().to_string(),
            status: out.status.to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }

    let parsed: ProbeOutput =
        serde_json::from_slice(&out.stdout).map_err(|e| DecoderError::ProbeParse(e.to_string()))?;
    video_info_from_probe(parsed, input)
}

fn video_info_from_probe(parsed: ProbeOutput, input: &Path) -> Result<VideoInfo> {
    let stream = parsed
        .streams
        .into_iter()
        .next()
        .ok_or_else(|| DecoderError::NoVideoStream(input.display().to_string()))?;

    let (coded_width, coded_height) = match (stream.width, stream.height) {
        (Some(w), Some(h)) if w > 0 && h > 0 => (w, h),
        _ => {
            return Err(DecoderError::ProbeParse(
                "video stream has no valid dimensions".into(),
            ))
        }
    };

    let fps = stream
        .avg_frame_rate
        .as_deref()
        .and_then(parse_ratio)
        .or_else(|| stream.r_frame_rate.as_deref().and_then(parse_ratio))
        .filter(|f| f.is_finite() && *f > 0.0 && *f < 1000.0)
        .ok_or_else(|| DecoderError::ProbeParse("could not determine the frame rate".into()))?;

    let duration = stream
        .duration
        .as_deref()
        .and_then(|d| d.parse::<f64>().ok())
        .or_else(|| {
            parsed
                .format
                .as_ref()
                .and_then(|f| f.duration.as_deref())
                .and_then(|d| d.parse::<f64>().ok())
        })
        .filter(|d| d.is_finite() && *d > 0.0);

    let frame_count = stream
        .nb_frames
        .as_deref()
        .and_then(|n| n.parse::<u64>().ok());
    let rotation = stream_rotation(&stream);

    // Apply non-square pixels first, then rotation (ffmpeg auto-rotates on decode).
    let mut width = coded_width;
    let height = coded_height;
    if let Some(sar) = stream.sample_aspect_ratio.as_deref().and_then(parse_ratio) {
        if sar.is_finite() && sar > 0.0 && (sar - 1.0).abs() > 1e-3 {
            width = ((coded_width as f64) * sar).round().max(1.0) as u32;
        }
    }
    let (width, height) = if rotation == 90 || rotation == 270 {
        (height, width)
    } else {
        (width, height)
    };

    Ok(VideoInfo {
        width,
        height,
        coded_width,
        coded_height,
        fps,
        duration,
        frame_count,
        codec: stream.codec_name.unwrap_or_else(|| "unknown".into()),
        rotation,
    })
}

/// Parses `num/den` or `num:den` ratios. Returns `None` for zero numerators or denominators.
fn parse_ratio(s: &str) -> Option<f64> {
    let (num, den) = s.split_once(['/', ':'])?;
    let num: f64 = num.trim().parse().ok()?;
    let den: f64 = den.trim().parse().ok()?;
    if num == 0.0 || den == 0.0 {
        None
    } else {
        Some(num / den)
    }
}

/// Rotation in degrees (0, 90, 180, 270) from the display matrix or the legacy `rotate` tag.
fn stream_rotation(stream: &ProbeStream) -> i32 {
    let from_side_data = stream
        .side_data_list
        .iter()
        .find_map(|sd| sd.get("rotation").and_then(json_number));
    let from_tag = || stream.tags.get("rotate").and_then(json_number);
    let degrees = from_side_data.or_else(from_tag).unwrap_or(0.0);
    let quarter = (degrees / 90.0).round() as i64;
    (quarter.rem_euclid(4) * 90) as i32
}

fn json_number(v: &serde_json::Value) -> Option<f64> {
    match v {
        serde_json::Value::Number(n) => n.as_f64(),
        serde_json::Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Frame streaming
// ---------------------------------------------------------------------------

/// A decoded RGB24 frame.
#[derive(Debug)]
pub struct DecodedFrame {
    /// Zero-based index in decode order.
    pub index: u64,
    /// Presentation time in seconds, when ffmpeg reported it.
    pub pts: Option<f64>,
    /// Whether the frame is a keyframe in the source, when ffmpeg reported it.
    pub keyframe: bool,
    /// Packed RGB24 pixels, `width * height * 3` bytes.
    pub data: Vec<u8>,
}

/// A running ffmpeg process that writes raw RGB24 frames to its stdout.
///
/// Dropping the stream before the end kills the process.
pub struct FrameStream {
    child: Child,
    stdout: BufReader<ChildStdout>,
    frame_size: usize,
    width: u32,
    height: u32,
    pts_offset: f64,
    info_rx: Option<Receiver<FrameInfo>>,
    stderr_thread: Option<JoinHandle<()>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    program: String,
    frames_read: u64,
    finished: bool,
}

impl FrameStream {
    /// Opens the low-resolution stream used for detection. Every frame carries its
    /// real presentation time, taken from ffmpeg's `showinfo` filter, so variable
    /// frame-rate inputs are timed correctly.
    pub fn analysis(tools: &FfmpegTools, input: &Path, width: u32, height: u32) -> Result<Self> {
        Self::analysis_range(tools, input, width, height, None, None)
    }

    /// Like [`FrameStream::analysis`], restricted to `[start, end)` seconds.
    pub fn analysis_range(
        tools: &FfmpegTools,
        input: &Path,
        width: u32,
        height: u32,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<Self> {
        let mut args = common_input_args("info");
        if tools.hwaccel {
            args.push("-hwaccel".into());
            args.push("auto".into());
        }
        let start_sec = start.unwrap_or(0.0).max(0.0);
        if start_sec > 0.0 {
            args.push("-ss".into());
            args.push(format!("{start_sec:.6}").into());
        }
        if let Some(end_sec) = end {
            let duration = (end_sec - start_sec).max(0.0);
            args.push("-t".into());
            args.push(format!("{duration:.6}").into());
        }
        args.push("-i".into());
        args.push(input.as_os_str().to_owned());
        args.extend(output_args(&format!(
            "scale={width}:{height}:flags=area,format=rgb24,showinfo"
        )));
        let mut stream = Self::spawn(tools, args, width, height, true)?;
        stream.pts_offset = start_sec;
        Ok(stream)
    }

    /// Opens a full-quality stream that seeks to `seek` seconds and outputs only
    /// the frames at the given `offsets`, counted from the first frame at or
    /// after that position. `offsets` must be strictly increasing. `resize`
    /// tells whether `width`x`height` differs from the decoded frame size.
    ///
    /// Decoding always runs on the CPU: these are short bursts, where opening a
    /// hardware context costs more than it saves and concurrent sessions may
    /// exceed the driver limit.
    pub fn extraction(
        tools: &FfmpegTools,
        input: &Path,
        seek: f64,
        offsets: &[u64],
        width: u32,
        height: u32,
        resize: bool,
    ) -> Result<Self> {
        let mut args = common_input_args("error");
        if seek > 0.0 {
            args.push("-ss".into());
            args.push(format!("{seek:.6}").into());
        }
        args.push("-i".into());
        args.push(input.as_os_str().to_owned());
        args.push("-frames:v".into());
        args.push(offsets.len().to_string().into());
        // Without resizing, `scale` only converts the pixel format, so the costlier
        // Lanczos kernel is pointless.
        let kernel = if resize { "lanczos" } else { "bicubic" };
        args.extend(output_args(&format!(
            "{},scale={width}:{height}:flags={kernel}+accurate_rnd+full_chroma_int,format=rgb24",
            select_filter(offsets)
        )));
        Self::spawn(tools, args, width, height, false)
    }

    fn spawn(
        tools: &FfmpegTools,
        args: Vec<OsString>,
        width: u32,
        height: u32,
        parse_info: bool,
    ) -> Result<Self> {
        let program = tools.program(Tool::Ffmpeg);
        let mut child = base_command(program)
            .args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| spawn_error(program, Tool::Ffmpeg, e))?;

        let frame_size = width as usize * height as usize * 3;
        let stdout = child.stdout.take().expect("stdout is piped");
        let stderr = child.stderr.take().expect("stderr is piped");

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LINES)));
        let (info_tx, info_rx) = mpsc::channel();
        let tail = Arc::clone(&stderr_tail);
        let stderr_thread = thread::Builder::new()
            .name("ffmpeg-stderr".into())
            .spawn(move || {
                let mut reader = BufReader::new(stderr);
                let mut line = Vec::with_capacity(256);
                loop {
                    line.clear();
                    match reader.read_until(b'\n', &mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                    let text = line.trim_ascii_end();
                    if parse_info {
                        if let Some(info) = parse_showinfo(text) {
                            // The receiver may be gone if the consumer stopped early.
                            let _ = info_tx.send(info);
                            continue;
                        }
                        if text.starts_with(SHOWINFO_PREFIX) {
                            continue;
                        }
                    }
                    if !text.is_empty() {
                        let mut tail = tail.lock().unwrap_or_else(|p| p.into_inner());
                        if tail.len() == STDERR_TAIL_LINES {
                            tail.pop_front();
                        }
                        tail.push_back(String::from_utf8_lossy(text).into_owned());
                    }
                }
            })
            .map_err(|e| DecoderError::Spawn {
                program: "stderr reader thread".into(),
                source: e,
            })?;

        Ok(Self {
            child,
            stdout: BufReader::with_capacity(frame_size.clamp(64 * 1024, 8 * 1024 * 1024), stdout),
            frame_size,
            width,
            height,
            pts_offset: 0.0,
            info_rx: parse_info.then_some(info_rx),
            stderr_thread: Some(stderr_thread),
            stderr_tail,
            program: program.display().to_string(),
            frames_read: 0,
            finished: false,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn frames_read(&self) -> u64 {
        self.frames_read
    }

    /// Reads the next frame into `data`, which becomes the pixel buffer of the
    /// returned frame. Passing the buffer of a frame that is no longer needed
    /// avoids an allocation. Returns `Ok(None)` at the end of the stream.
    pub fn next_frame(&mut self, mut data: Vec<u8>) -> Result<Option<DecodedFrame>> {
        data.resize(self.frame_size, 0);
        let filled = read_full(&mut self.stdout, &mut data)?;
        if filled < self.frame_size {
            // Clean EOF, or a truncated trailing frame which is discarded.
            return Ok(None);
        }

        let info = match &self.info_rx {
            // The line is normally here already; only wait, with a deadline, if not.
            Some(rx) => match rx.try_recv().or_else(|_| rx.recv_timeout(PTS_WAIT)) {
                Ok(info) => Some(info),
                Err(_) => {
                    // Timestamps are no longer in sync with frames; stop using them.
                    self.info_rx = None;
                    None
                }
            },
            None => None,
        };

        let index = self.frames_read;
        self.frames_read += 1;
        let pts_offset = self.pts_offset;
        Ok(Some(DecodedFrame {
            index,
            pts: info.map(|i| i.pts + pts_offset),
            keyframe: info.is_some_and(|i| i.keyframe),
            data,
        }))
    }

    /// Waits for ffmpeg to exit and reports a failure with its last stderr lines.
    /// Returns the number of frames read.
    pub fn finish(mut self) -> Result<u64> {
        self.finished = true;
        // Drain anything left so ffmpeg is not blocked writing to a full pipe.
        io::copy(&mut self.stdout, &mut io::sink())?;
        let status = self.child.wait()?;
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
        if !status.success() {
            let tail = self.stderr_tail.lock().unwrap_or_else(|p| p.into_inner());
            let stderr = tail.iter().cloned().collect::<Vec<_>>().join("\n");
            return Err(DecoderError::ToolFailed {
                program: self.program.clone(),
                status: status.to_string(),
                stderr: if stderr.is_empty() {
                    "(no output)".into()
                } else {
                    stderr
                },
            });
        }
        Ok(self.frames_read)
    }
}

impl Drop for FrameStream {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

fn common_input_args(loglevel: &str) -> Vec<OsString> {
    [
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-loglevel",
        loglevel,
    ]
    .iter()
    .map(OsString::from)
    .collect()
}

/// `select` filter that keeps only the frames at the given offsets.
fn select_filter(offsets: &[u64]) -> String {
    let terms: Vec<String> = offsets.iter().map(|n| format!("eq(n,{n})")).collect();
    format!("select='{}'", terms.join("+"))
}

fn output_args(filter: &str) -> Vec<OsString> {
    [
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        filter,
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    .iter()
    .map(OsString::from)
    .collect()
}

/// Fills `buf` as far as possible; returns the number of bytes read (less than
/// `buf.len()` only at EOF).
fn read_full<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// Start of every line logged by the `showinfo` filter.
const SHOWINFO_PREFIX: &[u8] = b"[Parsed_showinfo";

/// Per-frame metadata reported by `showinfo`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FrameInfo {
    pts: f64,
    keyframe: bool,
}

/// Extracts `pts_time` and `iskey` from a `showinfo` frame line such as
/// `[Parsed_showinfo_2 @ 0x..] n:  12 pts:  12 pts_time:0.48 duration: ...`.
fn parse_showinfo(line: &[u8]) -> Option<FrameInfo> {
    let line = line.strip_prefix(SHOWINFO_PREFIX)?;
    let line = after(line, b" n:")?;
    let rest = after(line, b"pts_time:")?;
    let token = rest.split(|b| b.is_ascii_whitespace()).next()?;
    let pts = std::str::from_utf8(token).ok()?.parse::<f64>().ok()?;
    pts.is_finite().then(|| FrameInfo {
        pts,
        keyframe: after(rest, b" iskey:").is_some_and(|v| v.starts_with(b"1")),
    })
}

/// Part of `text` that follows the first occurrence of `pattern`.
fn after<'a>(text: &'a [u8], pattern: &[u8]) -> Option<&'a [u8]> {
    let at = text.windows(pattern.len()).position(|w| w == pattern)?;
    Some(&text[at + pattern.len()..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ratios() {
        assert_eq!(parse_ratio("25/1"), Some(25.0));
        assert!((parse_ratio("30000/1001").unwrap() - 29.97).abs() < 0.01);
        assert_eq!(parse_ratio("0/0"), None);
        assert_eq!(parse_ratio("4:3"), Some(4.0 / 3.0));
        assert_eq!(parse_ratio("garbage"), None);
    }

    #[test]
    fn parses_showinfo_lines() {
        let line = "[Parsed_showinfo_2 @ 0x7fc5b8010a40] n:   2 pts:      2 pts_time:0.08    duration:      1 i:P iskey:1 type:I";
        assert_eq!(
            parse_showinfo(line.as_bytes()),
            Some(FrameInfo {
                pts: 0.08,
                keyframe: true
            })
        );
        let line = line.replace("iskey:1 type:I", "iskey:0 type:P");
        assert!(!parse_showinfo(line.as_bytes()).unwrap().keyframe);
        assert_eq!(
            parse_showinfo(b"[Parsed_showinfo_2 @ 0x1] color_range:tv"),
            None
        );
        assert_eq!(parse_showinfo(b"frame=  10 fps=0.0"), None);
    }

    #[test]
    fn builds_select_filter() {
        assert_eq!(select_filter(&[0]), "select='eq(n,0)'");
        assert_eq!(select_filter(&[0, 37]), "select='eq(n,0)+eq(n,37)'");
    }

    #[test]
    fn probe_rotation_and_sar() {
        let json = r#"{
            "streams": [{
                "codec_name": "h264", "width": 1920, "height": 1080,
                "avg_frame_rate": "30/1", "r_frame_rate": "30/1", "nb_frames": "300",
                "sample_aspect_ratio": "1:1",
                "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}]
            }],
            "format": {"duration": "10.0"}
        }"#;
        let info =
            video_info_from_probe(serde_json::from_str(json).unwrap(), Path::new("x")).unwrap();
        assert_eq!(info.rotation, 270);
        assert_eq!((info.width, info.height), (1080, 1920));
        assert!(info.is_native_size(1080, 1920));
        assert!(!info.is_native_size(540, 960));
        assert_eq!(info.estimated_frames(), Some(300));
        assert_eq!(info.estimated_frames_in_range(Some(2.0), Some(5.0)), Some(90));
        assert_eq!(info.estimated_frames_in_range(Some(8.0), Some(20.0)), Some(60));
        assert_eq!(info.duration, Some(10.0));

        let json = r#"{"streams": [{"width": 720, "height": 576, "avg_frame_rate": "25/1",
                        "sample_aspect_ratio": "16:15", "tags": {"rotate": "180"}}]}"#;
        let info =
            video_info_from_probe(serde_json::from_str(json).unwrap(), Path::new("x")).unwrap();
        assert_eq!(info.rotation, 180);
        assert_eq!((info.width, info.height), (768, 576));
        assert!(!info.is_native_size(768, 576));
        assert_eq!(info.estimated_frames(), None);
    }

    #[test]
    fn missing_stream_is_an_error() {
        let parsed: ProbeOutput = serde_json::from_str(r#"{"streams": []}"#).unwrap();
        assert!(matches!(
            video_info_from_probe(parsed, Path::new("x")),
            Err(DecoderError::NoVideoStream(_))
        ));
    }

    #[test]
    fn scaling_keeps_aspect_and_never_upscales() {
        assert_eq!(scaled_size(1920, 1080, 320), (320, 180));
        assert_eq!(scaled_size(640, 360, 1280), (640, 360));
        assert_eq!(scaled_size(1080, 1920, 320), (320, 569));
    }
}
