//! Error type returned by the public API.

use std::io;
use std::path::PathBuf;

use thiserror::Error;

use crate::decoder::DecoderError;

/// Anything that can go wrong while detecting or exporting scenes.
///
/// The cause, when there is one, is available through
/// [`source`](std::error::Error::source) and is not repeated in the message.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FramecutError {
    #[error("input file not found: {}", .0.display())]
    InputNotFound(PathBuf),

    #[error("invalid time range: --end ({end:.3}s) must be greater than --start ({start:.3}s)")]
    InvalidTimeRange { start: f64, end: f64 },

    #[error("could not probe {}", path.display())]
    Probe {
        path: PathBuf,
        #[source]
        source: DecoderError,
    },

    /// ffmpeg could not be started, or it failed while extracting frames.
    #[error(transparent)]
    Decoder(#[from] DecoderError),

    /// ffmpeg failed during the detection pass.
    #[error("decoding failed")]
    Decoding(#[source] DecoderError),

    #[error("ffmpeg decoded no frames from {}", .0.display())]
    NoFrames(PathBuf),

    #[error("could not start the decoder thread")]
    DecoderThread(#[source] io::Error),

    #[error("decoder thread panicked")]
    DecoderPanicked,

    #[error("failed to export scene {index}")]
    ExportScene {
        /// 1-based scene number.
        index: usize,
        #[source]
        source: Box<FramecutError>,
    },

    #[error("ffmpeg returned no frame at {timestamp} (frame {frame})")]
    MissingFrame { timestamp: String, frame: u64 },

    #[error("could not create directory {}", path.display())]
    CreateDir {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("could not write {}", path.display())]
    WriteFile {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("could not write the JSON report")]
    WriteReport(#[source] io::Error),
}

impl FramecutError {
    pub(crate) fn in_scene(self, index: usize) -> Self {
        Self::ExportScene {
            index,
            source: Box::new(self),
        }
    }
}

pub type Result<T> = std::result::Result<T, FramecutError>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn is_usable_across_threads() {
        fn check<T: Error + Send + Sync + 'static>() {}
        check::<FramecutError>();
    }

    #[test]
    fn scene_errors_keep_their_cause() {
        let err = FramecutError::MissingFrame {
            timestamp: "00:00:01.000".into(),
            frame: 25,
        }
        .in_scene(3);
        assert_eq!(err.to_string(), "failed to export scene 3");
        assert_eq!(
            err.source().unwrap().to_string(),
            "ffmpeg returned no frame at 00:00:01.000 (frame 25)"
        );
    }
}
