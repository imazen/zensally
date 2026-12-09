//! Shared error type for `zensally-micro` model loading and pulse-aware inference.

use core::fmt;
use how_far::StopReason;

/// Error returned when loading an embedded model or running a cancellable
/// `zensally-micro` inference pass.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MicroError {
    /// Failed to decompress an embedded gzip model payload.
    Decompress(&'static str),
    /// Failed to parse or validate an ONNX model or its fixed-graph plan.
    Model(&'static str),
    /// Inference was cancelled cooperatively via [`how_far::Pulse`].
    Cancelled(StopReason),
}

impl fmt::Display for MicroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decompress(msg) => write!(f, "model decompression failed: {msg}"),
            Self::Model(msg) => write!(f, "model load/validation failed: {msg}"),
            Self::Cancelled(reason) => write!(f, "inference cancelled: {reason}"),
        }
    }
}

impl core::error::Error for MicroError {}

impl From<StopReason> for MicroError {
    fn from(reason: StopReason) -> Self {
        Self::Cancelled(reason)
    }
}

impl how_far::AsStopReason for MicroError {
    fn as_stop_reason(&self) -> Option<StopReason> {
        match self {
            Self::Cancelled(reason) => Some(*reason),
            _ => None,
        }
    }
}
