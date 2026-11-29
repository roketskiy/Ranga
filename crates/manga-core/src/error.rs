//! Error types for `manga-core`.

use std::path::PathBuf;
use thiserror::Error;

/// Errors returned by domain persistence and archive operations.
#[derive(Debug, Error)]
#[must_use]
pub enum CoreError {
    /// Failed to read or write on the filesystem.
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// Failed to read or write a ZIP/CBZ archive.
    #[error("Archive error: {0}")]
    Zip(#[from] zip::result::ZipError),
    /// Failed to decode or inspect an image file.
    #[error("Image error at {path}: {source}")]
    Image {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },
    /// Failed to serialize or deserialize project JSON.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Input path contained no supported manga pages.
    #[error("No supported manga pages found in {0}")]
    EmptyInput(PathBuf),
    /// Unsupported input or output format.
    #[error("Unsupported format: {0}")]
    UnsupportedFormat(String),
}
