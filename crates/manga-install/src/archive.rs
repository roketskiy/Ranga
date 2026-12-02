//! Streaming `.zip` payload inspection and extraction with byte-accurate progress reporting.

use std::fs::File;
use std::io::Cursor;
use std::io::Read;
use std::io::Seek;
use std::io::Write;
use std::path::Path;

use zip::ZipArchive;

use crate::error::InstallError;

/// Summary metadata of an embedded or staged zip payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchiveSummary {
    pub file_count: usize,
    pub total_uncompressed_bytes: u64,
}

/// Inspects an in-memory zip payload without writing to disk.
pub fn inspect_zip_bytes(bytes: &[u8]) -> Result<ArchiveSummary, InstallError> {
    inspect_archive(Cursor::new(bytes))
}

/// Extracts an in-memory zip archive into `dest_dir`, invoking `on_progress(done, total, entry_name)`.
pub fn extract_zip_bytes_with_progress(
    bytes: &[u8],
    dest_dir: &Path,
    on_progress: impl FnMut(u64, u64, &str),
) -> Result<(), InstallError> {
    extract_archive(Cursor::new(bytes), dest_dir, on_progress)
}

/// Extracts a zip archive file on disk into `dest_dir`, invoking `on_progress(done, total, entry_name)`.
pub fn extract_zip_file_with_progress(
    archive_path: &Path,
    dest_dir: &Path,
    on_progress: impl FnMut(u64, u64, &str),
) -> Result<(), InstallError> {
    let file = File::open(archive_path).map_err(|source| InstallError::Io {
        path: archive_path.to_path_buf(),
        source,
    })?;
    extract_archive(file, dest_dir, on_progress)
}

fn inspect_archive<R: Read + Seek>(reader: R) -> Result<ArchiveSummary, InstallError> {
    let mut archive = ZipArchive::new(reader).map_err(|e| InstallError::Archive(e.to_string()))?;
    let mut file_count = 0usize;
    let mut total_uncompressed_bytes = 0u64;
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| InstallError::Archive(e.to_string()))?;
        if !entry.is_dir() {
            file_count += 1;
            total_uncompressed_bytes = total_uncompressed_bytes.saturating_add(entry.size());
        }
    }
    Ok(ArchiveSummary {
        file_count,
        total_uncompressed_bytes,
    })
}

fn extract_archive<R: Read + Seek>(
    reader: R,
    dest_dir: &Path,
    mut on_progress: impl FnMut(u64, u64, &str),
) -> Result<(), InstallError> {
    std::fs::create_dir_all(dest_dir).map_err(|source| InstallError::Io {
        path: dest_dir.to_path_buf(),
        source,
    })?;
    let mut archive = ZipArchive::new(reader).map_err(|e| InstallError::Archive(e.to_string()))?;

    let mut total_bytes = 0u64;
    let mut non_empty_files = 0usize;
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| InstallError::Archive(e.to_string()))?;
        if !entry.is_dir() {
            non_empty_files += 1;
            total_bytes = total_bytes.saturating_add(entry.size());
        }
    }
    if non_empty_files == 0 {
        return Err(InstallError::EmptyPayload);
    }

    let mut done_bytes = 0u64;
    let mut buf = vec![0u8; 64 * 1024];

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| InstallError::Archive(e.to_string()))?;
        let Some(rel_path) = entry.enclosed_name() else {
            continue;
        };
        let target = dest_dir.join(&rel_path);
        let display_name = rel_path.to_string_lossy().into_owned();

        if entry.is_dir() {
            std::fs::create_dir_all(&target).map_err(|source| InstallError::Io {
                path: target,
                source,
            })?;
            continue;
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|source| InstallError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let mut out = File::create(&target).map_err(|source| InstallError::Io {
            path: target.clone(),
            source,
        })?;
        on_progress(done_bytes, total_bytes, &display_name);
        loop {
            let n = entry
                .read(&mut buf)
                .map_err(|e| InstallError::Archive(format!("读取 {display_name} 失败: {e}")))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])
                .map_err(|source| InstallError::Io {
                    path: target.clone(),
                    source,
                })?;
            done_bytes = done_bytes.saturating_add(n as u64);
            on_progress(done_bytes.min(total_bytes), total_bytes, &display_name);
        }
        out.flush().map_err(|source| InstallError::Io {
            path: target,
            source,
        })?;
    }

    on_progress(total_bytes, total_bytes, "");
    Ok(())
}
