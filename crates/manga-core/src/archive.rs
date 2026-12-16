//! Import and export helpers for directories, single images, `.zip`, and `.cbz` archives.

use std::cmp::Ordering;
use std::fs::File;
use std::io::BufReader;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use zip::CompressionMethod;
use zip::ZipArchive;
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

use crate::CoreError;
use crate::ExportQuality;
use crate::PageDocument;
use crate::PageStage;

/// Supported input and output container formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveFormat {
    Folder,
    Zip,
    Cbz,
}

impl ArchiveFormat {
    /// Infers export format from a destination path extension.
    #[must_use]
    pub fn from_output_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("cbz") => Self::Cbz,
            Some("zip") => Self::Zip,
            _ => Self::Folder,
        }
    }
}

/// Checks whether a filename extension corresponds to a supported raster image.
#[must_use]
pub fn is_supported_image(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif")
    )
}

/// Compares strings using natural numeric order so `page2.png` precedes `page10.png`.
#[must_use]
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let bytes_a = a.as_bytes();
    let bytes_b = b.as_bytes();
    let mut ia = 0;
    let mut ib = 0;

    while ia < bytes_a.len() && ib < bytes_b.len() {
        let ca = bytes_a[ia];
        let cb = bytes_b[ib];
        if ca.is_ascii_digit() && cb.is_ascii_digit() {
            let start_a = ia;
            let start_b = ib;
            while ia < bytes_a.len() && bytes_a[ia].is_ascii_digit() {
                ia += 1;
            }
            while ib < bytes_b.len() && bytes_b[ib].is_ascii_digit() {
                ib += 1;
            }
            let num_a = &bytes_a[start_a..ia];
            let num_b = &bytes_b[start_b..ib];
            let trimmed_a = trim_leading_zeros(num_a);
            let trimmed_b = trim_leading_zeros(num_b);
            let ord = trimmed_a
                .len()
                .cmp(&trimmed_b.len())
                .then_with(|| trimmed_a.cmp(trimmed_b));
            if ord != Ordering::Equal {
                return ord;
            }
            let len_ord = num_a.len().cmp(&num_b.len());
            if len_ord != Ordering::Equal {
                return len_ord;
            }
            continue;
        }
        let ord = ca.to_ascii_lowercase().cmp(&cb.to_ascii_lowercase());
        if ord != Ordering::Equal {
            return ord;
        }
        ia += 1;
        ib += 1;
    }

    bytes_a.len().cmp(&bytes_b.len())
}

fn trim_leading_zeros(digits: &[u8]) -> &[u8] {
    let mut i = 0;
    while i < digits.len() && digits[i] == b'0' {
        i += 1;
    }
    &digits[i..]
}

/// Progress update emitted while importing or exporting manga pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportProgress {
    pub completed: usize,
    pub total: usize,
    pub current_item: String,
}

/// Sanitizes a filename or stem so it is safe on Windows and POSIX filesystems.
#[must_use]
pub fn sanitize_filename_component(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            c if c.is_control() => '_',
            other => other,
        })
        .collect();
    let trimmed = cleaned.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if trimmed.is_empty() {
        "manga".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Imports manga pages from a single image, folder, `.zip`, or `.cbz` into `work_source_dir`.
pub fn import_source(input: &Path, work_source_dir: &Path) -> Result<Vec<PageDocument>, CoreError> {
    import_source_with_progress(input, work_source_dir, |_| {})
}

/// Imports manga pages into `work_source_dir` while reporting per-page progress.
pub fn import_source_with_progress<F>(
    input: &Path,
    work_source_dir: &Path,
    mut on_progress: F,
) -> Result<Vec<PageDocument>, CoreError>
where
    F: FnMut(ImportProgress),
{
    if !input.exists() {
        return Err(CoreError::EmptyInput(input.to_path_buf()));
    }
    if input.is_file() {
        let ext = input
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("zip" | "cbz") => {}
            _ if is_supported_image(input) => {}
            other => {
                return Err(CoreError::UnsupportedFormat(
                    other.unwrap_or("unknown").to_string(),
                ));
            }
        }
    }

    if work_source_dir.exists() {
        std::fs::remove_dir_all(work_source_dir).map_err(|source| CoreError::Io {
            path: work_source_dir.to_path_buf(),
            source,
        })?;
    }
    std::fs::create_dir_all(work_source_dir).map_err(|source| CoreError::Io {
        path: work_source_dir.to_path_buf(),
        source,
    })?;

    let mut pages = if input.is_dir() {
        import_directory(input, work_source_dir, &mut on_progress)?
    } else {
        let ext = input
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("zip" | "cbz") => import_zip(input, work_source_dir, &mut on_progress)?,
            _ => import_single_image(input, work_source_dir, &mut on_progress)?,
        }
    };

    if pages.is_empty() {
        return Err(CoreError::EmptyInput(input.to_path_buf()));
    }

    pages.sort_by(|a, b| natural_cmp(&a.name, &b.name));
    for (idx, page) in pages.iter_mut().enumerate() {
        page.index = idx;
    }
    Ok(pages)
}

fn import_single_image<F>(
    input: &Path,
    work_source_dir: &Path,
    on_progress: &mut F,
) -> Result<Vec<PageDocument>, CoreError>
where
    F: FnMut(ImportProgress),
{
    let name = input.file_name().map_or_else(
        || "page_0001.png".to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let dest = work_source_dir.join(&name);
    std::fs::copy(input, &dest).map_err(|source| CoreError::Io {
        path: dest.clone(),
        source,
    })?;
    let (width, height) = image::image_dimensions(&dest).map_err(|source| CoreError::Image {
        path: dest.clone(),
        source,
    })?;
    on_progress(ImportProgress {
        completed: 1,
        total: 1,
        current_item: name.clone(),
    });
    Ok(vec![PageDocument {
        index: 0,
        name,
        width,
        height,
        stage: PageStage::Pending,
        source_image_path: dest,
        ..PageDocument::default()
    }])
}

fn import_directory<F>(
    root: &Path,
    work_source_dir: &Path,
    on_progress: &mut F,
) -> Result<Vec<PageDocument>, CoreError>
where
    F: FnMut(ImportProgress),
{
    let mut files = Vec::new();
    collect_images_recursive(root, root, &mut files)?;
    let total = files.len();
    let mut pages = Vec::with_capacity(total);
    for (idx, (rel_name, full_path)) in files.into_iter().enumerate() {
        let dest = work_source_dir.join(format!("{idx:04}_{}", sanitize_flat_name(&rel_name)));
        std::fs::copy(&full_path, &dest).map_err(|source| CoreError::Io {
            path: dest.clone(),
            source,
        })?;
        let (width, height) =
            image::image_dimensions(&dest).map_err(|source| CoreError::Image {
                path: dest.clone(),
                source,
            })?;
        pages.push(PageDocument {
            index: idx,
            name: rel_name.clone(),
            width,
            height,
            stage: PageStage::Pending,
            source_image_path: dest,
            ..PageDocument::default()
        });
        on_progress(ImportProgress {
            completed: idx + 1,
            total,
            current_item: rel_name,
        });
    }
    Ok(pages)
}

fn collect_images_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), CoreError> {
    let entries = std::fs::read_dir(dir).map_err(|source| CoreError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| CoreError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if path.is_dir() {
            collect_images_recursive(root, &path, out)?;
        } else if path.is_file() && is_supported_image(&path) {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
    Ok(())
}

fn is_archive_image_entry(raw_name: &str) -> bool {
    let normalized = raw_name.replace('\\', "/");
    !normalized.ends_with('/')
        && !normalized.starts_with("__MACOSX/")
        && is_supported_image(Path::new(&normalized))
}

fn import_zip<F>(
    archive_path: &Path,
    work_source_dir: &Path,
    on_progress: &mut F,
) -> Result<Vec<PageDocument>, CoreError>
where
    F: FnMut(ImportProgress),
{
    let file = File::open(archive_path).map_err(|source| CoreError::Io {
        path: archive_path.to_path_buf(),
        source,
    })?;
    let mut archive = ZipArchive::new(BufReader::new(file))?;
    let total_images = (0..archive.len())
        .filter_map(|idx| archive.name_for_index(idx).and_then(Result::ok))
        .filter(|name| is_archive_image_entry(name))
        .count();
    let mut pages = Vec::with_capacity(total_images);
    let mut buffer = Vec::new();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let raw_name = entry.name()?.replace('\\', "/");
        if raw_name.starts_with("__MACOSX/") {
            continue;
        }
        let entry_path = Path::new(&raw_name);
        if !is_supported_image(entry_path) {
            continue;
        }
        buffer.clear();
        entry
            .read_to_end(&mut buffer)
            .map_err(|source| CoreError::Io {
                path: archive_path.to_path_buf(),
                source,
            })?;
        let dest = work_source_dir.join(format!("{i:04}_{}", sanitize_flat_name(&raw_name)));
        std::fs::write(&dest, &buffer).map_err(|source| CoreError::Io {
            path: dest.clone(),
            source,
        })?;
        let (width, height) =
            image::image_dimensions(&dest).map_err(|source| CoreError::Image {
                path: dest.clone(),
                source,
            })?;
        pages.push(PageDocument {
            index: pages.len(),
            name: raw_name.clone(),
            width,
            height,
            stage: PageStage::Pending,
            source_image_path: dest,
            ..PageDocument::default()
        });
        on_progress(ImportProgress {
            completed: pages.len(),
            total: total_images,
            current_item: raw_name,
        });
    }
    Ok(pages)
}

fn sanitize_flat_name(rel_name: &str) -> String {
    rel_name
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            other => other,
        })
        .collect()
}

/// Exports translated (or best-available) pages to a folder, `.zip`, or `.cbz`.
pub fn export_pages(
    pages: &[PageDocument],
    output_path: &Path,
    format: ArchiveFormat,
) -> Result<usize, CoreError> {
    export_pages_with_progress(pages, output_path, format, |_| {})
}

/// Exports translated (or best-available) pages while reporting per-page progress.
pub fn export_pages_with_progress<F>(
    pages: &[PageDocument],
    output_path: &Path,
    format: ArchiveFormat,
    on_progress: F,
) -> Result<usize, CoreError>
where
    F: FnMut(ImportProgress),
{
    export_pages_with_quality(
        pages,
        output_path,
        format,
        ExportQuality::default(),
        on_progress,
    )
}

/// Exports one encoded page at a time, reporting its actual file name after writing.
pub fn export_pages_with_quality<F>(
    pages: &[PageDocument],
    output_path: &Path,
    format: ArchiveFormat,
    quality: ExportQuality,
    mut on_progress: F,
) -> Result<usize, CoreError>
where
    F: FnMut(ImportProgress),
{
    if pages.is_empty() {
        return Err(CoreError::EmptyInput(output_path.to_path_buf()));
    }
    match format {
        ArchiveFormat::Folder => export_folder(pages, output_path, quality, &mut on_progress),
        ArchiveFormat::Zip | ArchiveFormat::Cbz => {
            export_zip(pages, output_path, quality, &mut on_progress)
        }
    }
}

fn export_entry_name(index: usize, page: &PageDocument, ext: &str) -> String {
    let stem = Path::new(&page.name)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("page");
    format!("{:04}_{}.{}", index + 1, sanitize_flat_name(stem), ext)
}

fn export_folder<F>(
    pages: &[PageDocument],
    output_dir: &Path,
    quality: ExportQuality,
    on_progress: &mut F,
) -> Result<usize, CoreError>
where
    F: FnMut(ImportProgress),
{
    std::fs::create_dir_all(output_dir).map_err(|source| CoreError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;
    let total = pages.len();
    let mut count = 0;
    for (idx, page) in pages.iter().enumerate() {
        let image = crate::export_image::prepare(page, quality)?;
        let entry_name = export_entry_name(idx, page, &image.extension);
        let dest = output_dir.join(&entry_name);
        std::fs::write(&dest, &image.bytes)
            .map_err(|source| CoreError::Io { path: dest, source })?;
        count += 1;
        on_progress(ImportProgress {
            completed: count,
            total,
            current_item: entry_name,
        });
    }
    Ok(count)
}

fn export_zip<F>(
    pages: &[PageDocument],
    output_file: &Path,
    quality: ExportQuality,
    on_progress: &mut F,
) -> Result<usize, CoreError>
where
    F: FnMut(ImportProgress),
{
    if let Some(parent) = output_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| CoreError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let tmp_name = format!(
        ".{}.tmp",
        output_file
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("export.cbz")
    );
    let tmp_file = match output_file.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };

    let write_res = (|| -> Result<usize, CoreError> {
        let file = File::create(&tmp_file).map_err(|source| CoreError::Io {
            path: tmp_file.clone(),
            source,
        })?;
        let mut writer = ZipWriter::new(BufWriter::new(file));
        let total = pages.len();
        let mut count = 0;
        for (idx, page) in pages.iter().enumerate() {
            let image = crate::export_image::prepare(page, quality)?;
            let entry_name = export_entry_name(idx, page, &image.extension);
            let method = if image.extension.eq_ignore_ascii_case("jpg")
                || image.extension.eq_ignore_ascii_case("jpeg")
            {
                CompressionMethod::Stored
            } else {
                CompressionMethod::Deflated
            };
            writer.start_file(
                &entry_name,
                SimpleFileOptions::default().compression_method(method),
            )?;
            writer
                .write_all(&image.bytes)
                .map_err(|source| CoreError::Io {
                    path: tmp_file.clone(),
                    source,
                })?;
            count += 1;
            on_progress(ImportProgress {
                completed: count,
                total,
                current_item: entry_name,
            });
        }
        let mut buf = writer.finish()?;
        buf.flush().map_err(|source| CoreError::Io {
            path: tmp_file.clone(),
            source,
        })?;
        Ok(count)
    })();

    let count = match write_res {
        Ok(count) => count,
        Err(err) => {
            std::fs::remove_file(&tmp_file).ok();
            return Err(err);
        }
    };

    if let Err(source) = std::fs::rename(&tmp_file, output_file) {
        std::fs::remove_file(&tmp_file).ok();
        return Err(CoreError::Io {
            path: output_file.to_path_buf(),
            source,
        });
    }
    Ok(count)
}
