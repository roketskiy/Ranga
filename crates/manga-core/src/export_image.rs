//! Final-page encoding. Editor previews and intermediate files stay lossless.

use std::path::Path;

use image::DynamicImage;
use image::ImageEncoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::CompressionType;
use image::codecs::png::FilterType;
use image::codecs::png::PngEncoder;
use serde::Deserialize;
use serde::Serialize;

use crate::CoreError;
use crate::PageDocument;

/// Image policy for modified pages, independent of the archive container.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportQuality {
    /// Choose a codec per page and favor detail on large or colored pages.
    #[default]
    Smart,
    /// Favor detail over size.
    High,
    /// Favor small files for mobile reading.
    Compact,
    /// Preserve all rendered samples, including subtle color differences.
    Lossless,
}

pub(crate) struct ExportImage {
    pub extension: String,
    pub bytes: Vec<u8>,
}

fn original(path: &Path) -> Result<ExportImage, CoreError> {
    let bytes = std::fs::read(path).map_err(|source| CoreError::Io {
        path: path.to_owned(),
        source,
    })?;
    let extension = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("png")
        .to_owned();
    Ok(ExportImage { extension, bytes })
}

pub(crate) fn prepare(
    page: &PageDocument,
    quality: ExportQuality,
) -> Result<ExportImage, CoreError> {
    let source = crate::resolve_path_from_root(&page.source_image_path);
    let Some(path) = page
        .rendered_image_path
        .as_ref()
        .or(page.inpainted_image_path.as_ref())
    else {
        return original(&source);
    };
    let path = crate::resolve_path_from_root(path);
    if path == source {
        return original(&source);
    }
    let rendered = image::open(&path).map_err(|source| CoreError::Image {
        path: path.clone(),
        source,
    })?;
    // The pipeline also emits a preview for pages without dialogue. Check the
    // pixels before reusing the original: an inpaint-only edit must survive.
    if page
        .bubbles
        .iter()
        .all(|b| b.translated_zh.trim().is_empty())
        && let Ok(raw) = original(&source)
        && let Ok(decoded) = image::load_from_memory(&raw.bytes)
        && decoded.into_rgba8() == rendered.to_rgba8()
    {
        return Ok(raw);
    }
    let source_png = source
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("png"));
    encode(rendered, quality, source_png).map_err(|source| CoreError::Image { path, source })
}

fn encode(
    image: DynamicImage,
    quality: ExportQuality,
    source_png: bool,
) -> image::ImageResult<ExportImage> {
    let (w, h) = (image.width(), image.height());
    let mut bytes = Vec::new();
    let transparent = image
        .as_rgba8()
        .is_some_and(|rgba| rgba.as_raw().as_chunks::<4>().0.iter().any(|p| p[3] != 255));
    let special = !matches!(
        image,
        DynamicImage::ImageRgba8(_) | DynamicImage::ImageRgb8(_) | DynamicImage::ImageLuma8(_)
    );
    if transparent || special || w.max(h) > u32::from(u16::MAX) {
        return png(image);
    }
    let rgb = image.into_rgb8();
    // Glyphs have a slight blue tint (18,18,22) even on grayscale originals.
    // Only allow this tolerance on lossy output; PNG must remain pixel-exact.
    let mut max_chroma = 0;
    let mut midtones = 0_u64;
    for p in rgb.as_raw().as_chunks::<3>().0 {
        let hi = p[0].max(p[1]).max(p[2]);
        let lo = p[0].min(p[1]).min(p[2]);
        max_chroma = max_chroma.max(hi - lo);
        midtones += u64::from(hi > 32 && lo < 223);
    }
    let line_art =
        source_png && max_chroma <= 4 && midtones * 100 <= u64::from(w) * u64::from(h) * 3;
    let rgb = DynamicImage::ImageRgb8(rgb);
    if quality == ExportQuality::Lossless || (line_art && quality != ExportQuality::Compact) {
        return png(if max_chroma == 0 {
            DynamicImage::ImageLuma8(rgb.into_luma8())
        } else {
            rgb
        });
    }
    let grayscale = max_chroma <= 4;
    let q = match quality {
        ExportQuality::Compact => 85,
        ExportQuality::Smart if grayscale && w.max(h) < 2000 => 92,
        _ => 95,
    };
    let pixels = if grayscale {
        DynamicImage::ImageLuma8(rgb.into_luma8())
    } else {
        rgb
    };
    JpegEncoder::new_with_quality(&mut bytes, q).encode(
        pixels.as_bytes(),
        w,
        h,
        pixels.color().into(),
    )?;
    Ok(ExportImage {
        extension: "jpg".to_owned(),
        bytes,
    })
}

fn png(image: DynamicImage) -> image::ImageResult<ExportImage> {
    let mut bytes = Vec::new();
    PngEncoder::new_with_quality(&mut bytes, CompressionType::Default, FilterType::Adaptive)
        .write_image(
            image.as_bytes(),
            image.width(),
            image.height(),
            image.color().into(),
        )?;
    Ok(ExportImage {
        extension: "png".to_owned(),
        bytes,
    })
}
