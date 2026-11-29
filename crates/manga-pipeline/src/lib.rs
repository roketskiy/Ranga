//! Automated 6-stage manga translation pipeline plus standalone single-stage test entrypoints.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use image::DynamicImage;
use image::RgbaImage;
use manga_core::PageDocument;
use manga_core::PageStage;
use manga_core::PipelineConfig;
use manga_core::ProjectState;
use manga_core::TranslationBackend;
use manga_translate::LlamaServerGuard;
use manga_translate::TranslateError;
use manga_typeset::TypesetError;
use manga_typeset::TypesetFont;
use manga_vision::PageMaskSet;
use manga_vision::VisionError;
use thiserror::Error;

/// Errors returned by the end-to-end or single-stage manga pipeline.
#[derive(Debug, Error)]
#[must_use]
pub enum PipelineError {
    #[error("Core error: {0}")]
    Core(#[from] manga_core::CoreError),
    #[error("Vision error: {0}")]
    Vision(#[from] VisionError),
    #[error("Translation error: {0}")]
    Translate(#[from] TranslateError),
    #[error("Typesetting error: {0}")]
    Typeset(#[from] TypesetError),
    #[error("Image decode error: {0}")]
    Image(#[from] image::ImageError),
    #[error("Pipeline cancelled")]
    Cancelled,
}

/// Live preview payload emitted to the Rune UI after each completed page stage.
#[derive(Clone, Debug)]
pub struct ProgressEvent {
    pub page_index: usize,
    pub total_pages: usize,
    pub stage: PageStage,
    pub page_snapshot: PageDocument,
    /// Optional RGBA preview pixels ready for direct `rune::Pixels::set` streaming.
    pub preview_rgba: Option<(u32, u32, Vec<u8>)>,
}

/// Standalone Stage 1: detects & segments speech bubbles, saves mask directory and overlay PNG.
pub fn stage_bubbles(
    page: &mut PageDocument,
    config: &PipelineConfig,
) -> Result<(u32, u32, Vec<u8>), PipelineError> {
    let models = manga_vision::ensure_models(&config.models_dir, config.proxy_url.as_deref())?;
    let ort_env = manga_vision::init_ort_env(&config.models_dir)?;
    let img = image::open(&page.source_image_path)?;
    let (regions, masks) = manga_vision::detect_and_segment_bubbles(
        &ort_env,
        &models,
        &img,
        config.use_yolo_bubble_seg,
        config.bubble_score_thresh,
    )?;

    let stage_dir = ensure_stage_dir(config)?;
    let masks_dir = stage_dir.join(format!("masks_page_{:04}", page.index));
    masks.save_to_dir(&masks_dir)?;
    page.masks_dir = Some(masks_dir);
    page.bubbles = regions;
    page.stage = PageStage::BubblesDetected;

    let overlay = manga_vision::render_detection_overlay(&img, &page.bubbles);
    let overlay_path = stage_dir.join(format!("page_{:04}_overlay.png", page.index));
    overlay.save(&overlay_path)?;
    page.overlay_image_path = Some(overlay_path);

    let (w, h) = overlay.dimensions();
    Ok((w, h, overlay.into_raw()))
}

/// Standalone Stage 2: locates text lines and filters furigana inside previously detected bubbles.
pub fn stage_text_loc(
    page: &mut PageDocument,
    config: &PipelineConfig,
) -> Result<(u32, u32, Vec<u8>), PipelineError> {
    if page.bubbles.is_empty() {
        let _preview = stage_bubbles(page, config)?;
    }
    let models = manga_vision::ensure_models(&config.models_dir, config.proxy_url.as_deref())?;
    let ort_env = manga_vision::init_ort_env(&config.models_dir)?;
    let img = image::open(&page.source_image_path)?;
    let masks = PageMaskSet::load_or_fallback(page.masks_dir.as_deref(), &page.bubbles);

    manga_vision::locate_text_lines(
        &ort_env,
        &models,
        &img,
        &mut page.bubbles,
        &masks,
        config.text_det_thresh,
        config.furigana_width_ratio,
    )?;
    page.stage = PageStage::TextLocated;

    let stage_dir = ensure_stage_dir(config)?;
    let overlay = manga_vision::render_detection_overlay(&img, &page.bubbles);
    let overlay_path = stage_dir.join(format!("page_{:04}_overlay.png", page.index));
    overlay.save(&overlay_path)?;
    page.overlay_image_path = Some(overlay_path);

    let (w, h) = overlay.dimensions();
    Ok((w, h, overlay.into_raw()))
}

/// Standalone Stage 3: runs PP-OCRv5 recognition on located text lines.
pub fn stage_ocr(page: &mut PageDocument, config: &PipelineConfig) -> Result<(), PipelineError> {
    if page.bubbles.is_empty() || page.bubbles.iter().all(|b| b.lines.is_empty()) {
        let _preview = stage_text_loc(page, config)?;
    }
    let models = manga_vision::ensure_models(&config.models_dir, config.proxy_url.as_deref())?;
    let ort_env = manga_vision::init_ort_env(&config.models_dir)?;
    let img = image::open(&page.source_image_path)?;

    manga_vision::recognize_page_ocr(&ort_env, &models, &img, &mut page.bubbles)?;
    page.stage = PageStage::OcrDone;
    Ok(())
}

/// Standalone Stage 4: removes Japanese text via solid bubble fill and optional LaMa inpainting.
pub fn stage_inpaint(
    page: &mut PageDocument,
    config: &PipelineConfig,
) -> Result<(u32, u32, Vec<u8>), PipelineError> {
    if page.bubbles.is_empty() || page.bubbles.iter().all(|b| b.lines.is_empty()) {
        let _preview = stage_text_loc(page, config)?;
    }
    let models = manga_vision::ensure_models(&config.models_dir, config.proxy_url.as_deref())?;
    let ort_env = manga_vision::init_ort_env(&config.models_dir)?;
    let img = image::open(&page.source_image_path)?;
    let masks = PageMaskSet::load_or_fallback(page.masks_dir.as_deref(), &page.bubbles);

    let inpainted_rgb = manga_vision::inpaint_page(
        &ort_env,
        &models,
        &img,
        &page.bubbles,
        &masks,
        config.enable_lama_inpainting,
        config.lama_mask_pad,
    )?;

    let stage_dir = ensure_stage_dir(config)?;
    let inpaint_path = stage_dir.join(format!("page_{:04}_inpainted.png", page.index));
    inpainted_rgb.save(&inpaint_path)?;
    page.inpainted_image_path = Some(inpaint_path);
    page.stage = PageStage::Inpainted;

    let rgba = DynamicImage::ImageRgb8(inpainted_rgb).to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((w, h, rgba.into_raw()))
}

/// Standalone Stage 5: translates OCR text on `page` using local Hy-MT3-1.8B or remote OpenAI.
pub fn stage_translate(
    page: &mut PageDocument,
    config: &PipelineConfig,
    prev_page_context: Option<&str>,
) -> Result<String, PipelineError> {
    let _llama_guard = start_local_server_if_needed(config)?;
    let summary = manga_translate::translate_page(
        page,
        &config.backend,
        &config.glossary,
        prev_page_context,
        &config.target_language,
        config.proxy_url.as_deref(),
    )?;
    page.stage = PageStage::Translated;
    Ok(summary)
}

/// Standalone Stage 6: renders translated Chinese bubbles onto the best available base image.
pub fn stage_typeset(
    page: &mut PageDocument,
    config: &PipelineConfig,
) -> Result<(u32, u32, Vec<u8>), PipelineError> {
    let font = TypesetFont::load(config.font_path.as_deref())?;
    let base_path = page
        .inpainted_image_path
        .as_deref()
        .unwrap_or(&page.source_image_path);
    let base_img = image::open(base_path)?;

    let mut effective_bubbles = page.bubbles.clone();
    for b in &mut effective_bubbles {
        if b.font_scale_override.is_none() && (config.default_font_scale - 1.0).abs() > 0.01 {
            b.font_scale_override = Some(config.default_font_scale);
        }
    }

    let rendered = manga_typeset::render_translated_page(&base_img, &effective_bubbles, &font)?;
    let stage_dir = ensure_stage_dir(config)?;
    let out_path = stage_dir.join(format!("page_{:04}_final.png", page.index));
    rendered.save(&out_path)?;
    page.rendered_image_path = Some(out_path);
    page.stage = PageStage::TypesetDone;
    let (w, h) = rendered.dimensions();
    Ok((w, h, rendered.into_raw()))
}

/// Runs the full automated 6-stage pipeline across `project.pages`.
///
/// Vision stages run across all pages first, then translation runs in reading sequence so
/// `Hy-MT3-1.8B` (or remote OpenAI) gets the full VRAM budget and previous-page context.
pub fn run_full_pipeline<F>(
    project: &mut ProjectState,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<(), PipelineError>
where
    F: FnMut(ProgressEvent),
{
    let config = project.config.clone();
    let total_pages = project.pages.len();
    if total_pages == 0 {
        return Ok(());
    }

    let models = manga_vision::ensure_models(&config.models_dir, config.proxy_url.as_deref())?;
    let ort_env = manga_vision::init_ort_env(&config.models_dir)?;
    let font = TypesetFont::load(config.font_path.as_deref())?;
    let stage_dir = ensure_stage_dir(&config)?;

    // Pass 1: Vision stages in an explicit scope so ONNX sessions drop before LLM Pass 2.
    {
        let mut bubble_sessions =
            manga_vision::BubbleSessions::load(&ort_env, &models, config.use_yolo_bubble_seg)?;
        let mut text_det_session = manga_vision::build_session(&ort_env, &models.ppocr_det)?;
        let mut ocr_sessions = manga_vision::OcrSessions::load(&ort_env, &models)?;
        let mut lama_session = if config.enable_lama_inpainting && models.lama_inpaint.is_file() {
            Some(manga_vision::build_session(&ort_env, &models.lama_inpaint)?)
        } else {
            None
        };

        for (idx, page) in project.pages.iter_mut().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(PipelineError::Cancelled);
            }
            let img = image::open(&page.source_image_path)?;

            // Stage 1: Bubble recognition + segmentation
            let (mut regions, masks) = manga_vision::detect_and_segment_with_sessions(
                &mut bubble_sessions,
                &img,
                config.bubble_score_thresh,
            )?;
            let masks_dir = stage_dir.join(format!("masks_page_{idx:04}"));
            masks.save_to_dir(&masks_dir)?;
            page.masks_dir = Some(masks_dir);
            page.bubbles = regions.clone();
            page.stage = PageStage::BubblesDetected;
            let overlay1 = manga_vision::render_detection_overlay(&img, &page.bubbles);
            let overlay_path = stage_dir.join(format!("page_{idx:04}_overlay.png"));
            overlay1.save(&overlay_path)?;
            page.overlay_image_path = Some(overlay_path.clone());
            emit_with_preview(idx, total_pages, page, overlay1, &mut on_progress);

            // Stage 2: Dedicated fine-grained text location
            manga_vision::locate_text_lines_with_session(
                &mut text_det_session,
                &img,
                &mut regions,
                &masks,
                config.text_det_thresh,
                config.furigana_width_ratio,
            )?;
            page.bubbles = regions.clone();
            page.stage = PageStage::TextLocated;
            let overlay2 = manga_vision::render_detection_overlay(&img, &page.bubbles);
            overlay2.save(&overlay_path)?;
            emit_with_preview(idx, total_pages, page, overlay2, &mut on_progress);

            // Stage 3: PP-OCRv5 Japanese recognition
            manga_vision::recognize_page_ocr_with_sessions(&mut ocr_sessions, &img, &mut regions)?;
            page.bubbles = regions;
            page.stage = PageStage::OcrDone;
            on_progress(ProgressEvent {
                page_index: idx,
                total_pages,
                stage: PageStage::OcrDone,
                page_snapshot: page.clone(),
                preview_rgba: None,
            });

            // Stage 4: Inpainting / clean text removal
            let inpainted_rgb = manga_vision::inpaint_page_with_session(
                lama_session.as_mut(),
                &img,
                &page.bubbles,
                &masks,
                config.lama_mask_pad,
            )?;
            let inpaint_path = stage_dir.join(format!("page_{idx:04}_inpainted.png"));
            inpainted_rgb.save(&inpaint_path)?;
            page.inpainted_image_path = Some(inpaint_path);
            page.stage = PageStage::Inpainted;
            let inpaint_rgba = DynamicImage::ImageRgb8(inpainted_rgb).to_rgba8();
            emit_with_preview(idx, total_pages, page, inpaint_rgba, &mut on_progress);
        }
    }

    // Pass 2: Translation + Typesetting (serial per page for clean cross-page context).
    let _llama_guard = start_local_server_if_needed(&config)?;
    let mut prev_context = String::new();

    for (idx, page) in project.pages.iter_mut().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(PipelineError::Cancelled);
        }

        // Stage 5: Local Hy-MT3-1.8B or Remote OpenAI ChatCompletions translation
        let summary = manga_translate::translate_page(
            page,
            &config.backend,
            &config.glossary,
            if prev_context.is_empty() {
                None
            } else {
                Some(prev_context.as_str())
            },
            &config.target_language,
            config.proxy_url.as_deref(),
        )?;
        if !summary.is_empty() {
            prev_context = truncate_context(&summary, 600);
        }
        page.stage = PageStage::Translated;
        on_progress(ProgressEvent {
            page_index: idx,
            total_pages,
            stage: PageStage::Translated,
            page_snapshot: page.clone(),
            preview_rgba: None,
        });

        // Stage 6: Vertical/Horizontal Chinese typesetting & final compositing
        let base_path = page
            .inpainted_image_path
            .as_deref()
            .unwrap_or(&page.source_image_path);
        let base_img = image::open(base_path)?;
        let mut effective_bubbles = page.bubbles.clone();
        for b in &mut effective_bubbles {
            if b.font_scale_override.is_none() && (config.default_font_scale - 1.0).abs() > 0.01 {
                b.font_scale_override = Some(config.default_font_scale);
            }
        }
        let rendered_rgba = manga_typeset::render_translated_page(
            &base_img,
            &effective_bubbles,
            &font,
        )?;
        let rendered_path = stage_dir.join(format!("page_{idx:04}_final.png"));
        rendered_rgba.save(&rendered_path)?;
        page.rendered_image_path = Some(rendered_path);
        page.stage = PageStage::TypesetDone;
        emit_with_preview(idx, total_pages, page, rendered_rgba, &mut on_progress);
    }

    Ok(())
}

/// Re-renders a single page after the user edits a bubble translation or layout override in the UI.
pub fn rerender_single_page(
    page: &mut PageDocument,
    config: &PipelineConfig,
) -> Result<(u32, u32, Vec<u8>), PipelineError> {
    stage_typeset(page, config)
}

/// Translates only one page using the configured local or remote engine and re-renders it.
pub fn retranslate_single_page(
    page: &mut PageDocument,
    config: &PipelineConfig,
) -> Result<(u32, u32, Vec<u8>), PipelineError> {
    let _summary = stage_translate(page, config, None)?;
    stage_typeset(page, config)
}

/// Helper to spawn a background automated run with cancellation token support.
pub fn spawn_pipeline(
    mut project: ProjectState,
    cancel: Arc<AtomicBool>,
    mut on_event: impl FnMut(ProgressEvent) + Send + 'static,
    on_finished: impl FnOnce(Result<ProjectState, PipelineError>) + Send + 'static,
) {
    std::thread::spawn(move || {
        let res = run_full_pipeline(&mut project, &cancel, &mut on_event);
        match res {
            Ok(()) => on_finished(Ok(project)),
            Err(err) => on_finished(Err(err)),
        }
    });
}

fn ensure_stage_dir(config: &PipelineConfig) -> Result<std::path::PathBuf, PipelineError> {
    let stage_dir = config.work_dir.join("stages");
    std::fs::create_dir_all(&stage_dir).map_err(|source| manga_core::CoreError::Io {
        path: stage_dir.clone(),
        source,
    })?;
    Ok(stage_dir)
}

fn start_local_server_if_needed(
    config: &PipelineConfig,
) -> Result<Option<LlamaServerGuard>, PipelineError> {
    match &config.backend {
        TranslationBackend::LocalHyMt3 {
            server_url,
            model_path,
            llama_server_path,
            ..
        } => {
            let guard = LlamaServerGuard::ensure_running(
                server_url,
                model_path,
                &config.models_dir,
                llama_server_path.as_deref(),
            )?;
            Ok(Some(guard))
        }
        TranslationBackend::RemoteOpenAi { .. } => Ok(None),
    }
}

fn emit_with_preview<F>(
    page_index: usize,
    total_pages: usize,
    page: &PageDocument,
    rgba: RgbaImage,
    on_progress: &mut F,
) where
    F: FnMut(ProgressEvent),
{
    let (w, h) = rgba.dimensions();
    on_progress(ProgressEvent {
        page_index,
        total_pages,
        stage: page.stage.clone(),
        page_snapshot: page.clone(),
        preview_rgba: Some((w, h, rgba.into_raw())),
    });
}

fn truncate_context(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}
