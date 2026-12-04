//! Automated 6-stage manga translation pipeline plus standalone single-stage test entrypoints.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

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
    #[error("OCR worker panicked")]
    OcrWorkerPanicked,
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
    /// Wall time spent in the stage that just completed for this page.
    pub stage_elapsed: Duration,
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

/// Standalone Stage 3: recognizes located bubbles with `PaddleOCR-VL-1.6-manga-v6`.
pub fn stage_ocr(page: &mut PageDocument, config: &PipelineConfig) -> Result<(), PipelineError> {
    if page.bubbles.is_empty() || page.bubbles.iter().all(|b| b.lines.is_empty()) {
        let _preview = stage_text_loc(page, config)?;
    }
    let models = manga_vision::ensure_models(&config.models_dir, config.proxy_url.as_deref())?;
    let img = image::open(&page.source_image_path)?;

    manga_vision::recognize_page_ocr(&models, &img, &mut page.bubbles)?;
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

    let policy = if matches!(
        page.stage,
        PageStage::OcrDone | PageStage::Inpainted | PageStage::Translated | PageStage::TypesetDone
    ) {
        manga_vision::NonDialoguePolicy::PreserveOriginal
    } else {
        manga_vision::NonDialoguePolicy::EraseAll
    };
    let inpainted_rgb = manga_vision::inpaint_page(
        &ort_env,
        &models,
        &img,
        &page.bubbles,
        &masks,
        manga_vision::InpaintOptions {
            enable_lama: config.enable_lama_inpainting,
            lama_pad: config.lama_mask_pad,
            policy,
        },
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

    // Pass 1: Vision stages run in VRAM-isolated sub-passes so models do not crowd 6 GB WDDM VRAM,
    // while keeping retained images bounded so 16 GB hosts never swap to disk.
    const MAX_INPAINT_CACHE_BYTES: usize = 512 * 1024 * 1024;
    let mut page_masks: Vec<PageMaskSet> = Vec::with_capacity(total_pages);
    let mut inpainted_cache: Vec<Option<image::RgbImage>> = Vec::with_capacity(total_pages);
    let mut cached_inpaint_bytes = 0usize;

    enum DiskWriteJob {
        Masks {
            dir: std::path::PathBuf,
            masks: PageMaskSet,
        },
        RgbaPng {
            path: std::path::PathBuf,
            img: RgbaImage,
        },
        RgbPng {
            path: std::path::PathBuf,
            img: image::RgbImage,
        },
    }

    let (disk_tx, disk_rx) = std::sync::mpsc::sync_channel::<DiskWriteJob>(8);
    let shared_rx = Arc::new(Mutex::new(disk_rx));
    let disk_workers: Vec<_> = (0..3)
        .map(|_| {
            let rx = Arc::clone(&shared_rx);
            std::thread::spawn(move || -> Result<(), PipelineError> {
                loop {
                    let job = {
                        let guard = rx.lock().map_err(|_| PipelineError::OcrWorkerPanicked)?;
                        guard.recv()
                    };
                    match job {
                        Ok(DiskWriteJob::Masks { dir, masks }) => masks.save_to_dir(&dir)?,
                        Ok(DiskWriteJob::RgbaPng { path, img }) => img.save(&path)?,
                        Ok(DiskWriteJob::RgbPng { path, img }) => img.save(&path)?,
                        Err(_) => break,
                    }
                }
                Ok(())
            })
        })
        .collect();

    let run_res = (|| -> Result<(), PipelineError> {
        // Sub-pass 1A: Bubble detection/segmentation (dropped before Stage 2 to leave full VRAM for text det).
        {
            let mut bubble_sessions =
                manga_vision::BubbleSessions::load(&ort_env, &models, config.use_yolo_bubble_seg)?;

            for (idx, page) in project.pages.iter_mut().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PipelineError::Cancelled);
                }
                let started = Instant::now();
                let img = image::open(&page.source_image_path)?;

                let (regions, masks) = manga_vision::detect_and_segment_with_sessions(
                    &mut bubble_sessions,
                    &img,
                    config.bubble_score_thresh,
                )?;
                let masks_dir = stage_dir.join(format!("masks_page_{idx:04}"));
                page.masks_dir = Some(masks_dir.clone());
                page.bubbles = regions;
                page.stage = PageStage::BubblesDetected;
                page.overlay_image_path = None;
                on_progress(ProgressEvent {
                    page_index: idx,
                    total_pages,
                    stage: PageStage::BubblesDetected,
                    page_snapshot: page.clone(),
                    preview_rgba: None,
                    stage_elapsed: started.elapsed(),
                });

                disk_tx
                    .send(DiskWriteJob::Masks {
                        dir: masks_dir,
                        masks: masks.clone(),
                    })
                    .map_err(|_| PipelineError::OcrWorkerPanicked)?;

                page_masks.push(masks);
            }
        }

        if cancel.load(Ordering::Relaxed) {
            return Err(PipelineError::Cancelled);
        }

        // Sub-pass 1B: Bounded-resolution text localization with `ppocr_det` alone in VRAM.
        {
            let mut text_det_session = manga_vision::build_session(&ort_env, &models.ppocr_det)?;
            for (idx, (page, masks)) in project.pages.iter_mut().zip(&page_masks).enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PipelineError::Cancelled);
                }
                let started = Instant::now();
                let img = image::open(&page.source_image_path)?;
                manga_vision::locate_text_lines_with_session(
                    &mut text_det_session,
                    &img,
                    &mut page.bubbles,
                    masks,
                    config.text_det_thresh,
                    config.furigana_width_ratio,
                )?;
                page.stage = PageStage::TextLocated;
                let overlay2 = manga_vision::render_detection_overlay(&img, &page.bubbles);
                let overlay_path = stage_dir.join(format!("page_{idx:04}_overlay.png"));
                page.overlay_image_path = Some(overlay_path.clone());
                emit_with_preview(
                    idx,
                    total_pages,
                    page,
                    overlay2.clone(),
                    started.elapsed(),
                    &mut on_progress,
                );
                disk_tx
                    .send(DiskWriteJob::RgbaPng {
                        path: overlay_path,
                        img: overlay2,
                    })
                    .map_err(|_| PipelineError::OcrWorkerPanicked)?;
            }
        }

        if cancel.load(Ordering::Relaxed) {
            return Err(PipelineError::Cancelled);
        }

        // Sub-pass 1C: PaddleOCR-VL manga recognition over bounded page chunks.
        {
            let mut ocr_sessions = manga_vision::OcrSessions::load(&models)?;
            const OCR_CHUNK: usize = 8;
            for chunk_start in (0..total_pages).step_by(OCR_CHUNK) {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PipelineError::Cancelled);
                }
                let chunk_end = (chunk_start + OCR_CHUNK).min(total_pages);
                let started = Instant::now();
                let mut chunk_imgs = Vec::with_capacity(chunk_end - chunk_start);
                for page in &project.pages[chunk_start..chunk_end] {
                    chunk_imgs.push(image::open(&page.source_image_path)?);
                }
                {
                    let mut batch: Vec<(&DynamicImage, &mut [manga_core::BubbleRegion])> =
                        chunk_imgs
                            .iter()
                            .zip(project.pages[chunk_start..chunk_end].iter_mut())
                            .map(|(img, page)| (img, page.bubbles.as_mut_slice()))
                            .collect();
                    manga_vision::recognize_pages_ocr_with_sessions(&mut ocr_sessions, &mut batch)?;
                }
                // OCR runs in page chunks; attribute the chunk wall time evenly per page.
                let per_page_elapsed = started.elapsed() / (chunk_end - chunk_start) as u32;
                for (offset, page) in project.pages[chunk_start..chunk_end].iter_mut().enumerate() {
                    page.stage = PageStage::OcrDone;
                    on_progress(ProgressEvent {
                        page_index: chunk_start + offset,
                        total_pages,
                        stage: PageStage::OcrDone,
                        page_snapshot: page.clone(),
                        preview_rgba: None,
                        stage_elapsed: per_page_elapsed,
                    });
                }
            }
        }

        if cancel.load(Ordering::Relaxed) {
            return Err(PipelineError::Cancelled);
        }

        // Sub-pass 1D: LaMa + solid-fill inpainting with full VRAM isolated to LaMa.
        {
            let mut inpaint_session =
                manga_vision::InpaintSession::new(&ort_env, &models, config.enable_lama_inpainting);
            for (idx, (page, masks)) in project.pages.iter_mut().zip(page_masks).enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PipelineError::Cancelled);
                }
                let started = Instant::now();
                let img = image::open(&page.source_image_path)?;
                let inpainted_rgb = inpaint_session.inpaint_page(
                    &img,
                    &page.bubbles,
                    &masks,
                    config.lama_mask_pad,
                    manga_vision::NonDialoguePolicy::PreserveOriginal,
                )?;
                let inpaint_path = stage_dir.join(format!("page_{idx:04}_inpainted.png"));
                page.inpainted_image_path = Some(inpaint_path.clone());
                page.stage = PageStage::Inpainted;
                let inpaint_rgba = DynamicImage::ImageRgb8(inpainted_rgb.clone()).to_rgba8();
                let raw_bytes = inpainted_rgb.as_raw().len();
                if cached_inpaint_bytes + raw_bytes <= MAX_INPAINT_CACHE_BYTES {
                    cached_inpaint_bytes += raw_bytes;
                    inpainted_cache.push(Some(inpainted_rgb.clone()));
                    disk_tx
                        .send(DiskWriteJob::RgbPng {
                            path: inpaint_path,
                            img: inpainted_rgb,
                        })
                        .map_err(|_| PipelineError::OcrWorkerPanicked)?;
                } else {
                    inpainted_rgb.save(&inpaint_path)?;
                    inpainted_cache.push(None);
                }
                emit_with_preview(
                    idx,
                    total_pages,
                    page,
                    inpaint_rgba,
                    started.elapsed(),
                    &mut on_progress,
                );
            }
        }

        // Pass 2: Translation + Typesetting (background PNG disk writes overlap with Pass 2 LLM work).
        let _llama_guard = start_local_server_if_needed(&config)?;
        let mut prev_context = String::new();

        for (idx, (page, cached_rgb)) in project.pages.iter_mut().zip(inpainted_cache).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(PipelineError::Cancelled);
            }

            let started = Instant::now();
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
                stage_elapsed: started.elapsed(),
            });

            let typeset_started = Instant::now();
            let base_img = match cached_rgb {
                Some(rgb) => DynamicImage::ImageRgb8(rgb),
                None => {
                    let path = page
                        .inpainted_image_path
                        .as_deref()
                        .unwrap_or(&page.source_image_path);
                    image::open(path)?
                }
            };
            let mut effective_bubbles = page.bubbles.clone();
            for b in &mut effective_bubbles {
                if b.font_scale_override.is_none() && (config.default_font_scale - 1.0).abs() > 0.01
                {
                    b.font_scale_override = Some(config.default_font_scale);
                }
            }
            let rendered_rgba =
                manga_typeset::render_translated_page(&base_img, &effective_bubbles, &font)?;
            let rendered_path = stage_dir.join(format!("page_{idx:04}_final.png"));
            page.rendered_image_path = Some(rendered_path.clone());
            page.stage = PageStage::TypesetDone;
            emit_with_preview(
                idx,
                total_pages,
                page,
                rendered_rgba.clone(),
                typeset_started.elapsed(),
                &mut on_progress,
            );
            disk_tx
                .send(DiskWriteJob::RgbaPng {
                    path: rendered_path,
                    img: rendered_rgba,
                })
                .map_err(|_| PipelineError::OcrWorkerPanicked)?;
        }

        Ok(())
    })();

    drop(disk_tx);
    let mut disk_err = None;
    for worker in disk_workers {
        match worker.join() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                if disk_err.is_none() {
                    disk_err = Some(err);
                }
            }
            Err(_) => {
                if disk_err.is_none() {
                    disk_err = Some(PipelineError::OcrWorkerPanicked);
                }
            }
        }
    }
    run_res?;
    if let Some(err) = disk_err {
        return Err(err);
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
    elapsed: Duration,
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
        stage_elapsed: elapsed,
    });
}

fn truncate_context(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}
