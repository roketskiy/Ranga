//! Core data structures for manga pages, speech bubbles, text lines, and configuration.

use std::path::Path;
use std::path::PathBuf;
use serde::Deserialize;
use serde::Serialize;

/// Resolves the Ranga workspace or portable bundle root directory.
///
/// Honors `RANGA_MODELS_DIR` parent if set, then checks CWD and ancestors of the running
/// executable, and falls back to the executable's own directory so portable `.exe` builds
/// store `models/` next to the `.exe`.
#[must_use]
pub fn resolve_project_root() -> PathBuf {
    if let Ok(models_override) = std::env::var("RANGA_MODELS_DIR") {
        let trimmed = models_override.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                return parent.to_path_buf();
            }
        }
    }
    let has_bundle = |dir: &Path| {
        let models = dir.join("models");
        models.join("runtime").is_dir()
            || models.join("llama").is_dir()
            || models.join("llama-cuda").is_dir()
            || models.join("bubble-det.onnx").is_file()
            || models.join("Hy-MT3-1.8B-Q8_0.gguf").is_file()
    };
    if let Ok(exe) = std::env::current_exe() {
        let in_cargo_target = exe
            .parent()
            .and_then(|p| p.file_name())
            .is_some_and(|n| n == "debug" || n == "release")
            && exe
                .ancestors()
                .any(|a| a.file_name().is_some_and(|n| n == "target"));
        if !in_cargo_target
            && let Some(dir) = exe.parent()
        {
            return dir.to_path_buf();
        }
        if let Ok(cwd) = std::env::current_dir()
            && has_bundle(&cwd)
        {
            return cwd;
        }
        if in_cargo_target {
            for ancestor in exe.ancestors().skip(1).take(4) {
                if has_bundle(ancestor) {
                    return ancestor.to_path_buf();
                }
            }
        }
        if let Some(dir) = exe.parent() {
            return dir.to_path_buf();
        }
    }
    if let Ok(cwd) = std::env::current_dir()
        && has_bundle(&cwd)
    {
        return cwd;
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Resolves the default `models/` directory (`RANGA_MODELS_DIR` if set, otherwise `<project_root>/models`).
#[must_use]
pub fn resolve_default_models_dir() -> PathBuf {
    if let Ok(models_override) = std::env::var("RANGA_MODELS_DIR") {
        let trimmed = models_override.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    resolve_project_root().join("models")
}

/// Resolves a potentially relative path against the active workspace/bundle root when missing in CWD.
#[must_use]
pub fn resolve_path_from_root(path: &Path) -> PathBuf {
    if path.is_absolute() || path.exists() {
        return path.to_path_buf();
    }
    let candidate = resolve_project_root().join(path);
    if candidate.exists() {
        candidate
    } else {
        path.to_path_buf()
    }
}

/// A 2D point in image pixel coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

/// An axis-aligned rectangle in image pixel coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    /// Constructs a rectangle clamped to non-negative dimensions.
    #[must_use]
    pub fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width: width.max(0.0),
            height: height.max(0.0),
        }
    }

    /// Returns the horizontal center coordinate.
    #[must_use]
    pub fn center_x(&self) -> f32 {
        self.x + self.width * 0.5
    }

    /// Returns the vertical center coordinate.
    #[must_use]
    pub fn center_y(&self) -> f32 {
        self.y + self.height * 0.5
    }

    /// Returns the right edge coordinate.
    #[must_use]
    pub fn right(&self) -> f32 {
        self.x + self.width
    }

    /// Returns the bottom edge coordinate.
    #[must_use]
    pub fn bottom(&self) -> f32 {
        self.y + self.height
    }

    /// Returns rectangle area in square pixels.
    #[must_use]
    pub fn area(&self) -> f32 {
        self.width * self.height
    }

    /// Computes intersection area with another rectangle.
    #[must_use]
    pub fn intersection_area(&self, other: &Self) -> f32 {
        let left = self.x.max(other.x);
        let top = self.y.max(other.y);
        let right = self.right().min(other.right());
        let bottom = self.bottom().min(other.bottom());
        if right <= left || bottom <= top {
            return 0.0;
        }
        (right - left) * (bottom - top)
    }

    /// Returns true if the center of `other` falls inside `self`.
    #[must_use]
    pub fn contains_center_of(&self, other: &Self) -> bool {
        let cx = other.center_x();
        let cy = other.center_y();
        cx >= self.x && cx <= self.right() && cy >= self.y && cy <= self.bottom()
    }
}

/// Classification of a detected manga text container.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BubbleKind {
    /// Dialogue or narration enclosed in a speech bubble or box.
    #[default]
    Speech,
    /// Sound effects or floating text outside bubbles.
    FreeText,
}

/// Text reading direction inside a region or line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextOrientation {
    /// Top-to-bottom columns read right-to-left.
    #[default]
    Vertical,
    /// Left-to-right horizontal lines read top-to-bottom.
    Horizontal,
}

/// Inpainting strategy chosen for a bubble or text line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InpaintMode {
    /// Uniform fill matching clean bubble interior color.
    BubbleSolidFill { rgba: [u8; 4] },
    /// Neural inpainting via LaMa for textured or free-text regions.
    LamaInpaint,
}

impl Default for InpaintMode {
    fn default() -> Self {
        Self::BubbleSolidFill {
            rgba: [255, 255, 255, 255],
        }
    }
}

/// One fine-grained text line or column located inside a bubble or free-text area.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TextLine {
    pub id: usize,
    pub polygon: Vec<Point>,
    pub bbox: Rect,
    pub orientation: TextOrientation,
    /// Clockwise skew in degrees relative to the nearest horizontal or vertical axis.
    /// `None` means the line angle could not be estimated reliably.
    #[serde(default)]
    pub angle_degrees: Option<f32>,
    /// Furigana ruby lines are filtered from OCR output while still erased in inpainting.
    pub is_furigana: bool,
    pub text_ja: String,
    pub confidence: f32,
}

/// One detected speech bubble or free-text block with segmentation contour, lines, and translation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BubbleRegion {
    pub id: usize,
    pub reading_order: usize,
    pub kind: BubbleKind,
    pub bbox: Rect,
    /// Bubble contour polygon from segmentation (or bounding polygon fallback).
    pub contour: Vec<Point>,
    /// Largest inscribed safe rectangle inside the bubble interior for typesetting.
    pub safe_rect: Rect,
    pub inpaint_mode: InpaintMode,
    pub lines: Vec<TextLine>,
    pub source_ja: String,
    pub translated_zh: String,
    pub layout_override: Option<TextOrientation>,
    pub font_scale_override: Option<f32>,
}

impl BubbleRegion {
    /// Returns `true` when this bubble only holds symbols/hearts or empty OCR
    /// that should remain untouched in the original manga artwork.
    #[must_use]
    pub fn should_preserve_original(&self) -> bool {
        is_non_dialogue_text(&self.source_ja)
    }

    /// Infers reading orientation from Stage 2 detected text lines first, falling back to box geometry.
    #[must_use]
    pub fn inferred_orientation(&self) -> TextOrientation {
        // Extreme flat free-text banners can have wide horizontal text split into tall per-char fragments.
        if self.kind == BubbleKind::FreeText && self.bbox.width >= self.bbox.height * 2.0 {
            return TextOrientation::Horizontal;
        }

        let mut strong_v = 0.0f32;
        let mut strong_h = 0.0f32;
        let mut any_v = 0usize;
        let mut any_h = 0usize;

        for line in self.lines.iter().filter(|l| !l.is_furigana) {
            let w = line.bbox.width.max(0.0);
            let h = line.bbox.height.max(0.0);
            if w < 1.0 && h < 1.0 {
                continue;
            }
            let aspect = w.max(h) / w.min(h).max(1.0);
            match line.orientation {
                TextOrientation::Vertical => {
                    any_v += 1;
                    if aspect >= 1.2 {
                        strong_v += h;
                    }
                }
                TextOrientation::Horizontal => {
                    any_h += 1;
                    if aspect >= 1.2 {
                        strong_h += w;
                    }
                }
            }
        }

        if strong_v > strong_h {
            return TextOrientation::Vertical;
        }
        if strong_h > strong_v {
            return TextOrientation::Horizontal;
        }
        if any_v > any_h && self.bbox.height >= self.bbox.width * 0.88 {
            return TextOrientation::Vertical;
        }
        if any_h > any_v && self.bbox.width >= self.bbox.height * 0.88 {
            return TextOrientation::Horizontal;
        }
        if self.bbox.height >= self.bbox.width * 1.15
            || self.safe_rect.height >= self.safe_rect.width * 1.15
        {
            TextOrientation::Vertical
        } else {
            TextOrientation::Horizontal
        }
    }
}

/// Classifies OCR text that has no semantic dialogue to translate (hearts, punctuation, or empty marks).
/// Kana interjections are ordinary dialogue and stay translatable.
#[must_use]
pub fn is_non_dialogue_text(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.chars().any(is_kanji_char) {
        return false;
    }

    let mut has_kana = false;
    let mut latin_count = 0usize;
    let mut digit_count = 0usize;

    for ch in trimmed.chars() {
        if ('\u{3041}'..='\u{3096}').contains(&ch) || ('\u{30A1}'..='\u{30F6}').contains(&ch) {
            has_kana = true;
        } else if ch.is_ascii_alphabetic() {
            latin_count += 1;
        } else if ch.is_ascii_digit() {
            digit_count += 1;
        }
    }

    if has_kana {
        return false;
    }
    latin_count <= 1 && digit_count == 0
}

fn is_kanji_char(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}
/// Processing stage of a single manga page.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageStage {
    #[default]
    Pending,
    BubblesDetected,
    TextLocated,
    OcrDone,
    Inpainted,
    Translated,
    TypesetDone,
    Failed {
        stage: String,
        error: String,
    },
}

impl PageStage {
    /// Human-readable Chinese label for UI progress badges.
    #[must_use]
    pub fn label_zh(&self) -> &str {
        match self {
            Self::Pending => "等待处理",
            Self::BubblesDetected => "气泡已识别",
            Self::TextLocated => "文字已定位",
            Self::OcrDone => "OCR 已完成",
            Self::Inpainted => "去字已完成",
            Self::Translated => "翻译已完成",
            Self::TypesetDone => "嵌字已完成",
            Self::Failed { .. } => "处理失败",
        }
    }

    /// Normalized stage fraction in `0.0..=1.0` for progress bars.
    #[must_use]
    pub fn progress_fraction(&self) -> f32 {
        match self {
            Self::Pending => 0.0,
            Self::BubblesDetected => 0.16,
            Self::TextLocated => 0.33,
            Self::OcrDone => 0.50,
            Self::Inpainted => 0.67,
            Self::Translated => 0.84,
            Self::TypesetDone => 1.0,
            Self::Failed { .. } => 0.0,
        }
    }
}

/// Persistent document state for one manga page.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PageDocument {
    pub index: usize,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub stage: PageStage,
    pub bubbles: Vec<BubbleRegion>,
    pub source_image_path: PathBuf,
    #[serde(default)]
    pub masks_dir: Option<PathBuf>,
    pub overlay_image_path: Option<PathBuf>,
    pub inpainted_image_path: Option<PathBuf>,
    pub rendered_image_path: Option<PathBuf>,
}

/// Glossary pair injected into translation prompts for consistent names and terms.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlossaryEntry {
    pub source_ja: String,
    pub target_zh: String,
    pub note: String,
}

/// Dual translation backend configuration (local Hy-MT3-1.8B or remote OpenAI ChatCompletions).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TranslationBackend {
    LocalHyMt3 {
        server_url: String,
        model_path: PathBuf,
        llama_server_path: Option<PathBuf>,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        repetition_penalty: f32,
    },
    RemoteOpenAi {
        base_url: String,
        api_key: String,
        model: String,
        temperature: f32,
    },
}

/// Default filename for the optional local translation GGUF model under `models_dir`.
pub const DEFAULT_TRANSLATION_MODEL_FILENAME: &str = "Hy-MT3-1.8B-Q8_0.gguf";

impl Default for TranslationBackend {
    fn default() -> Self {
        Self::LocalHyMt3 {
            server_url: "http://127.0.0.1:8089/v1".to_string(),
            model_path: resolve_default_models_dir().join(DEFAULT_TRANSLATION_MODEL_FILENAME),
            llama_server_path: None,
            temperature: 0.7,
            top_p: 0.6,
            top_k: 20,
            repetition_penalty: 1.05,
        }
    }
}

/// Global pipeline configuration persisted alongside a project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PipelineConfig {
    pub models_dir: PathBuf,
    pub work_dir: PathBuf,
    pub proxy_url: Option<String>,
    pub font_path: Option<PathBuf>,
    pub target_language: String,
    pub backend: TranslationBackend,
    pub use_yolo_bubble_seg: bool,
    pub enable_lama_inpainting: bool,
    #[serde(default = "default_bubble_score_thresh")]
    pub bubble_score_thresh: f32,
    #[serde(default = "default_text_det_thresh")]
    pub text_det_thresh: f32,
    #[serde(default = "default_furigana_ratio")]
    pub furigana_width_ratio: f32,
    #[serde(default = "default_lama_pad")]
    pub lama_mask_pad: i32,
    #[serde(default = "default_font_scale")]
    pub default_font_scale: f32,
    #[serde(default = "default_auto_clean_intermediates")]
    pub auto_clean_intermediates: bool,
    pub glossary: Vec<GlossaryEntry>,
}

fn default_bubble_score_thresh() -> f32 {
    0.45
}

fn default_text_det_thresh() -> f32 {
    0.2
}

fn default_furigana_ratio() -> f32 {
    0.52
}

fn default_lama_pad() -> i32 {
    6
}

fn default_font_scale() -> f32 {
    1.0
}

fn default_auto_clean_intermediates() -> bool {
    true
}

impl Default for PipelineConfig {
    fn default() -> Self {
        let root = resolve_project_root();
        Self {
            models_dir: resolve_default_models_dir(),
            work_dir: root.join("artifacts").join("work"),
            proxy_url: Some("http://127.0.0.1:7897".to_string()),
            font_path: None,
            target_language: "中文".to_string(),
            backend: TranslationBackend::default(),
            use_yolo_bubble_seg: true,
            enable_lama_inpainting: true,
            bubble_score_thresh: default_bubble_score_thresh(),
            text_det_thresh: default_text_det_thresh(),
            furigana_width_ratio: default_furigana_ratio(),
            lama_mask_pad: default_lama_pad(),
            default_font_scale: default_font_scale(),
            auto_clean_intermediates: default_auto_clean_intermediates(),
            glossary: Vec::new(),
        }
    }
}

/// Complete project state serialized as `project.json`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectState {
    pub title: String,
    pub input_path: Option<PathBuf>,
    pub pages: Vec<PageDocument>,
    pub config: PipelineConfig,
}

impl ProjectState {
    /// Saves project state to `path` atomically via a temporary sibling file.
    pub fn save_to_file(&self, path: &std::path::Path) -> Result<(), crate::CoreError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| crate::CoreError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let json = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json).map_err(|source| crate::CoreError::Io {
            path: tmp.clone(),
            source,
        })?;
        std::fs::rename(&tmp, path).map_err(|source| crate::CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(())
    }

    /// Loads project state from `path`.
    pub fn load_from_file(path: &std::path::Path) -> Result<Self, crate::CoreError> {
        let raw = std::fs::read_to_string(path).map_err(|source| crate::CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(serde_json::from_str(&raw)?)
    }
}
