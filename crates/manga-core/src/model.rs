//! Core data structures for manga pages, speech bubbles, text lines, and configuration.

use std::path::Path;
use std::path::PathBuf;
use serde::Deserialize;
use serde::Serialize;

/// Resolves the Ranga workspace or portable bundle root directory.
///
/// Checks the current working directory first, then walks up from the running executable so
/// launching `target/release/manga-ui.exe` from File Explorer finds `models/runtime` and `artifacts/`.
#[must_use]
pub fn resolve_project_root() -> PathBuf {
    let has_bundle = |dir: &Path| {
        dir.join("models").join("runtime").is_dir()
            || dir.join("models").join("Hy-MT3-1.8B-Q8_0.gguf").is_file()
    };
    if let Ok(cwd) = std::env::current_dir()
        && has_bundle(&cwd)
    {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            if has_bundle(ancestor) {
                return ancestor.to_path_buf();
            }
        }
        if let Some(dir) = exe.parent() {
            return dir.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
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
    /// Returns `true` when this bubble only holds symbols/hearts, empty OCR, or pure vocal interjections
    /// that should remain untouched in the original manga artwork.
    #[must_use]
    pub fn should_preserve_original(&self) -> bool {
        is_non_dialogue_text(&self.source_ja)
    }
}

/// Classifies OCR text that has no semantic dialogue to translate (hearts, punctuation, or pure interjections).
#[must_use]
pub fn is_non_dialogue_text(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.chars().any(is_kanji_char) {
        return false;
    }

    let mut kana_norm = String::new();
    let mut had_katakana = false;
    let mut latin_count = 0usize;
    let mut digit_count = 0usize;

    for ch in trimmed.chars() {
        if ('\u{30A1}'..='\u{30F6}').contains(&ch) {
            had_katakana = true;
        }
        if let Some(hira) = normalize_kana_to_hiragana(ch) {
            kana_norm.push(hira);
        } else if ch.is_ascii_alphabetic() {
            latin_count += 1;
        } else if ch.is_ascii_digit() {
            digit_count += 1;
        }
    }

    if kana_norm.is_empty() {
        return latin_count <= 1 && digit_count == 0;
    }
    if latin_count > 0 || digit_count > 0 {
        return false;
    }

    is_pure_interjection_kana(&kana_norm, had_katakana)
}

fn is_kanji_char(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

fn normalize_kana_to_hiragana(ch: char) -> Option<char> {
    if ('\u{3041}'..='\u{3096}').contains(&ch) {
        Some(ch)
    } else if ('\u{30A1}'..='\u{30F6}').contains(&ch) {
        char::from_u32(ch as u32 - 0x60)
    } else {
        None
    }
}

fn is_pure_interjection_kana(kana: &str, had_katakana: bool) -> bool {
    let char_count = kana.chars().count();
    if char_count <= 1 {
        return true;
    }
    if had_katakana && char_count <= 3 {
        let mut iter = kana.chars();
        if let Some(first) = iter.next()
            && iter.all(|c| c == first)
        {
            return true;
        }
    }

    let has_small_vowel_or_sokuon = kana
        .chars()
        .any(|c| matches!(c, 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゃ' | 'ゅ' | 'ょ' | 'っ'));
    let folded = collapse_kana_runs(kana);
    let stem = folded.trim_end_matches('っ');

    matches!(
        stem,
        "あ" | "う"
            | "お"
            | "ん"
            | "あは"
            | "あはは"
            | "あん"
            | "ああん"
            | "あはん"
            | "んあ"
            | "んん"
            | "んふ"
            | "んふふ"
            | "はあ"
            | "はあはあ"
            | "ひい"
            | "ふう"
            | "ふうふう"
            | "へえ"
            | "ほう"
            | "くう"
            | "ぐう"
            | "きゃ"
            | "ぎゃ"
            | "わあ"
            | "うわ"
            | "うわあ"
            | "まあ"
            | "ぜえ"
            | "ぜえぜえ"
    ) || (has_small_vowel_or_sokuon
        && matches!(
            stem,
            "あ" | "い" | "う" | "え" | "お" | "ん" | "は" | "ひ" | "ふ" | "ふふ" | "へ" | "ほ" | "く" | "ぐ" | "ち" | "わ"
        ))
}

fn collapse_kana_runs(kana: &str) -> String {
    let mut out = String::with_capacity(kana.len());
    let mut prev: Option<char> = None;
    for raw in kana.chars() {
        let ch = match raw {
            'ぁ' => 'あ',
            'ぃ' => 'い',
            'ぅ' => 'う',
            'ぇ' => 'え',
            'ぉ' => 'お',
            other => other,
        };
        let collapsible = matches!(ch, 'あ' | 'い' | 'う' | 'え' | 'お' | 'ん');
        if collapsible && prev == Some(ch) {
            continue;
        }
        out.push(ch);
        prev = Some(ch);
    }
    out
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

impl Default for TranslationBackend {
    fn default() -> Self {
        Self::LocalHyMt3 {
            server_url: "http://127.0.0.1:8089/v1".to_string(),
            model_path: resolve_project_root()
                .join("models")
                .join("Hy-MT3-1.8B-Q8_0.gguf"),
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
    0.15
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
            models_dir: root.join("models"),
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
