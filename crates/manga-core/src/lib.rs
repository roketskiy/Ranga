//! Core domain model, project persistence, and ZIP/CBZ archive I/O for Ranga.

#![forbid(unsafe_code)]

pub mod archive;
pub mod error;
mod export_image;
pub mod model;
pub mod settings;

pub use archive::ArchiveFormat;
pub use archive::ImportProgress;
pub use archive::export_pages;
pub use archive::export_pages_with_progress;
pub use archive::export_pages_with_quality;
pub use archive::import_source;
pub use archive::import_source_with_progress;
pub use archive::natural_cmp;
pub use archive::sanitize_filename_component;
pub use error::CoreError;
pub use export_image::ExportQuality;
pub use model::BubbleKind;
pub use model::BubbleRegion;
pub use model::DEFAULT_TRANSLATION_MODEL_FILENAME;
pub use model::GlossaryEntry;
pub use model::InpaintMode;
pub use model::PageDocument;
pub use model::PageStage;
pub use model::PipelineConfig;
pub use model::Point;
pub use model::ProjectState;
pub use model::Rect;
pub use model::TextLine;
pub use model::TextOrientation;
pub use model::TranslationBackend;
pub use model::is_non_dialogue_text;
pub use model::resolve_default_models_dir;
pub use model::resolve_path_from_root;
pub use model::resolve_project_root;
pub use model::strip_urls;
pub use settings::AccelerationChoice;
pub use settings::AppSettings;
pub use settings::EngineChoice;
pub use settings::HfMirrorChoice;
pub use settings::resolve_user_settings_path;
