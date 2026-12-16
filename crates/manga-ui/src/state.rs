//! State model, background pipeline bridge, and image preview cache for the Rune workbench.

use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use manga_core::AccelerationChoice;
use manga_core::AppSettings;
use manga_core::ArchiveFormat;
use manga_core::BubbleKind;
use manga_core::EngineChoice;
use manga_core::ExportQuality;
use manga_core::HfMirrorChoice;
use manga_core::PageDocument;
use manga_core::PageStage;
use manga_core::PipelineConfig;
use manga_core::ProjectState;
use manga_core::TextOrientation;
use manga_core::TranslationBackend;
use manga_install::InstallReceipt;
use manga_install::StagedUpdate;
use manga_install::UpdateRelease;
use manga_vision::deps::DepItemStatus;
use manga_vision::deps::DepProgressEvent;
use manga_vision::deps::DependencyReport;
use manga_vision::deps::HfSourcePolicy;
use manga_vision::deps::RuntimeFlavor;
use rune::AppHandle;
use rune::Pixels;
use rune::TextEdit;
use rune::Tx;
use rune_kit::ToastEffect;
use rune_kit::ToastEvent;
use rune_kit::ToastStack;
use rune_kit::shell::PaneState;

const SETTINGS_TOAST_KEY: &str = "settings-change";
const SETTINGS_TOAST_SECS: f64 = 2.0;

type RgbaBuffer = (u32, u32, Vec<u8>);

/// Which visual layer the center canvas displays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreviewMode {
    #[default]
    BestResult,
    Final,
    Inpainted,
    Overlay,
    Original,
    SplitCompare,
}

impl PreviewMode {
    pub const ALL: [Self; 6] = [
        Self::BestResult,
        Self::Final,
        Self::Inpainted,
        Self::Overlay,
        Self::Original,
        Self::SplitCompare,
    ];

    /// Human-readable Chinese label for the preview selector.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::BestResult => "实时",
            Self::Final => "译图",
            Self::Inpainted => "去字",
            Self::Overlay => "定位",
            Self::Original => "原图",
            Self::SplitCompare => "对比",
        }
    }
}

/// Which translation engine tab is active (strictly dual-mode, no hybrid).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineKind {
    #[default]
    LocalHyMt3,
    RemoteOpenAi,
}

/// In-app startup update state machine (`Portable` skips self-replacement).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum AppUpdateState {
    #[default]
    Portable,
    Idle,
    Available(UpdateRelease),
    Downloading {
        version: String,
        progress: f32,
        detail: String,
    },
    Staged(StagedUpdate),
    Failed(String),
}

/// Which category the independent settings screen displays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SettingsCategory {
    #[default]
    Engine,
    Thresholds,
    General,
}

impl SettingsCategory {
    pub const ALL: [Self; 3] = [Self::Engine, Self::Thresholds, Self::General];

    /// Human-readable Chinese label for the settings navigation.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Engine => "翻译引擎",
            Self::Thresholds => "阈值参数",
            Self::General => "常规",
        }
    }
}

/// Identifies a single user-configurable setting for change descriptions and undo grouping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingField {
    EngineKind,
    LocalModelPath,
    RemoteBaseUrl,
    RemoteApiKey,
    RemoteModel,
    ProxyUrl,
    BubbleThresh,
    TextThresh,
    FontScale,
    AutoCleanIntermediates,
    ExportQuality,
    SetupFlavor,
    SetupHfPolicy,
    SetupIncludeTranslation,
}

impl SettingField {
    /// Human-readable Chinese setting name shown in toast notifications.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::EngineKind => "翻译引擎",
            Self::LocalModelPath => "GGUF 模型路径",
            Self::RemoteBaseUrl => "Base URL",
            Self::RemoteApiKey => "API Key",
            Self::RemoteModel => "模型",
            Self::ProxyUrl => "代理地址",
            Self::BubbleThresh => "气泡阈值",
            Self::TextThresh => "文字阈值",
            Self::FontScale => "字号倍率",
            Self::AutoCleanIntermediates => "自动清理中间产物",
            Self::ExportQuality => "导出画质",
            Self::SetupFlavor => "加速方案",
            Self::SetupHfPolicy => "HuggingFace 下载源",
            Self::SetupIncludeTranslation => "下载本地翻译模型",
        }
    }
}

/// Complete snapshot of UI setting inputs and persisted values used for undo restoration.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingsSnapshot {
    pub engine_kind: EngineKind,
    pub local_model_path: String,
    pub remote_base_url: String,
    pub remote_api_key: String,
    pub remote_model: String,
    pub proxy_url: String,
    pub bubble_thresh_text: String,
    pub text_thresh_text: String,
    pub font_scale_text: String,
    pub bubble_score_thresh: f32,
    pub text_det_thresh: f32,
    pub default_font_scale: f32,
    pub auto_clean_intermediates: bool,
    pub export_quality: ExportQuality,
    pub setup_flavor: RuntimeFlavor,
    pub setup_hf_policy: HfSourcePolicy,
    pub setup_include_translation: bool,
}

/// Visual tone for settings toast notifications.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsToastKind {
    Saved,
    InvalidInput,
    SaveError,
    Undone,
}

/// Payload carried by each toast in `WorkbenchState::settings_toast`.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingsToastPayload {
    pub kind: SettingsToastKind,
    pub title: String,
    pub description: String,
    pub field: SettingField,
    pub undo_snapshot: Option<SettingsSnapshot>,
}

/// Editable fields for the currently selected page's bubbles.
#[derive(Clone, Default)]
pub struct BubbleEditEntry {
    pub bubble_id: usize,
    pub edit_zh: TextEdit,
}

/// Which single stage was selected for isolated testing on the active page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SingleStage {
    Bubbles,
    TextLoc,
    Ocr,
    Inpaint,
    Translate,
    Typeset,
}

impl SingleStage {
    pub const ALL: [Self; 6] = [
        Self::Bubbles,
        Self::TextLoc,
        Self::Ocr,
        Self::Inpaint,
        Self::Translate,
        Self::Typeset,
    ];

    /// Human-readable Chinese label for the single-stage selector.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Bubbles => "1. 气泡识别",
            Self::TextLoc => "2. 文字定位",
            Self::Ocr => "3. 漫画 OCR",
            Self::Inpaint => "4. 去字修补",
            Self::Translate => "5. 翻译",
            Self::Typeset => "6. 嵌字渲染",
        }
    }
}

/// Per-page wall time of each pipeline stage, recorded from progress events.
#[derive(Clone, Debug)]
pub struct PageTiming {
    pub page_index: usize,
    pub name: String,
    /// Indexed in `SingleStage::ALL` order; `None` until that stage completes.
    pub stages: [Option<Duration>; 6],
}

/// Tracks end-to-end automated pipeline execution duration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PipelineTimer {
    #[default]
    Idle,
    Running {
        started_at: Instant,
    },
    Finished {
        elapsed: Duration,
    },
}

impl PipelineTimer {
    /// Starts or restarts the timer from now.
    pub fn start(&mut self) {
        *self = Self::Running {
            started_at: Instant::now(),
        };
    }

    /// Stops a running timer and returns its elapsed duration, or preserves an already finished duration.
    pub fn finish(&mut self) -> Option<Duration> {
        match *self {
            Self::Idle => None,
            Self::Running { started_at } => {
                let elapsed = started_at.elapsed();
                *self = Self::Finished { elapsed };
                Some(elapsed)
            }
            Self::Finished { elapsed } => Some(elapsed),
        }
    }

    /// Resets the timer back to idle.
    pub fn reset(&mut self) {
        *self = Self::Idle;
    }

    /// Returns a formatted Chinese duration label when running or finished.
    #[must_use]
    pub fn formatted_label(&self) -> Option<String> {
        match *self {
            Self::Idle => None,
            Self::Running { started_at } => Some(format!(
                "用时 {}",
                format_elapsed_whole(started_at.elapsed())
            )),
            Self::Finished { elapsed } => Some(format!("用时 {}", format_elapsed_precise(elapsed))),
        }
    }
}

/// Complete Rune application state for the manga translation workbench.
pub struct WorkbenchState {
    pub handle: Option<AppHandle<WorkbenchState>>,
    pub project: ProjectState,
    pub selected_page: usize,
    pub selected_bubble: usize,
    pub preview_mode: PreviewMode,
    pub preview_menu_open: bool,
    pub stage_menu_open: bool,
    pub compact_toolbar: bool,
    pub auto_follow: bool,
    pub running: bool,
    pub retranslating: bool,
    pub importing: bool,
    pub exporting: bool,
    pub transfer_loaded: usize,
    pub transfer_total: usize,
    pub transfer_target_name: String,
    pub transfer_current_item: String,
    pub cancel_flag: Arc<AtomicBool>,
    pub pipeline_timer: PipelineTimer,
    pub status_line: String,
    pub current_stage_label: String,
    pub drop_hover: bool,

    // Streaming GPU textures refreshed directly from background pipeline or page selection.
    pub original_pixels: Pixels,
    pub stage_pixels: Pixels,

    // Translation engine & stage tuning UI inputs.
    pub engine_kind: EngineKind,
    pub remote_base_url: TextEdit,
    pub remote_api_key: TextEdit,
    pub remote_model: TextEdit,
    pub local_model_path: TextEdit,
    pub proxy_url: TextEdit,
    pub bubble_thresh_input: TextEdit,
    pub text_thresh_input: TextEdit,
    pub font_scale_input: TextEdit,
    pub bubble_thresh_invalid: bool,
    pub text_thresh_invalid: bool,
    pub font_scale_invalid: bool,
    pub settings_path: PathBuf,
    pub last_persisted_settings: SettingsSnapshot,
    pub settings_toast: ToastStack<SettingsToastPayload>,

    // Per-bubble editable Chinese translation buffers for `selected_page`.
    pub bubble_edits: Vec<BubbleEditEntry>,
    pub scratch_edit: TextEdit,

    // OpenCode Rune shell pane states.
    pub sidebar_pane: PaneState,
    pub inspector_pane: PaneState,
    pub settings_open: bool,
    pub settings_category: SettingsCategory,
    pub settings_menu_open: bool,
    pub export_quality: ExportQuality,
    pub timing_panel_open: bool,
    pub page_timings: Vec<PageTiming>,
    pub auto_clean_intermediates: bool,
    pub demo_mode: bool,
    pub exiting: Arc<AtomicBool>,

    // Dependency self-check and centered welcome/download screen state.
    pub setup_open: bool,
    pub setup_flavor: RuntimeFlavor,
    pub setup_hf_policy: HfSourcePolicy,
    pub setup_include_translation: bool,
    pub setup_flavor_menu_open: bool,
    pub setup_hf_menu_open: bool,
    pub setup_downloading: bool,
    pub setup_cancel: Arc<AtomicBool>,
    pub setup_report: DependencyReport,
    pub setup_status: String,
    pub setup_error: Option<String>,

    // Startup-only atomic self-update state (never polled during runtime).
    pub install_receipt: Option<InstallReceipt>,
    pub app_update: AppUpdateState,
}

impl Default for WorkbenchState {
    fn default() -> Self {
        Self::new(None)
    }
}

impl Drop for WorkbenchState {
    fn drop(&mut self) {
        if self.handle.is_some() {
            self.cleanup_on_exit();
        }
    }
}

impl WorkbenchState {
    /// Creates an initial workbench state wired to an optional `AppHandle`.
    #[must_use]
    pub fn new(handle: Option<AppHandle<WorkbenchState>>) -> Self {
        let settings_path = manga_core::resolve_user_settings_path();
        let mut settings_load_error: Option<String> = None;
        let loaded_settings = if handle.is_some() {
            match AppSettings::load_from_file(&settings_path) {
                Ok(Some(saved)) => saved,
                Ok(None) => AppSettings::default(),
                Err(err) => {
                    settings_load_error = Some(err.to_string());
                    AppSettings::default()
                }
            }
        } else {
            AppSettings::default()
        };

        let mut config = PipelineConfig::default();
        let auto_clean = loaded_settings.auto_clean_intermediates;
        config.auto_clean_intermediates = auto_clean;
        config.proxy_url = loaded_settings.proxy_url.clone();
        config.bubble_score_thresh = loaded_settings.bubble_score_thresh;
        config.text_det_thresh = loaded_settings.text_det_thresh;
        config.default_font_scale = loaded_settings.default_font_scale;

        let engine_kind = match loaded_settings.engine {
            EngineChoice::LocalHyMt3 => EngineKind::LocalHyMt3,
            EngineChoice::RemoteOpenAi => EngineKind::RemoteOpenAi,
        };
        let local_model = if loaded_settings.local_model_path.trim().is_empty() {
            format!(
                "models/{}",
                manga_vision::deps::translation_model_rel_path()
            )
        } else {
            loaded_settings.local_model_path.clone()
        };
        let remote_api_key_str = if loaded_settings.remote_api_key.is_empty() {
            std::env::var("RANGA_OPENAI_API_KEY").unwrap_or_default()
        } else {
            loaded_settings.remote_api_key.clone()
        };
        config.backend = match engine_kind {
            EngineKind::LocalHyMt3 => TranslationBackend::LocalHyMt3 {
                server_url: "http://127.0.0.1:8089/v1".to_string(),
                model_path: manga_core::resolve_path_from_root(Path::new(local_model.trim())),
                llama_server_path: None,
                temperature: 0.7,
                top_p: 0.6,
                top_k: 20,
                repetition_penalty: 1.05,
            },
            EngineKind::RemoteOpenAi => TranslationBackend::RemoteOpenAi {
                base_url: loaded_settings.remote_base_url.trim().to_string(),
                api_key: remote_api_key_str.trim().to_string(),
                model: loaded_settings.remote_model.trim().to_string(),
                temperature: 0.7,
            },
        };

        let proxy_text = config.proxy_url.clone().unwrap_or_default();
        let bubble_thresh_str = format_setting_float(config.bubble_score_thresh);
        let text_thresh_str = format_setting_float(config.text_det_thresh);
        let font_scale_str = format_setting_float(config.default_font_scale);

        let setup_include_translation =
            loaded_settings
                .setup_include_translation
                .unwrap_or_else(|| {
                    manga_vision::deps::should_default_include_translation(&config.models_dir)
                });
        let preferred_flavor = loaded_settings.setup_flavor.map(acceleration_to_flavor);
        let setup_report = manga_vision::deps::inspect_dependencies(
            &config.models_dir,
            preferred_flavor,
            setup_include_translation,
        );
        let setup_flavor = preferred_flavor.unwrap_or(setup_report.recommended_flavor);
        let setup_hf_policy = mirror_to_hf_policy(loaded_settings.setup_hf_policy);
        let setup_open = manga_vision::deps::needs_initial_setup(&config.models_dir);
        let setup_status = if setup_open {
            "检测到运行所需依赖缺失或需更新，请一键补全到程序同级 models 目录".to_string()
        } else {
            "所有核心运行依赖已就绪".to_string()
        };
        if handle.is_some() {
            crate::log::append_log(
                &config.work_dir,
                "INFO",
                "APP_START",
                &format!(
                    "workbench initialized (auto_clean_intermediates={auto_clean}, setup_open={setup_open}, settings_path={})",
                    settings_path.display()
                ),
            );
            if let Some(err) = &settings_load_error {
                crate::log::append_log(
                    &config.work_dir,
                    "WARN",
                    "SETTINGS_LOAD",
                    &format!(
                        "failed to parse {}, using defaults: {err}",
                        settings_path.display()
                    ),
                );
            }
        }

        let install_receipt =
            manga_install::current_exe_dir().and_then(|dir| manga_install::read_receipt(&dir));
        let app_update = if install_receipt.is_some() {
            AppUpdateState::Idle
        } else {
            AppUpdateState::Portable
        };

        if let (Some(h), Some(receipt)) = (&handle, &install_receipt)
            && manga_install::configured_update_feed().is_some()
        {
            let h_upd = h.clone();
            let current_ver = receipt.version.clone();
            let proxy = config.proxy_url.clone();
            std::thread::spawn(move || {
                if let Ok(Some(release)) =
                    manga_install::check_once_for_update(&current_ver, proxy.as_deref())
                {
                    h_upd.update(move |state, tx| {
                        state.app_update = AppUpdateState::Available(release);
                        tx.instant();
                    });
                }
            });
        }

        let initial_snapshot = SettingsSnapshot {
            engine_kind,
            local_model_path: local_model.clone(),
            remote_base_url: loaded_settings.remote_base_url.clone(),
            remote_api_key: remote_api_key_str.clone(),
            remote_model: loaded_settings.remote_model.clone(),
            proxy_url: proxy_text.clone(),
            bubble_thresh_text: bubble_thresh_str.clone(),
            text_thresh_text: text_thresh_str.clone(),
            font_scale_text: font_scale_str.clone(),
            bubble_score_thresh: config.bubble_score_thresh,
            text_det_thresh: config.text_det_thresh,
            default_font_scale: config.default_font_scale,
            auto_clean_intermediates: auto_clean,
            export_quality: loaded_settings.export_quality,
            setup_flavor,
            setup_hf_policy,
            setup_include_translation,
        };

        Self {
            handle,
            project: ProjectState {
                title: "未命名漫画工程".to_string(),
                input_path: None,
                pages: Vec::new(),
                config,
            },
            selected_page: 0,
            selected_bubble: 0,
            preview_mode: PreviewMode::BestResult,
            preview_menu_open: false,
            stage_menu_open: false,
            compact_toolbar: false,
            auto_follow: true,
            running: false,
            retranslating: false,
            importing: false,
            exporting: false,
            transfer_loaded: 0,
            transfer_total: 0,
            transfer_target_name: String::new(),
            transfer_current_item: String::new(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            pipeline_timer: PipelineTimer::Idle,
            status_line: "拖入 .cbz / .zip / 图片或文件夹，点击“开始全自动翻译”即可流水线处理"
                .to_string(),
            current_stage_label: "待命".to_string(),
            drop_hover: false,
            original_pixels: Pixels::new(),
            stage_pixels: Pixels::new(),
            engine_kind,
            remote_base_url: TextEdit::new(loaded_settings.remote_base_url),
            remote_api_key: TextEdit::new(remote_api_key_str),
            remote_model: TextEdit::new(loaded_settings.remote_model),
            local_model_path: TextEdit::new(local_model),
            proxy_url: TextEdit::new(proxy_text),
            bubble_thresh_input: TextEdit::new(bubble_thresh_str),
            text_thresh_input: TextEdit::new(text_thresh_str),
            font_scale_input: TextEdit::new(font_scale_str),
            bubble_thresh_invalid: false,
            text_thresh_invalid: false,
            font_scale_invalid: false,
            settings_path,
            last_persisted_settings: initial_snapshot,
            settings_toast: ToastStack::default(),
            bubble_edits: Vec::new(),
            scratch_edit: TextEdit::default(),
            sidebar_pane: PaneState::new(268.0).range(210.0, 380.0),
            inspector_pane: PaneState::new(340.0).range(280.0, 480.0),
            settings_open: false,
            settings_category: SettingsCategory::default(),
            settings_menu_open: false,
            export_quality: loaded_settings.export_quality,
            timing_panel_open: false,
            page_timings: Vec::new(),
            auto_clean_intermediates: auto_clean,
            demo_mode: false,
            exiting: Arc::new(AtomicBool::new(false)),
            setup_open,
            setup_flavor,
            setup_hf_policy,
            setup_include_translation,
            setup_flavor_menu_open: false,
            setup_hf_menu_open: false,
            setup_downloading: false,
            setup_cancel: Arc::new(AtomicBool::new(false)),
            setup_report,
            setup_status,
            setup_error: None,
            install_receipt,
            app_update,
        }
    }

    /// Advances toast timers on each frame/wake tick; returns true when the view needs a rebuild.
    pub fn poll(&mut self, clock: f64, tx: &mut Tx) -> bool {
        let effects = self.settings_toast.step(ToastEvent::Tick { now: clock });
        let mut changed = false;
        for effect in effects {
            match effect {
                ToastEffect::Closed(_) => changed = true,
                ToastEffect::WakeAt(due) => tx.wake_at(due),
                ToastEffect::Pulse(_) => {}
            }
        }
        changed
    }

    /// Returns whether any pipeline, translation, import, or export task is currently active.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.running
            || self.retranslating
            || self.importing
            || self.exporting
            || self.setup_downloading
    }

    /// Returns the normalized progress fraction (`0.0..=1.0`) for an active import or export.
    #[must_use]
    pub fn transfer_progress(&self) -> Option<f32> {
        if self.transfer_total == 0 {
            None
        } else {
            Some((self.transfer_loaded as f32 / self.transfer_total as f32).clamp(0.0, 1.0))
        }
    }

    /// Returns a filesystem-safe default archive filename for the current project.
    #[must_use]
    pub fn default_export_filename(&self) -> String {
        format!(
            "{}_zh.cbz",
            manga_core::sanitize_filename_component(&self.project.title)
        )
    }

    /// Ensures archive exports always target `.cbz` or `.zip` even if the dialog omitted an extension.
    #[must_use]
    pub fn normalize_archive_export_path(path: &Path) -> (PathBuf, ArchiveFormat) {
        match ArchiveFormat::from_output_path(path) {
            ArchiveFormat::Cbz => (path.to_path_buf(), ArchiveFormat::Cbz),
            ArchiveFormat::Zip => (path.to_path_buf(), ArchiveFormat::Zip),
            ArchiveFormat::Folder => {
                let mut os = path.as_os_str().to_os_string();
                os.push(".cbz");
                (PathBuf::from(os), ArchiveFormat::Cbz)
            }
        }
    }

    /// Populates a realistic showcase state (used for `--snap` headless UI verification).
    pub fn load_demo_scene(&mut self) {
        self.demo_mode = true;
        self.setup_open = false;
        let root = manga_core::resolve_project_root();
        let work_dir = root.join("artifacts").join("e2e-work");
        let project_json = work_dir.join("project.json");
        if project_json.is_file()
            && let Ok(loaded) = ProjectState::load_from_file(&project_json)
        {
            self.project = loaded;
            self.selected_page = 0;
            self.selected_bubble = 0;
            self.status_line = format!(
                "已载入示例工程：{}（{} 页）",
                self.project.title,
                self.project.pages.len()
            );
            self.current_stage_label = "嵌字已完成".to_string();
            self.sync_bubble_edits();
            self.refresh_active_previews();
            return;
        }
        let sample_cbz = root
            .join("artifacts")
            .join("fixtures")
            .join("sample_manga.cbz");
        if sample_cbz.is_file() {
            self.import_input_path_sync(&sample_cbz);
        }
    }

    /// Imports one or multiple dropped/picked paths (`.cbz`, `.zip`, folder, or multiple images).
    pub fn import_dropped_paths(&mut self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        if paths.len() == 1 {
            self.import_input_path(&paths[0]);
            return;
        }
        if self.is_busy() {
            self.status_line = "当前有任务正在运行，请先等待完成后再导入".to_string();
            return;
        }

        let target_name = format!("{} 个文件", paths.len());
        let Some(handle) = self.handle.clone() else {
            self.import_dropped_paths_sync(paths);
            return;
        };

        let work_source = self.project.config.work_dir.join("source");
        let paths_owned = paths.to_vec();
        self.begin_import_state(target_name.clone(), "正在批量载入漫画");

        std::thread::spawn(move || {
            let res = (|| -> Result<(Vec<PageDocument>, Option<RgbaBuffer>), String> {
                if work_source.exists() {
                    std::fs::remove_dir_all(&work_source)
                        .map_err(|err| format!("清理工作区失败：{err}"))?;
                }
                std::fs::create_dir_all(&work_source)
                    .map_err(|err| format!("创建工作区失败：{err}"))?;

                let total_batches = paths_owned.len();
                let mut all_pages = Vec::new();
                let mut last_push = std::time::Instant::now()
                    .checked_sub(std::time::Duration::from_secs(1))
                    .unwrap_or_else(std::time::Instant::now);

                for (i, path) in paths_owned.iter().enumerate() {
                    let sub = work_source.join(format!("batch_{i:03}"));
                    let item_name = path.file_name().map_or_else(
                        || path.display().to_string(),
                        |n| n.to_string_lossy().into_owned(),
                    );
                    if last_push.elapsed() >= std::time::Duration::from_millis(80)
                        || i + 1 == total_batches
                    {
                        last_push = std::time::Instant::now();
                        let h = handle.clone();
                        let item_label = item_name.clone();
                        h.update(move |state, tx| {
                            state.transfer_loaded = i + 1;
                            state.transfer_total = total_batches;
                            state.transfer_current_item = item_label.clone();
                            state.status_line = format!(
                                "正在批量载入（{}/{}）：{item_label}…",
                                i + 1,
                                total_batches
                            );
                            tx.instant();
                        });
                    }
                    if let Ok(mut pages) = manga_core::import_source(path, &sub) {
                        all_pages.append(&mut pages);
                    }
                }
                if all_pages.is_empty() {
                    return Err("拖入的文件中未找到支持的漫画或压缩包".to_string());
                }
                all_pages.sort_by(|a, b| manga_core::natural_cmp(&a.name, &b.name));
                for (idx, p) in all_pages.iter_mut().enumerate() {
                    p.index = idx;
                }
                let first_rgba = all_pages
                    .first()
                    .and_then(|p| read_rgba_off_thread(&p.source_image_path));
                Ok((all_pages, first_rgba))
            })();

            handle.update(move |state, tx| {
                match res {
                    Ok((pages, first_rgba)) => {
                        state.finish_import_success(
                            "批量漫画工程".to_string(),
                            paths_owned[0].clone(),
                            pages,
                            first_rgba,
                            None,
                        );
                    }
                    Err(msg) => {
                        state.finish_import_error(msg);
                    }
                }
                tx.instant();
            });
        });
    }

    /// Imports a `.cbz`, `.zip`, folder, or single image into the workbench.
    pub fn import_input_path(&mut self, path: &Path) {
        if self.is_busy() {
            self.status_line = "当前有任务正在运行，请先停止再导入新漫画".to_string();
            return;
        }
        let Some(handle) = self.handle.clone() else {
            self.import_input_path_sync(path);
            return;
        };

        let target_name = path.file_name().map_or_else(
            || path.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        let verb = import_action_verb(path);
        self.begin_import_state(target_name.clone(), verb);

        let input_path = path.to_path_buf();
        let work_source = self.project.config.work_dir.join("source");

        std::thread::spawn(move || {
            let mut last_push = std::time::Instant::now()
                .checked_sub(std::time::Duration::from_secs(1))
                .unwrap_or_else(std::time::Instant::now);

            let res = manga_core::import_source_with_progress(&input_path, &work_source, |p| {
                let due = p.completed == 1
                    || (p.total > 0 && p.completed == p.total)
                    || last_push.elapsed() >= std::time::Duration::from_millis(80);
                if !due {
                    return;
                }
                last_push = std::time::Instant::now();
                let h = handle.clone();
                let target = target_name.clone();
                h.update(move |state, tx| {
                    state.transfer_loaded = p.completed;
                    state.transfer_total = p.total;
                    state.transfer_current_item = p.current_item.clone();
                    state.status_line = if p.total > 0 {
                        format!("{verb} {target}（{}/{} 页）…", p.completed, p.total)
                    } else {
                        format!("{verb} {target}…")
                    };
                    tx.instant();
                });
            })
            .map(|pages| {
                let first_rgba = pages
                    .first()
                    .and_then(|p| read_rgba_off_thread(&p.source_image_path));
                (pages, first_rgba)
            });

            handle.update(move |state, tx| {
                match res {
                    Ok((pages, first_rgba)) => {
                        let title = input_path.file_stem().map_or_else(
                            || "manga".to_string(),
                            |s| s.to_string_lossy().into_owned(),
                        );
                        let display_path = input_path.display().to_string();
                        state.finish_import_success(
                            title,
                            input_path,
                            pages,
                            first_rgba,
                            Some(display_path),
                        );
                    }
                    Err(err) => {
                        state.finish_import_error(format!("导入失败：{err}"));
                    }
                }
                tx.instant();
            });
        });
    }

    fn begin_import_state(&mut self, target_name: String, verb: &str) {
        self.importing = true;
        self.transfer_loaded = 0;
        self.transfer_total = 0;
        self.transfer_target_name = target_name.clone();
        self.transfer_current_item.clear();
        self.current_stage_label = "正在载入…".to_string();
        self.status_line = format!("{verb}：{target_name}…");
    }

    fn finish_import_success(
        &mut self,
        title: String,
        input_path: PathBuf,
        pages: Vec<PageDocument>,
        first_rgba: Option<RgbaBuffer>,
        display_label: Option<String>,
    ) {
        let count = pages.len();
        self.importing = false;
        self.transfer_loaded = 0;
        self.transfer_total = 0;
        self.transfer_target_name.clear();
        self.transfer_current_item.clear();
        crate::log::append_log(
            &self.project.config.work_dir,
            "INFO",
            "IMPORT_OK",
            &format!(
                "title={title}, pages={count}, source={}",
                input_path.display()
            ),
        );
        if self.clean_if_exiting("post-import") {
            return;
        }
        self.project.title = title;
        self.project.input_path = Some(input_path);
        self.project.pages = pages;
        self.selected_page = 0;
        self.selected_bubble = 0;
        self.preview_mode = PreviewMode::BestResult;
        self.pipeline_timer.reset();
        self.current_stage_label = "已导入".to_string();
        self.status_line = match display_label {
            Some(label) => format!("已导入 {label}（共 {count} 页），点击“开始翻译”"),
            None => format!("已导入 {count} 页漫画，点击“开始翻译”"),
        };
        self.sync_bubble_edits();
        if let Some((w, h, rgba)) = first_rgba {
            self.original_pixels.set(w, h, rgba.clone());
            self.stage_pixels.set(w, h, rgba);
        } else {
            self.refresh_active_previews();
        }
    }

    fn finish_import_error(&mut self, message: String) {
        self.importing = false;
        self.transfer_loaded = 0;
        self.transfer_total = 0;
        self.transfer_target_name.clear();
        self.transfer_current_item.clear();
        self.current_stage_label = "导入失败".to_string();
        self.status_line = message.clone();
        crate::log::append_log(
            &self.project.config.work_dir,
            "ERROR",
            "IMPORT_ERR",
            &message,
        );
    }

    fn import_input_path_sync(&mut self, path: &Path) {
        let work_source = self.project.config.work_dir.join("source");
        match manga_core::import_source(path, &work_source) {
            Ok(pages) => {
                let title = path
                    .file_stem()
                    .map_or_else(|| "manga".to_string(), |s| s.to_string_lossy().into_owned());
                let display_path = path.display().to_string();
                self.finish_import_success(
                    title,
                    path.to_path_buf(),
                    pages,
                    None,
                    Some(display_path),
                );
            }
            Err(err) => {
                self.finish_import_error(format!("导入失败：{err}"));
            }
        }
    }

    fn import_dropped_paths_sync(&mut self, paths: &[PathBuf]) {
        let work_source = self.project.config.work_dir.join("source");
        if work_source.exists()
            && let Err(err) = std::fs::remove_dir_all(&work_source)
        {
            self.status_line = format!("清理工作区失败：{err}");
            return;
        }
        if let Err(err) = std::fs::create_dir_all(&work_source) {
            self.status_line = format!("创建工作区失败：{err}");
            return;
        }
        let mut all_pages = Vec::new();
        for (i, path) in paths.iter().enumerate() {
            let sub = work_source.join(format!("batch_{i:03}"));
            if let Ok(mut pages) = manga_core::import_source(path, &sub) {
                all_pages.append(&mut pages);
            }
        }
        if all_pages.is_empty() {
            self.status_line = "拖入的文件中未找到支持的漫画或压缩包".to_string();
            return;
        }
        all_pages.sort_by(|a, b| manga_core::natural_cmp(&a.name, &b.name));
        for (idx, p) in all_pages.iter_mut().enumerate() {
            p.index = idx;
        }
        self.finish_import_success(
            "批量漫画工程".to_string(),
            paths[0].clone(),
            all_pages,
            None,
            None,
        );
    }

    /// Unloads the current manga and optionally cleans disk intermediates while keeping logs.
    pub fn close_manga(&mut self) {
        if self.is_busy() {
            return;
        }
        let closed_title = self.project.title.clone();
        self.project.title = "未命名漫画工程".to_string();
        self.project.input_path = None;
        self.project.pages.clear();
        self.selected_page = 0;
        self.selected_bubble = 0;
        self.preview_mode = PreviewMode::BestResult;
        self.original_pixels = Pixels::new();
        self.stage_pixels = Pixels::new();
        self.sync_bubble_edits();
        self.scratch_edit = TextEdit::default();
        self.pipeline_timer.reset();
        self.timing_panel_open = false;
        self.page_timings.clear();
        self.current_stage_label = "待命".to_string();

        if self.auto_clean_intermediates && !self.demo_mode {
            let report = crate::log::clean_work_intermediates(
                &self.project.config.work_dir,
                true,
                true,
                true,
            );
            crate::log::append_log(
                &self.project.config.work_dir,
                "INFO",
                "CLOSE_MANGA",
                &format!("closed '{closed_title}', cleanup: {}", report.summary()),
            );
            self.status_line = "已关闭漫画并清理中间产物（仅保留日志）".to_string();
        } else {
            crate::log::append_log(
                &self.project.config.work_dir,
                "INFO",
                "CLOSE_MANGA",
                &format!("closed '{closed_title}' (auto_clean_intermediates=false)"),
            );
            self.status_line = "已关闭漫画，可打开新文件或文件夹".to_string();
        }
    }

    /// Toggles automatic intermediate cleanup, syncs `project.config`, and persists user settings.
    pub fn toggle_auto_clean_intermediates(&mut self, tx: Option<&mut Tx>) {
        self.auto_clean_intermediates = !self.auto_clean_intermediates;
        self.apply_auto_clean_status_log();
        if let Some(tx) = tx {
            self.commit_setting_change(SettingField::AutoCleanIntermediates, tx);
        } else {
            self.apply_engine_settings();
            if let Err(err) = self.persist_settings_if_enabled() {
                self.status_line = format!("保存设置失败：{err}");
            }
        }
    }

    fn apply_auto_clean_status_log(&mut self) {
        self.project.config.auto_clean_intermediates = self.auto_clean_intermediates;
        let label = if self.auto_clean_intermediates {
            "已开启：关闭文件/停止/完成/退出时将自动清理中间产物（仅保留日志）"
        } else {
            "已关闭自动清理：将保留中间产物与工程文件便于调试"
        };
        self.status_line = label.to_string();
        crate::log::append_log(
            &self.project.config.work_dir,
            "INFO",
            "CONFIG",
            &format!("auto_clean_intermediates={}", self.auto_clean_intermediates),
        );
    }

    /// Cleans up temporary intermediates when the desktop window/application exits.
    pub fn cleanup_on_exit(&mut self) {
        if self.exiting.swap(true, Ordering::Relaxed) {
            return;
        }
        self.cancel_flag.store(true, Ordering::Relaxed);
        self.setup_cancel.store(true, Ordering::Relaxed);
        if self.auto_clean_intermediates && !self.demo_mode {
            let report = crate::log::clean_work_intermediates(
                &self.project.config.work_dir,
                true,
                true,
                true,
            );
            crate::log::append_log(
                &self.project.config.work_dir,
                "INFO",
                "APP_EXIT",
                &format!("exiting workbench, cleanup: {}", report.summary()),
            );
        } else {
            crate::log::append_log(
                &self.project.config.work_dir,
                "INFO",
                "APP_EXIT",
                "exiting workbench (cleanup skipped)",
            );
        }
    }

    fn maybe_save_project_json(&self) -> String {
        if self.auto_clean_intermediates || self.demo_mode {
            return String::new();
        }
        let save_path = self.project.config.work_dir.join("project.json");
        match self.project.save_to_file(&save_path) {
            Ok(()) => String::new(),
            Err(err) => format!("（保存工程失败：{err}）"),
        }
    }

    fn clean_if_exiting(&self, origin: &str) -> bool {
        if !self.exiting.load(Ordering::Relaxed) {
            return false;
        }
        if self.auto_clean_intermediates && !self.demo_mode {
            let report = crate::log::clean_work_intermediates(
                &self.project.config.work_dir,
                true,
                true,
                true,
            );
            crate::log::append_log(
                &self.project.config.work_dir,
                "INFO",
                "CLEANUP",
                &format!("{origin} exit cleanup: {}", report.summary()),
            );
        }
        true
    }

    fn reset_pages_after_cancel(&mut self) {
        for page in &mut self.project.pages {
            page.stage = PageStage::Pending;
            page.bubbles.clear();
            page.masks_dir = None;
            page.overlay_image_path = None;
            page.inpainted_image_path = None;
            page.rendered_image_path = None;
        }
        self.selected_bubble = 0;
        self.preview_mode = PreviewMode::BestResult;
        self.sync_bubble_edits();
        self.refresh_active_previews();
    }

    /// Starts the automated 6-stage pipeline on a background thread with live UI updates.
    pub fn start_auto_pipeline(&mut self) {
        if self.is_busy() {
            return;
        }
        if self.project.pages.is_empty() {
            self.status_line = "请先导入 .cbz / .zip / 文件夹或漫画图片".to_string();
            return;
        }
        self.apply_engine_settings();
        self.running = true;
        self.cancel_flag = Arc::new(AtomicBool::new(false));
        self.current_stage_label = "正在初始化模型…".to_string();
        self.status_line = "全自动流水线启动中…".to_string();
        crate::log::append_log(
            &self.project.config.work_dir,
            "INFO",
            "PIPELINE_START",
            &format!(
                "title={}, pages={}, auto_clean={}",
                self.project.title,
                self.project.pages.len(),
                self.auto_clean_intermediates
            ),
        );

        let project_clone = self.project.clone();
        let cancel = self.cancel_flag.clone();
        let Some(handle) = self.handle.clone() else {
            self.running = false;
            self.status_line = "无法启动后台任务（无窗口句柄）".to_string();
            return;
        };

        self.pipeline_timer.start();
        self.page_timings.clear();
        let ticker_stop = Arc::new(AtomicBool::new(false));
        let ticker_stop_thread = ticker_stop.clone();
        let ticker_exit = self.exiting.clone();
        let ticker_handle = handle.clone();
        std::thread::spawn(move || {
            while !ticker_stop_thread.load(Ordering::Relaxed)
                && !ticker_exit.load(Ordering::Relaxed)
            {
                std::thread::sleep(Duration::from_millis(500));
                if ticker_stop_thread.load(Ordering::Relaxed) || ticker_exit.load(Ordering::Relaxed)
                {
                    break;
                }
                ticker_handle.update(|state, tx| {
                    if state.running {
                        tx.instant();
                    }
                });
            }
        });

        let progress_handle = handle.clone();
        let mut last_ui_push = std::time::Instant::now()
            .checked_sub(std::time::Duration::from_secs(1))
            .unwrap_or_else(std::time::Instant::now);
        let mut last_orig_page: Option<usize> = None;
        let mut pending_pages: Vec<(usize, PageDocument, PageStage, Duration)> = Vec::new();
        manga_pipeline::spawn_pipeline(
            project_clone,
            cancel,
            move |ev| {
                let page_idx = ev.page_index;
                let total = ev.total_pages;
                let stage = ev.stage.clone();
                let stage_text = stage.label_zh().to_string();
                let snapshot = ev.page_snapshot;
                let is_important = matches!(stage, PageStage::TypesetDone) && page_idx + 1 == total;
                let due_ui_refresh =
                    is_important || last_ui_push.elapsed() >= std::time::Duration::from_millis(150);

                if !due_ui_refresh {
                    pending_pages.push((page_idx, snapshot, stage.clone(), ev.stage_elapsed));
                    return;
                }

                last_ui_push = std::time::Instant::now();
                let mut batch = std::mem::take(&mut pending_pages);
                batch.push((page_idx, snapshot.clone(), stage.clone(), ev.stage_elapsed));

                let switched_page = last_orig_page != Some(page_idx);
                let orig_rgba = if switched_page {
                    last_orig_page = Some(page_idx);
                    read_rgba_off_thread(&snapshot.source_image_path)
                } else {
                    None
                };
                let preview = ev.preview_rgba.or_else(|| {
                    if switched_page {
                        read_rgba_off_thread(best_preview_path(&snapshot))
                    } else {
                        None
                    }
                });

                let h = progress_handle.clone();
                h.update(move |state, tx| {
                    for (idx, doc, stage_done, elapsed) in batch {
                        state.record_stage_timing(idx, &doc.name, stage_done, elapsed);
                        if let Some(slot) = state.project.pages.get_mut(idx) {
                            *slot = doc;
                        }
                    }
                    state.current_stage_label = stage_text.clone();
                    state.status_line = format!(
                        "自动处理中：第 {}/{} 页 · {}",
                        page_idx + 1,
                        total,
                        stage_text
                    );
                    if state.auto_follow && state.selected_page != page_idx {
                        state.selected_page = page_idx;
                        state.selected_bubble = 0;
                        if let Some((w, h, rgba)) = orig_rgba {
                            state.original_pixels.set(w, h, rgba);
                        }
                    }
                    if state.selected_page == page_idx {
                        state.sync_bubble_edits();
                        if let Some((w, h, rgba)) = preview {
                            state.stage_pixels.set(w, h, rgba);
                        }
                    }
                    tx.instant();
                });
            },
            move |result| {
                ticker_stop.store(true, Ordering::Relaxed);
                let h = handle.clone();
                h.update(move |state, tx| {
                    state.running = false;
                    let elapsed = state.pipeline_timer.finish();
                    if state.clean_if_exiting("post-pipeline") {
                        return;
                    }
                    let elapsed_ms = elapsed.map_or(0, |d| d.as_millis());
                    match result {
                        Ok(mut done_project) => {
                            let clean_note = if state.auto_clean_intermediates && !state.demo_mode {
                                let report = crate::log::clean_pipeline_intermediates(
                                    &done_project.config.work_dir,
                                );
                                for page in &mut done_project.pages {
                                    page.masks_dir = None;
                                    page.overlay_image_path = None;
                                }
                                crate::log::append_log(
                                    &done_project.config.work_dir,
                                    "INFO",
                                    "PIPELINE_DONE",
                                    &format!(
                                        "pages={}, elapsed_ms={elapsed_ms}, cleaned intermediates: {}",
                                        done_project.pages.len(),
                                        report.summary()
                                    ),
                                );
                                String::new()
                            } else {
                                let save_path = done_project.config.work_dir.join("project.json");
                                crate::log::append_log(
                                    &done_project.config.work_dir,
                                    "INFO",
                                    "PIPELINE_DONE",
                                    &format!(
                                        "pages={}, elapsed_ms={elapsed_ms}, kept intermediates",
                                        done_project.pages.len()
                                    ),
                                );
                                match done_project.save_to_file(&save_path) {
                                    Ok(()) => String::new(),
                                    Err(err) => format!("（工程保存失败：{err}）"),
                                }
                            };
                            state.project = done_project;
                            state.current_stage_label = "全部完成".to_string();
                            state.status_line = format!(
                                "全部 {} 页处理完成，可校对气泡并导出 .cbz / .zip{clean_note}",
                                state.project.pages.len()
                            );
                            state.sync_bubble_edits();
                            state.refresh_active_previews();
                        }
                        Err(manga_pipeline::PipelineError::Cancelled) => {
                            state.current_stage_label = "已停止".to_string();
                            if state.auto_clean_intermediates && !state.demo_mode {
                                let report = crate::log::clean_work_intermediates(
                                    &state.project.config.work_dir,
                                    false,
                                    true,
                                    true,
                                );
                                state.reset_pages_after_cancel();
                                crate::log::append_log(
                                    &state.project.config.work_dir,
                                    "INFO",
                                    "PIPELINE_CANCELLED",
                                    &format!(
                                        "elapsed_ms={elapsed_ms}, cleaned stages: {}",
                                        report.summary()
                                    ),
                                );
                                state.status_line =
                                    "流水线已手动停止，已清理本次中间产物".to_string();
                            } else {
                                crate::log::append_log(
                                    &state.project.config.work_dir,
                                    "INFO",
                                    "PIPELINE_CANCELLED",
                                    &format!("elapsed_ms={elapsed_ms}, cancelled (intermediates preserved)"),
                                );
                                state.status_line = "流水线已手动停止".to_string();
                            }
                        }
                        Err(err) => {
                            let err_str = err.to_string();
                            state.current_stage_label = "失败".to_string();
                            crate::log::append_log(
                                &state.project.config.work_dir,
                                "ERROR",
                                "PIPELINE_ERR",
                                &format!("elapsed_ms={elapsed_ms}, {err_str}"),
                            );
                            if state.auto_clean_intermediates && !state.demo_mode {
                                let report = crate::log::clean_work_intermediates(
                                    &state.project.config.work_dir,
                                    false,
                                    true,
                                    true,
                                );
                                state.reset_pages_after_cancel();
                                crate::log::append_log(
                                    &state.project.config.work_dir,
                                    "INFO",
                                    "CLEANUP",
                                    &format!("error cleanup: {}", report.summary()),
                                );
                            }
                            state.status_line = format!("流水线异常：{err_str}");
                        }
                    }
                    tx.instant();
                });
            },
        );
    }

    /// Requests cooperative cancellation of the active pipeline run.
    pub fn stop_pipeline(&mut self) {
        if self.running {
            self.cancel_flag.store(true, Ordering::Relaxed);
            self.setup_cancel.store(true, Ordering::Relaxed);
            self.status_line = "正在停止流水线，当前步骤完成后立即中止…".to_string();
        }
    }

    /// Selects a page from the left queue and updates both original and stage previews.
    pub fn select_page(&mut self, index: usize) {
        if self.importing {
            return;
        }
        if index < self.project.pages.len() {
            self.selected_page = index;
            self.selected_bubble = 0;
            self.sync_bubble_edits();
            self.refresh_active_previews();
        }
    }

    /// Switches preview layer mode and refreshes `stage_pixels`.
    pub fn set_preview_mode(&mut self, mode: PreviewMode) {
        self.preview_mode = mode;
        self.load_stage_for_selected();
    }

    /// Commits edited Chinese text for bubbles on the active page and re-renders immediately.
    pub fn apply_edits_and_rerender(&mut self) {
        if self.is_busy() {
            self.status_line = "当前有任务正在运行，请等待完成后再修改嵌字".to_string();
            return;
        }
        let idx = self.selected_page;
        let Some(page) = self.project.pages.get_mut(idx) else {
            return;
        };
        for entry in &self.bubble_edits {
            if let Some(bubble) = page.bubbles.iter_mut().find(|b| b.id == entry.bubble_id) {
                bubble.translated_zh = entry.edit_zh.text.clone();
            }
        }
        match manga_pipeline::rerender_single_page(page, &self.project.config) {
            Ok((w, h, rgba)) => {
                self.stage_pixels.set(w, h, rgba);
                let save_note = self.maybe_save_project_json();
                self.status_line = format!("已重绘第 {} 页嵌字效果{save_note}", idx + 1);
                crate::log::append_log(
                    &self.project.config.work_dir,
                    "INFO",
                    "RERENDER",
                    &format!("page={}", idx + 1),
                );
            }
            Err(err) => {
                self.status_line = format!("重绘失败：{err}");
                crate::log::append_log(
                    &self.project.config.work_dir,
                    "ERROR",
                    "RERENDER_ERR",
                    &format!("page={}, err={err}", idx + 1),
                );
            }
        }
    }

    /// Toggles vertical vs horizontal typesetting override for one bubble and re-renders.
    pub fn toggle_bubble_orientation(&mut self, bubble_id: usize) {
        if self.is_busy() {
            self.status_line = "当前有任务正在运行，请等待完成后再修改排版".to_string();
            return;
        }
        let idx = self.selected_page;
        if let Some(page) = self.project.pages.get_mut(idx)
            && let Some(bubble) = page.bubbles.iter_mut().find(|b| b.id == bubble_id)
        {
            let next = match bubble.layout_override {
                Some(TextOrientation::Vertical) => TextOrientation::Horizontal,
                Some(TextOrientation::Horizontal) => TextOrientation::Vertical,
                None => match bubble.inferred_orientation() {
                    TextOrientation::Vertical => TextOrientation::Horizontal,
                    TextOrientation::Horizontal => TextOrientation::Vertical,
                },
            };
            bubble.layout_override = Some(next);
        }
        self.apply_edits_and_rerender();
    }

    /// Re-translates only the active page using the currently selected local or remote backend.
    pub fn retranslate_active_page(&mut self) {
        if self.is_busy() {
            self.status_line = "当前已有任务正在运行，请等待完成".to_string();
            return;
        }
        self.apply_engine_settings();
        let idx = self.selected_page;
        let Some(page) = self.project.pages.get(idx).cloned() else {
            return;
        };
        let expected_name = page.name.clone();
        let config = self.project.config.clone();
        let Some(handle) = self.handle.clone() else {
            return;
        };
        self.retranslating = true;
        self.status_line = format!("正在重翻第 {} 页…", idx + 1);
        std::thread::spawn(move || {
            let mut page_work = page;
            let res = manga_pipeline::retranslate_single_page(&mut page_work, &config);
            handle.update(move |state, tx| {
                state.retranslating = false;
                match res {
                    Ok((w, h, rgba)) => {
                        let same_page = state
                            .project
                            .pages
                            .get(idx)
                            .is_some_and(|p| p.name == expected_name);
                        if same_page {
                            if let Some(slot) = state.project.pages.get_mut(idx) {
                                *slot = page_work;
                            }
                            if state.selected_page == idx {
                                state.sync_bubble_edits();
                                state.stage_pixels.set(w, h, rgba);
                            }
                            let save_note = state.maybe_save_project_json();
                            state.status_line =
                                format!("第 {} 页重翻并嵌字完成{save_note}", idx + 1);
                            crate::log::append_log(
                                &state.project.config.work_dir,
                                "INFO",
                                "RETRANSLATE",
                                &format!("page={}", idx + 1),
                            );
                        }
                    }
                    Err(err) => {
                        state.status_line = format!("重翻失败：{err}");
                        crate::log::append_log(
                            &state.project.config.work_dir,
                            "ERROR",
                            "RETRANSLATE_ERR",
                            &format!("page={}, err={err}", idx + 1),
                        );
                    }
                }
                if state.clean_if_exiting("post-retranslate") {
                    return;
                }
                tx.instant();
            });
        });
    }

    /// Exports all translated pages to `.cbz`, `.zip`, or a folder.
    pub fn export_to_path(&mut self, output: &Path, fmt: ArchiveFormat) {
        if self.is_busy() {
            self.status_line = "当前有任务正在运行，请等待完成后再导出".to_string();
            return;
        }
        if self.project.pages.is_empty() {
            self.status_line = "没有可导出的页面".to_string();
            return;
        }

        let quality = self.export_quality;
        let Some(handle) = self.handle.clone() else {
            match manga_core::export_pages_with_quality(
                &self.project.pages,
                output,
                fmt,
                quality,
                |_| {},
            ) {
                Ok(written) => {
                    self.status_line = format!("成功导出 {written} 页到 {}", output.display());
                }
                Err(err) => {
                    self.status_line = format!("导出失败：{err}");
                }
            }
            return;
        };

        let pages = self.project.pages.clone();
        let output_buf = output.to_path_buf();
        let target_name = output.file_name().map_or_else(
            || output.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        let total_pages = pages.len();

        self.exporting = true;
        self.transfer_loaded = 0;
        self.transfer_total = total_pages;
        self.transfer_target_name = target_name.clone();
        self.transfer_current_item.clear();
        self.current_stage_label = "正在导出…".to_string();
        self.status_line = format!("正在导出 {target_name}（共 {total_pages} 页）…");

        std::thread::spawn(move || {
            let mut last_push = std::time::Instant::now()
                .checked_sub(std::time::Duration::from_secs(1))
                .unwrap_or_else(std::time::Instant::now);

            let res =
                manga_core::export_pages_with_quality(&pages, &output_buf, fmt, quality, |p| {
                    let due = p.completed == 1
                        || (p.total > 0 && p.completed == p.total)
                        || last_push.elapsed() >= std::time::Duration::from_millis(80);
                    if !due {
                        return;
                    }
                    last_push = std::time::Instant::now();
                    let h = handle.clone();
                    let target = target_name.clone();
                    h.update(move |state, tx| {
                        state.transfer_loaded = p.completed;
                        state.transfer_total = p.total;
                        state.transfer_current_item = p.current_item.clone();
                        state.status_line =
                            format!("正在导出 {target}（{}/{} 页）…", p.completed, p.total);
                        tx.instant();
                    });
                });

            handle.update(move |state, tx| {
                state.exporting = false;
                state.transfer_loaded = 0;
                state.transfer_total = 0;
                state.transfer_target_name.clear();
                state.transfer_current_item.clear();
                match res {
                    Ok(written) => {
                        state.current_stage_label = "导出完成".to_string();
                        state.status_line =
                            format!("成功导出 {written} 页到 {}", output_buf.display());
                        crate::log::append_log(
                            &state.project.config.work_dir,
                            "INFO",
                            "EXPORT_OK",
                            &format!("pages={written}, path={}", output_buf.display()),
                        );
                    }
                    Err(err) => {
                        state.current_stage_label = "导出失败".to_string();
                        state.status_line = format!("导出失败：{err}");
                        crate::log::append_log(
                            &state.project.config.work_dir,
                            "ERROR",
                            "EXPORT_ERR",
                            &format!("path={}, err={err}", output_buf.display()),
                        );
                    }
                }
                let _ = state.clean_if_exiting("post-export");
                tx.instant();
            });
        });
    }

    /// Runs a single isolated pipeline stage on `selected_page` for interactive testing and tuning.
    pub fn run_single_stage_test(&mut self, stage: SingleStage) {
        if self.is_busy() {
            self.status_line = "当前已有任务正在运行，请等待完成后再测试单步".to_string();
            return;
        }
        self.apply_engine_settings();
        let idx = self.selected_page;
        let Some(page) = self.project.pages.get(idx).cloned() else {
            self.status_line = "请先导入漫画页面再测试单步".to_string();
            return;
        };
        let expected_name = page.name.clone();
        let config = self.project.config.clone();
        let Some(handle) = self.handle.clone() else {
            return;
        };

        self.retranslating = true;
        self.current_stage_label = format!("单步测试：{}", stage.label());
        self.status_line = format!("正在测试第 {} 页 · {}…", idx + 1, stage.label());

        std::thread::spawn(move || {
            type StageOutcome = (Option<(u32, u32, Vec<u8>)>, PreviewMode);
            let mut work = page;
            let outcome: Result<StageOutcome, manga_pipeline::PipelineError> = match stage {
                SingleStage::Bubbles => manga_pipeline::stage_bubbles(&mut work, &config)
                    .map(|px| (Some(px), PreviewMode::Overlay)),
                SingleStage::TextLoc => manga_pipeline::stage_text_loc(&mut work, &config)
                    .map(|px| (Some(px), PreviewMode::Overlay)),
                SingleStage::Ocr => manga_pipeline::stage_ocr(&mut work, &config)
                    .map(|()| (None, PreviewMode::Overlay)),
                SingleStage::Inpaint => manga_pipeline::stage_inpaint(&mut work, &config)
                    .map(|px| (Some(px), PreviewMode::Inpainted)),
                SingleStage::Translate => manga_pipeline::stage_translate(&mut work, &config, None)
                    .map(|_| (None, PreviewMode::BestResult)),
                SingleStage::Typeset => manga_pipeline::stage_typeset(&mut work, &config)
                    .map(|px| (Some(px), PreviewMode::Final)),
            };

            handle.update(move |state, tx| {
                state.retranslating = false;
                match outcome {
                    Ok((maybe_px, target_mode)) => {
                        let same_page = state
                            .project
                            .pages
                            .get(idx)
                            .is_some_and(|p| p.name == expected_name);
                        if same_page {
                            if let Some(slot) = state.project.pages.get_mut(idx) {
                                *slot = work;
                            }
                            if state.selected_page == idx {
                                state.preview_mode = target_mode;
                                state.sync_bubble_edits();
                                if let Some((w, h, rgba)) = maybe_px {
                                    state.stage_pixels.set(w, h, rgba);
                                } else {
                                    state.load_stage_for_selected();
                                }
                            }
                            state.current_stage_label = stage.label().to_string();
                            let save_note = state.maybe_save_project_json();
                            state.status_line =
                                format!("第 {} 页 {} 测试完成{save_note}", idx + 1, stage.label());
                            crate::log::append_log(
                                &state.project.config.work_dir,
                                "INFO",
                                "STAGE_TEST",
                                &format!("page={}, stage={}", idx + 1, stage.label()),
                            );
                        }
                    }
                    Err(err) => {
                        state.current_stage_label = "单步失败".to_string();
                        state.status_line = format!("{} 失败：{err}", stage.label());
                        crate::log::append_log(
                            &state.project.config.work_dir,
                            "ERROR",
                            "STAGE_TEST_ERR",
                            &format!("page={}, stage={}, err={err}", idx + 1, stage.label()),
                        );
                    }
                }
                let _ = state.clean_if_exiting("post-stage-test");
                tx.instant();
            });
        });
    }

    /// Applies UI text inputs into `project.config`.
    pub fn apply_engine_settings(&mut self) {
        self.project.config.auto_clean_intermediates = self.auto_clean_intermediates;
        let proxy = self.proxy_url.text.trim();
        self.project.config.proxy_url = if proxy.is_empty() {
            None
        } else {
            Some(proxy.to_string())
        };
        if let Some(v) = parse_clamped_range(&self.bubble_thresh_input.text, 0.10, 0.95) {
            self.project.config.bubble_score_thresh = v;
            self.bubble_thresh_invalid = false;
        }
        if let Some(v) = parse_clamped_range(&self.text_thresh_input.text, 0.05, 0.90) {
            self.project.config.text_det_thresh = v;
            self.text_thresh_invalid = false;
        }
        if let Some(v) = parse_clamped_range(&self.font_scale_input.text, 0.40, 2.50) {
            self.project.config.default_font_scale = v;
            self.font_scale_invalid = false;
        }
        self.project.config.backend = match self.engine_kind {
            EngineKind::LocalHyMt3 => TranslationBackend::LocalHyMt3 {
                server_url: "http://127.0.0.1:8089/v1".to_string(),
                model_path: manga_core::resolve_path_from_root(Path::new(
                    self.local_model_path.text.trim(),
                )),
                llama_server_path: None,
                temperature: 0.7,
                top_p: 0.6,
                top_k: 20,
                repetition_penalty: 1.05,
            },
            EngineKind::RemoteOpenAi => TranslationBackend::RemoteOpenAi {
                base_url: self.remote_base_url.text.trim().to_string(),
                api_key: self.remote_api_key.text.trim().to_string(),
                model: self.remote_model.text.trim().to_string(),
                temperature: 0.7,
            },
        };
    }

    /// Validates, applies, and persists a UI setting change, showing a 2-second undoable toast.
    pub fn commit_setting_change(&mut self, field: SettingField, tx: &mut Tx) {
        let invalid_hint = self.validate_numeric_field(field);
        if let Some(hint) = invalid_hint {
            let undo_target = self.active_undo_baseline(field);
            self.push_settings_toast(
                SettingsToastPayload {
                    kind: SettingsToastKind::InvalidInput,
                    title: format!("{}格式暂未生效", field.label()),
                    description: hint,
                    field,
                    undo_snapshot: Some(undo_target),
                },
                SETTINGS_TOAST_SECS,
                tx,
            );
            return;
        }

        let undo_target = self.active_undo_baseline(field);
        self.apply_engine_settings();
        let current = self.capture_settings_snapshot();

        if current == undo_target {
            if self.last_persisted_settings != current {
                if let Err(err) = self.persist_settings_if_enabled() {
                    self.push_settings_toast(
                        SettingsToastPayload {
                            kind: SettingsToastKind::SaveError,
                            title: "保存设置失败".to_string(),
                            description: err,
                            field,
                            undo_snapshot: None,
                        },
                        4.0,
                        tx,
                    );
                    return;
                }
                self.last_persisted_settings = current;
            }
            self.dismiss_settings_toast(tx.clock());
            return;
        }

        if let Err(err) = self.persist_settings_if_enabled() {
            self.push_settings_toast(
                SettingsToastPayload {
                    kind: SettingsToastKind::SaveError,
                    title: "保存设置失败".to_string(),
                    description: err,
                    field,
                    undo_snapshot: Some(undo_target),
                },
                4.0,
                tx,
            );
            return;
        }

        self.last_persisted_settings = current.clone();
        let desc = describe_setting_change(field, &undo_target, &current);
        self.push_settings_toast(
            SettingsToastPayload {
                kind: SettingsToastKind::Saved,
                title: "设置已保存".to_string(),
                description: desc,
                field,
                undo_snapshot: Some(undo_target),
            },
            SETTINGS_TOAST_SECS,
            tx,
        );
    }

    /// Restores the setting snapshot recorded before the active toast change and persists it.
    pub fn undo_settings_toast(&mut self, tx: &mut Tx) {
        let Some(entry) = self.settings_toast.front() else {
            return;
        };
        let field = entry.options.field;
        let Some(snapshot) = entry.options.undo_snapshot.clone() else {
            self.dismiss_settings_toast(tx.clock());
            return;
        };

        self.restore_settings_snapshot(&snapshot);
        if let Err(err) = self.persist_settings_if_enabled() {
            self.push_settings_toast(
                SettingsToastPayload {
                    kind: SettingsToastKind::SaveError,
                    title: "撤销保存失败".to_string(),
                    description: err,
                    field,
                    undo_snapshot: None,
                },
                4.0,
                tx,
            );
            return;
        }
        self.last_persisted_settings = snapshot;
        self.push_settings_toast(
            SettingsToastPayload {
                kind: SettingsToastKind::Undone,
                title: "已撤销更改".to_string(),
                description: format!("已恢复「{}」为更改前的值", field.label()),
                field,
                undo_snapshot: None,
            },
            SETTINGS_TOAST_SECS,
            tx,
        );
    }

    /// Dismisses the active settings toast immediately.
    pub fn dismiss_settings_toast(&mut self, now: f64) {
        let _ = self
            .settings_toast
            .step(ToastEvent::Dismissed { id: None, now });
    }

    /// Pauses or resumes the 2-second toast auto-dismiss timer when hovering the toast region.
    pub fn hover_settings_toast(&mut self, hovered: bool, tx: &mut Tx) {
        let now = tx.clock();
        let ev = if hovered {
            ToastEvent::PointerOver { now }
        } else {
            ToastEvent::PointerLeft { now }
        };
        let effects = self.settings_toast.step(ev);
        for effect in effects {
            if let ToastEffect::WakeAt(due) = effect {
                tx.wake_at(due);
            }
        }
    }

    fn settings_persistence_enabled(&self) -> bool {
        self.handle.is_some() && !self.demo_mode
    }

    fn active_undo_baseline(&self, field: SettingField) -> SettingsSnapshot {
        if let Some(front) = self.settings_toast.front()
            && front.options.field == field
            && let Some(baseline) = &front.options.undo_snapshot
        {
            return baseline.clone();
        }
        self.last_persisted_settings.clone()
    }

    fn push_settings_toast(&mut self, payload: SettingsToastPayload, secs: f64, tx: &mut Tx) {
        let effects = self.settings_toast.step(ToastEvent::Shown {
            key: SETTINGS_TOAST_KEY.to_string(),
            options: payload,
            secs: Some(secs),
            now: tx.clock(),
        });
        for effect in effects {
            if let ToastEffect::WakeAt(due) = effect {
                tx.wake_at(due);
            }
        }
    }

    fn validate_numeric_field(&mut self, field: SettingField) -> Option<String> {
        match field {
            SettingField::BubbleThresh => {
                let valid =
                    parse_clamped_range(&self.bubble_thresh_input.text, 0.10, 0.95).is_some();
                self.bubble_thresh_invalid = !valid;
                if valid {
                    None
                } else {
                    Some(format!(
                        "请输入 0.10 – 0.95 之间的数值（暂沿用 {}）",
                        format_setting_float(self.project.config.bubble_score_thresh)
                    ))
                }
            }
            SettingField::TextThresh => {
                let valid = parse_clamped_range(&self.text_thresh_input.text, 0.05, 0.90).is_some();
                self.text_thresh_invalid = !valid;
                if valid {
                    None
                } else {
                    Some(format!(
                        "请输入 0.05 – 0.90 之间的数值（暂沿用 {}）",
                        format_setting_float(self.project.config.text_det_thresh)
                    ))
                }
            }
            SettingField::FontScale => {
                let valid = parse_clamped_range(&self.font_scale_input.text, 0.40, 2.50).is_some();
                self.font_scale_invalid = !valid;
                if valid {
                    None
                } else {
                    Some(format!(
                        "请输入 0.40 – 2.50 之间的数值（暂沿用 {}）",
                        format_setting_float(self.project.config.default_font_scale)
                    ))
                }
            }
            _ => None,
        }
    }

    fn capture_settings_snapshot(&self) -> SettingsSnapshot {
        SettingsSnapshot {
            engine_kind: self.engine_kind,
            local_model_path: self.local_model_path.text.clone(),
            remote_base_url: self.remote_base_url.text.clone(),
            remote_api_key: self.remote_api_key.text.clone(),
            remote_model: self.remote_model.text.clone(),
            proxy_url: self.proxy_url.text.clone(),
            bubble_thresh_text: self.bubble_thresh_input.text.clone(),
            text_thresh_text: self.text_thresh_input.text.clone(),
            font_scale_text: self.font_scale_input.text.clone(),
            bubble_score_thresh: self.project.config.bubble_score_thresh,
            text_det_thresh: self.project.config.text_det_thresh,
            default_font_scale: self.project.config.default_font_scale,
            auto_clean_intermediates: self.auto_clean_intermediates,
            export_quality: self.export_quality,
            setup_flavor: self.setup_flavor,
            setup_hf_policy: self.setup_hf_policy,
            setup_include_translation: self.setup_include_translation,
        }
    }

    fn restore_settings_snapshot(&mut self, snap: &SettingsSnapshot) {
        self.engine_kind = snap.engine_kind;
        self.local_model_path = TextEdit::new(&snap.local_model_path);
        self.remote_base_url = TextEdit::new(&snap.remote_base_url);
        self.remote_api_key = TextEdit::new(&snap.remote_api_key);
        self.remote_model = TextEdit::new(&snap.remote_model);
        self.proxy_url = TextEdit::new(&snap.proxy_url);
        self.bubble_thresh_input = TextEdit::new(&snap.bubble_thresh_text);
        self.text_thresh_input = TextEdit::new(&snap.text_thresh_text);
        self.font_scale_input = TextEdit::new(&snap.font_scale_text);
        self.bubble_thresh_invalid = false;
        self.text_thresh_invalid = false;
        self.font_scale_invalid = false;
        self.project.config.bubble_score_thresh = snap.bubble_score_thresh;
        self.project.config.text_det_thresh = snap.text_det_thresh;
        self.project.config.default_font_scale = snap.default_font_scale;
        self.auto_clean_intermediates = snap.auto_clean_intermediates;
        self.export_quality = snap.export_quality;
        self.apply_auto_clean_status_log();
        let setup_changed = self.setup_flavor != snap.setup_flavor
            || self.setup_include_translation != snap.setup_include_translation;
        self.setup_flavor = snap.setup_flavor;
        self.setup_hf_policy = snap.setup_hf_policy;
        self.setup_include_translation = snap.setup_include_translation;
        self.apply_engine_settings();
        if setup_changed && !self.setup_downloading {
            self.refresh_dependency_report();
        }
    }

    fn to_app_settings(&self) -> AppSettings {
        let proxy = self.proxy_url.text.trim();
        AppSettings {
            version: 1,
            engine: match self.engine_kind {
                EngineKind::LocalHyMt3 => EngineChoice::LocalHyMt3,
                EngineKind::RemoteOpenAi => EngineChoice::RemoteOpenAi,
            },
            local_model_path: self.local_model_path.text.trim().to_string(),
            remote_base_url: self.remote_base_url.text.trim().to_string(),
            remote_api_key: self.remote_api_key.text.trim().to_string(),
            remote_model: self.remote_model.text.trim().to_string(),
            proxy_url: if proxy.is_empty() {
                None
            } else {
                Some(proxy.to_string())
            },
            bubble_score_thresh: self.project.config.bubble_score_thresh,
            text_det_thresh: self.project.config.text_det_thresh,
            default_font_scale: self.project.config.default_font_scale,
            auto_clean_intermediates: self.auto_clean_intermediates,
            export_quality: self.export_quality,
            setup_flavor: Some(flavor_to_acceleration(self.setup_flavor)),
            setup_hf_policy: hf_policy_to_mirror(self.setup_hf_policy),
            setup_include_translation: Some(self.setup_include_translation),
        }
    }

    fn persist_settings_if_enabled(&self) -> Result<(), String> {
        if !self.settings_persistence_enabled() {
            return Ok(());
        }
        let app_settings = self.to_app_settings();
        app_settings
            .save_to_file(&self.settings_path)
            .map_err(|err| {
                let msg = format!("写入 {} 失败：{err}", self.settings_path.display());
                crate::log::append_log(
                    &self.project.config.work_dir,
                    "ERROR",
                    "SETTINGS_SAVE_ERR",
                    &msg,
                );
                msg
            })
    }

    /// Records one completed stage duration for a page from a pipeline progress event.
    pub fn record_stage_timing(
        &mut self,
        page_index: usize,
        name: &str,
        stage: PageStage,
        elapsed: Duration,
    ) {
        let slot = match stage {
            PageStage::BubblesDetected => 0,
            PageStage::TextLocated => 1,
            PageStage::OcrDone => 2,
            PageStage::Inpainted => 3,
            PageStage::Translated => 4,
            PageStage::TypesetDone => 5,
            _ => return,
        };
        if let Some(entry) = self
            .page_timings
            .iter_mut()
            .find(|t| t.page_index == page_index)
        {
            entry.name = name.to_string();
            entry.stages[slot] = Some(elapsed);
        } else {
            let mut stages = [None; 6];
            stages[slot] = Some(elapsed);
            self.page_timings.push(PageTiming {
                page_index,
                name: name.to_string(),
                stages,
            });
        }
    }

    /// Seeds representative stage timings for headless UI verification of the timing panel.
    pub fn load_timing_scene(&mut self) {
        self.demo_mode = true;
        self.setup_open = false;
        self.page_timings = (0..3)
            .map(|i| PageTiming {
                page_index: i,
                name: format!("page_{:03}.png", i + 1),
                stages: [
                    Some(Duration::from_millis(420 + i as u64 * 60)),
                    Some(Duration::from_millis(310 + i as u64 * 40)),
                    Some(Duration::from_millis(1800 + i as u64 * 250)),
                    Some(Duration::from_millis(650 + i as u64 * 90)),
                    Some(Duration::from_millis(2400 + i as u64 * 300)),
                    Some(Duration::from_millis(180 + i as u64 * 20)),
                ],
            })
            .collect();
        self.pipeline_timer = PipelineTimer::Finished {
            elapsed: Duration::from_millis(16_900),
        };
        self.timing_panel_open = true;
        self.status_line = "示例耗时分析（快照场景）".to_string();
    }

    /// Opens the centered welcome/dependency download screen.
    pub fn open_dependency_setup(&mut self, refresh: bool) {
        self.setup_open = true;
        self.settings_open = false;
        self.settings_menu_open = false;
        self.setup_flavor_menu_open = false;
        self.setup_hf_menu_open = false;
        if refresh {
            self.refresh_dependency_report();
        }
    }

    /// Re-scans `models_dir` and updates `setup_report` without clearing active errors unless resolved.
    pub fn refresh_dependency_report(&mut self) {
        self.setup_report = manga_vision::deps::inspect_dependencies(
            &self.project.config.models_dir,
            Some(self.setup_flavor),
            self.setup_include_translation,
        );
        if self.setup_report.required_ready() {
            self.setup_error = None;
            self.setup_status = if self.setup_report.all_selected_ready() {
                "所有已选依赖已就绪，可点击“进入工作台”开始翻译".to_string()
            } else {
                "核心视觉与框架已就绪，正在等待可选翻译模型或可直接进入工作台".to_string()
            };
        } else {
            self.setup_status = format!(
                "检测到依赖尚不完整，点击“一键下载缺失依赖”将自动保存到 {}",
                self.project.config.models_dir.display()
            );
        }
    }

    /// Switches the target acceleration flavor (CUDA 12 vs DirectML + Vulkan) on the setup screen.
    pub fn set_setup_flavor(&mut self, flavor: RuntimeFlavor, tx: Option<&mut Tx>) {
        if self.setup_downloading {
            return;
        }
        self.setup_flavor = flavor;
        self.refresh_dependency_report();
        if let Some(tx) = tx {
            self.commit_setting_change(SettingField::SetupFlavor, tx);
        }
    }

    /// Switches the HuggingFace download source policy on the setup screen and persists it.
    pub fn set_setup_hf_policy(&mut self, policy: HfSourcePolicy, tx: Option<&mut Tx>) {
        if self.setup_downloading {
            return;
        }
        self.setup_hf_policy = policy;
        if let Some(tx) = tx {
            self.commit_setting_change(SettingField::SetupHfPolicy, tx);
        }
    }

    /// Toggles whether the optional local translation model (`Hy-MT3-1.8B`) should be downloaded.
    pub fn toggle_setup_translation(&mut self, tx: Option<&mut Tx>) {
        if self.setup_downloading {
            return;
        }
        self.setup_include_translation = !self.setup_include_translation;
        self.refresh_dependency_report();
        if let Some(tx) = tx {
            self.commit_setting_change(SettingField::SetupIncludeTranslation, tx);
        }
    }

    /// Downloads and stages an available release beside the install folder for atomic apply.
    pub fn start_app_update(&mut self) {
        let release = match &self.app_update {
            AppUpdateState::Available(rel) => rel.clone(),
            _ => return,
        };
        let Some(receipt) = &self.install_receipt else {
            return;
        };
        let Some(handle) = self.handle.clone() else {
            return;
        };
        let install_dir = receipt.install_dir.clone();
        let proxy_url = self.project.config.proxy_url.clone();
        let version = release.version.clone();
        self.app_update = AppUpdateState::Downloading {
            version: version.clone(),
            progress: 0.05,
            detail: format!("准备下载 v{version}…"),
        };

        std::thread::spawn(move || {
            let h_prog = handle.clone();
            let v_prog = version.clone();
            let res = manga_install::download_and_stage_update(
                &release,
                &install_dir,
                proxy_url.as_deref(),
                move |progress, detail| {
                    let msg = detail.to_string();
                    let ver = v_prog.clone();
                    h_prog.update(move |state, tx| {
                        state.app_update = AppUpdateState::Downloading {
                            version: ver,
                            progress,
                            detail: msg,
                        };
                        tx.instant();
                    });
                },
            );
            handle.update(move |state, tx| {
                state.app_update = match res {
                    Ok(staged) => AppUpdateState::Staged(staged),
                    Err(err) => AppUpdateState::Failed(err.to_string()),
                };
                tx.instant();
            });
        });
    }

    /// Launches the staged external helper (`--apply-update`) and exits so folders swap atomically.
    pub fn apply_staged_update_and_restart(&mut self, tx: &mut rune::Tx) {
        let staged = match &self.app_update {
            AppUpdateState::Staged(staged) => staged.clone(),
            _ => return,
        };
        let Some(receipt) = &self.install_receipt else {
            return;
        };
        match manga_install::launch_apply_update(
            &staged,
            &receipt.install_dir,
            std::process::id(),
            true,
        ) {
            Ok(()) => {
                self.cleanup_on_exit();
                tx.close_window();
            }
            Err(err) => {
                self.app_update = AppUpdateState::Failed(err.to_string());
                tx.instant();
            }
        }
    }

    /// Leaves the setup screen to enter the main workbench, switching to remote OpenAI if Hy-MT3 was skipped.
    pub fn enter_workbench_from_setup(&mut self, tx: &mut Tx) {
        if self.setup_downloading {
            return;
        }
        let local_mt_exists = self
            .project
            .config
            .models_dir
            .join(manga_vision::deps::translation_model_rel_path())
            .is_file();
        if !self.setup_include_translation
            && !local_mt_exists
            && self.engine_kind != EngineKind::RemoteOpenAi
        {
            self.engine_kind = EngineKind::RemoteOpenAi;
            self.commit_setting_change(SettingField::EngineKind, tx);
            self.status_line =
                "已进入工作台（未下载本地翻译模型，请在“设置 -> 翻译引擎”中确认远程 OpenAI 接口）"
                    .to_string();
        }
        self.setup_open = false;
    }

    /// Starts background downloading and unpacking of all missing selected dependencies.
    pub fn start_dependency_download(&mut self) {
        if self.is_busy() {
            return;
        }
        self.apply_engine_settings();
        self.refresh_dependency_report();
        if self.setup_report.all_selected_ready() {
            self.setup_status = "所有已选依赖均已就绪，无需下载".to_string();
            return;
        }
        let Some(handle) = self.handle.clone() else {
            return;
        };

        let models_dir = self.project.config.models_dir.clone();
        let flavor = self.setup_flavor;
        let include_translation = self.setup_include_translation;
        let hf_policy = self.setup_hf_policy;
        let proxy_url = self.project.config.proxy_url.clone();
        let cancel = Arc::clone(&self.setup_cancel);
        cancel.store(false, Ordering::Relaxed);

        self.setup_downloading = true;
        self.setup_error = None;
        self.setup_status = format!("正在下载缺失依赖到 {}…", models_dir.display());

        std::thread::spawn(move || {
            let h_prog = handle.clone();
            let res = manga_vision::deps::download_dependencies(
                &models_dir,
                flavor,
                include_translation,
                hf_policy,
                proxy_url.as_deref(),
                &cancel,
                move |ev| {
                    let h = h_prog.clone();
                    h.update(move |state, tx| {
                        state.apply_dep_progress(ev);
                        tx.instant();
                    });
                },
            );

            handle.update(move |state, tx| {
                state.setup_downloading = false;
                let fresh = manga_vision::deps::inspect_dependencies(
                    &models_dir,
                    Some(flavor),
                    include_translation,
                );
                for item in &mut state.setup_report.items {
                    if let Some(updated) = fresh.items.iter().find(|f| f.id == item.id)
                        && (updated.status.is_satisfied()
                            || !matches!(item.status, DepItemStatus::Failed(_)))
                    {
                        *item = updated.clone();
                    }
                }
                match res {
                    Ok(()) => {
                        state.setup_error = None;
                        state.setup_status =
                            "所有已选依赖下载完成，点击“进入工作台”即可开始使用".to_string();
                        crate::log::append_log(
                            &state.project.config.work_dir,
                            "INFO",
                            "DEPS_READY",
                            &format!("dependencies ready at {}", models_dir.display()),
                        );
                    }
                    Err(manga_vision::VisionError::Cancelled) => {
                        state.setup_error = None;
                        state.setup_status =
                            "下载已暂停（已保留断点缓存，下次点击可继续）".to_string();
                        crate::log::append_log(
                            &state.project.config.work_dir,
                            "INFO",
                            "DEPS_CANCELLED",
                            "dependency download cancelled by user",
                        );
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        state.setup_error = Some(msg.clone());
                        state.setup_status =
                            "部分依赖下载失败，可切换镜像/检查代理后重试".to_string();
                        crate::log::append_log(
                            &state.project.config.work_dir,
                            "ERROR",
                            "DEPS_ERR",
                            &msg,
                        );
                    }
                }
                tx.instant();
            });
        });
    }

    /// Requests cancellation of the active dependency download while keeping `.download.tmp` resume caches.
    pub fn cancel_dependency_download(&mut self) {
        if !self.setup_downloading {
            return;
        }
        self.setup_cancel.store(true, Ordering::Relaxed);
        self.setup_status = "正在取消下载（已保留断点文件）…".to_string();
    }

    fn apply_dep_progress(&mut self, ev: DepProgressEvent) {
        if let Some(item) = self.setup_report.items.iter_mut().find(|i| i.id == ev.id) {
            item.status = ev.status.clone();
            item.downloaded_bytes = ev.downloaded_bytes;
            if ev.total_bytes > 0 {
                item.total_bytes = ev.total_bytes;
            }
            item.speed_bps = ev.speed_bps;
            if ev.active_source.is_some() {
                item.active_source = ev.active_source.clone();
            }
            self.setup_status = match &item.status {
                DepItemStatus::Downloading => {
                    let src = item.active_source.as_deref().unwrap_or("下载中");
                    format!("正在下载 {}（{}）…", item.name, src)
                }
                DepItemStatus::Extracting => format!("正在解压 {}…", item.name),
                DepItemStatus::Done => format!("{} 已就绪", item.name),
                DepItemStatus::Failed(err) => format!("{} 下载失败：{err}", item.name),
                _ => self.setup_status.clone(),
            };
        }
    }

    /// Computes aggregate completed stage progress across all pages.
    #[must_use]
    pub fn overall_progress(&self) -> f32 {
        if self.project.pages.is_empty() {
            return 0.0;
        }
        let sum: f32 = self
            .project
            .pages
            .iter()
            .map(|p| p.stage.progress_fraction())
            .sum();
        (sum / self.project.pages.len() as f32).clamp(0.0, 1.0)
    }

    /// Returns a display tag for a bubble kind.
    #[must_use]
    pub fn bubble_kind_label(kind: BubbleKind) -> &'static str {
        match kind {
            BubbleKind::Speech => "气泡对话",
            BubbleKind::FreeText => "画面拟声词",
        }
    }

    /// Syncs `bubble_edits` from the currently selected page.
    pub fn sync_bubble_edits(&mut self) {
        let Some(page) = self.project.pages.get(self.selected_page) else {
            self.bubble_edits.clear();
            return;
        };
        let mut ordered = page.bubbles.clone();
        ordered.sort_by_key(|b| b.reading_order);
        self.bubble_edits = ordered
            .into_iter()
            .map(|b| BubbleEditEntry {
                bubble_id: b.id,
                edit_zh: TextEdit::new(b.translated_zh),
            })
            .collect();
    }

    /// Refreshes both original and current stage pixel buffers for `selected_page`.
    pub fn refresh_active_previews(&mut self) {
        self.load_original_for_selected();
        self.load_stage_for_selected();
    }

    fn load_original_for_selected(&self) {
        let Some(page) = self.project.pages.get(self.selected_page) else {
            return;
        };
        push_image_file_to_pixels(&page.source_image_path, &self.original_pixels);
    }

    fn load_stage_for_selected(&self) {
        let Some(page) = self.project.pages.get(self.selected_page) else {
            return;
        };
        let target: &Path = match self.preview_mode {
            PreviewMode::Original => &page.source_image_path,
            PreviewMode::Overlay => page
                .overlay_image_path
                .as_deref()
                .unwrap_or(&page.source_image_path),
            PreviewMode::Inpainted => page
                .inpainted_image_path
                .as_deref()
                .unwrap_or(&page.source_image_path),
            PreviewMode::Final | PreviewMode::BestResult | PreviewMode::SplitCompare => {
                best_preview_path(page)
            }
        };
        push_image_file_to_pixels(target, &self.stage_pixels);
    }
}

fn best_preview_path(page: &PageDocument) -> &Path {
    match page.stage {
        PageStage::TypesetDone | PageStage::Translated => page
            .rendered_image_path
            .as_deref()
            .or(page.inpainted_image_path.as_deref())
            .or(page.overlay_image_path.as_deref())
            .unwrap_or(&page.source_image_path),
        PageStage::Inpainted => page
            .inpainted_image_path
            .as_deref()
            .or(page.overlay_image_path.as_deref())
            .unwrap_or(&page.source_image_path),
        PageStage::BubblesDetected | PageStage::TextLocated | PageStage::OcrDone => page
            .overlay_image_path
            .as_deref()
            .unwrap_or(&page.source_image_path),
        PageStage::Pending | PageStage::Failed { .. } => &page.source_image_path,
    }
}

fn read_rgba_off_thread(path: &Path) -> Option<(u32, u32, Vec<u8>)> {
    let resolved = manga_core::resolve_path_from_root(path);
    let img = image::open(&resolved).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Some((w, h, rgba.into_raw()))
}

fn import_action_verb(path: &Path) -> &'static str {
    if path.is_dir() {
        return "正在扫描文件夹";
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("cbz" | "zip") => "正在加载压缩包",
        _ => "正在载入图片",
    }
}

fn format_elapsed_whole(elapsed: Duration) -> String {
    format_elapsed_parts(elapsed.as_secs(), None)
}

fn format_elapsed_precise(elapsed: Duration) -> String {
    let total_tenths = u64::try_from((elapsed.as_millis() + 50) / 100).unwrap_or(u64::MAX);
    format_elapsed_parts(total_tenths / 10, Some(total_tenths % 10))
}

fn format_elapsed_parts(total_secs: u64, tenths: Option<u64>) -> String {
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    match (hours, mins, tenths) {
        (0, 0, None) => format!("{secs}s"),
        (0, 0, Some(t)) => format!("{secs}.{t}s"),
        (0, m, None) => format!("{m}m{secs:02}s"),
        (0, m, Some(t)) => format!("{m}m{secs:02}.{t}s"),
        (h, m, None) => format!("{h}h{m:02}m{secs:02}s"),
        (h, m, Some(t)) => format!("{h}h{m:02}m{secs:02}.{t}s"),
    }
}

fn push_image_file_to_pixels(path: &Path, pixels: &Pixels) {
    if let Some((w, h, raw)) = read_rgba_off_thread(path) {
        pixels.set(w, h, raw);
    }
}

fn parse_clamped_range(raw: &str, min: f32, max: f32) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let val = trimmed.parse::<f32>().ok()?;
    if val.is_finite() && (min..=max).contains(&val) {
        Some(val)
    } else {
        None
    }
}

fn format_setting_float(val: f32) -> String {
    if ((val * 100.0) - (val * 100.0).round()).abs() < 1e-4 {
        format!("{val:.2}")
    } else {
        format!("{val:.3}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

fn acceleration_to_flavor(choice: AccelerationChoice) -> RuntimeFlavor {
    match choice {
        AccelerationChoice::Cuda => RuntimeFlavor::Cuda,
        AccelerationChoice::DirectMlVulkan => RuntimeFlavor::DirectMlVulkan,
    }
}

fn flavor_to_acceleration(flavor: RuntimeFlavor) -> AccelerationChoice {
    match flavor {
        RuntimeFlavor::Cuda => AccelerationChoice::Cuda,
        RuntimeFlavor::DirectMlVulkan => AccelerationChoice::DirectMlVulkan,
    }
}

fn mirror_to_hf_policy(choice: HfMirrorChoice) -> HfSourcePolicy {
    match choice {
        HfMirrorChoice::OfficialWithMirrorFallback => HfSourcePolicy::OfficialWithMirrorFallback,
        HfMirrorChoice::PreferMirror => HfSourcePolicy::PreferMirror,
    }
}

fn hf_policy_to_mirror(policy: HfSourcePolicy) -> HfMirrorChoice {
    match policy {
        HfSourcePolicy::OfficialWithMirrorFallback => HfMirrorChoice::OfficialWithMirrorFallback,
        HfSourcePolicy::PreferMirror => HfMirrorChoice::PreferMirror,
    }
}

fn engine_kind_label(kind: EngineKind) -> &'static str {
    match kind {
        EngineKind::LocalHyMt3 => "本地 Hy-MT3",
        EngineKind::RemoteOpenAi => "远程 OpenAI",
    }
}

fn compact_text_value(raw: &str, empty_label: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return empty_label.to_string();
    }
    const MAX_CHARS: usize = 28;
    let mut chars = trimmed.chars();
    let prefix: String = chars.by_ref().take(MAX_CHARS).collect();
    if chars.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

fn describe_setting_change(
    field: SettingField,
    before: &SettingsSnapshot,
    after: &SettingsSnapshot,
) -> String {
    let label = field.label();
    match field {
        SettingField::EngineKind => format!(
            "{label}：{} → {}",
            engine_kind_label(before.engine_kind),
            engine_kind_label(after.engine_kind)
        ),
        SettingField::LocalModelPath => format!(
            "{label}：{} → {}",
            compact_text_value(&before.local_model_path, "默认路径"),
            compact_text_value(&after.local_model_path, "默认路径")
        ),
        SettingField::RemoteBaseUrl => format!(
            "{label}：{} → {}",
            compact_text_value(&before.remote_base_url, "空"),
            compact_text_value(&after.remote_base_url, "空")
        ),
        SettingField::RemoteApiKey => {
            if after.remote_api_key.trim().is_empty() {
                format!("{label}：已清空")
            } else if before.remote_api_key.trim().is_empty() {
                format!("{label}：已设置（已安全脱敏）")
            } else {
                format!("{label}：已更新（已安全脱敏）")
            }
        }
        SettingField::RemoteModel => format!(
            "{label}：{} → {}",
            compact_text_value(&before.remote_model, "空"),
            compact_text_value(&after.remote_model, "空")
        ),
        SettingField::ProxyUrl => format!(
            "{label}：{} → {}",
            compact_text_value(&before.proxy_url, "直连（留空）"),
            compact_text_value(&after.proxy_url, "直连（留空）")
        ),
        SettingField::BubbleThresh => format!(
            "{label}：{} → {}",
            format_setting_float(before.bubble_score_thresh),
            format_setting_float(after.bubble_score_thresh)
        ),
        SettingField::TextThresh => format!(
            "{label}：{} → {}",
            format_setting_float(before.text_det_thresh),
            format_setting_float(after.text_det_thresh)
        ),
        SettingField::ExportQuality => format!(
            "{} → {}",
            crate::views::quality_label(before.export_quality),
            crate::views::quality_label(after.export_quality)
        ),
        SettingField::FontScale => format!(
            "{label}：{} → {}",
            format_setting_float(before.default_font_scale),
            format_setting_float(after.default_font_scale)
        ),
        SettingField::AutoCleanIntermediates => format!(
            "{label}：{} → {}",
            if before.auto_clean_intermediates {
                "开启"
            } else {
                "关闭"
            },
            if after.auto_clean_intermediates {
                "开启"
            } else {
                "关闭"
            }
        ),
        SettingField::SetupFlavor => format!(
            "{label}：{} → {}",
            before.setup_flavor.label_zh(),
            after.setup_flavor.label_zh()
        ),
        SettingField::SetupHfPolicy => format!(
            "{label}：{} → {}",
            before.setup_hf_policy.label_zh(),
            after.setup_hf_policy.label_zh()
        ),
        SettingField::SetupIncludeTranslation => format!(
            "{label}：{} → {}",
            if before.setup_include_translation {
                "开启"
            } else {
                "关闭"
            },
            if after.setup_include_translation {
                "开启"
            } else {
                "关闭"
            }
        ),
    }
}
