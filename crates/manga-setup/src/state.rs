//! State machine and background installer/uninstaller worker for `manga-setup`.

use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use manga_install::InstallOptions;
use manga_install::UninstallOptions;
use manga_install::archive::ArchiveSummary;
use manga_install::archive::inspect_zip_bytes;
use manga_install::default_install_dir;
use manga_install::has_existing_models;
use manga_install::install_from_payload;
use manga_install::is_vc_redist_x64_installed;
use manga_install::launch_installed_app;
use manga_install::read_receipt;
use manga_install::uninstall_from_dir;
use rune::AppHandle;
use rune::TextEdit;

/// Explicit state machine driving the Mac-style installer screens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SetupStage {
    Ready,
    Installing,
    Done,
    Failed(String),
    UninstallConfirm,
    Uninstalling,
    Uninstalled,
}

/// Command-line flags parsed at startup.
#[derive(Clone, Debug, Default)]
pub struct SetupArgs {
    pub silent: bool,
    pub uninstall: bool,
    pub custom_dir: Option<PathBuf>,
    pub desktop_shortcut: Option<bool>,
    pub launch_after: Option<bool>,
    pub register_system: bool,
    pub remove_models: bool,
    pub relocated_from_pid: Option<u32>,
    pub headless_probe: bool,
}

impl SetupArgs {
    /// Parses setup flags from `std::env::args()` while ignoring Rune internal harness flags.
    #[must_use]
    pub fn from_env() -> Self {
        let mut parsed = Self {
            register_system: true,
            ..Self::default()
        };
        if let Ok(exe) = std::env::current_exe()
            && exe
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("uninstall.exe"))
        {
            parsed.uninstall = true;
            parsed.custom_dir = exe.parent().map(Path::to_path_buf);
        }

        let args: Vec<String> = std::env::args().collect();
        let mut i = 1usize;
        while i < args.len() {
            match args[i].as_str() {
                "--silent" | "/S" | "-S" => parsed.silent = true,
                "--uninstall" => parsed.uninstall = true,
                "--desktop-shortcut" => parsed.desktop_shortcut = Some(true),
                "--no-desktop-shortcut" => parsed.desktop_shortcut = Some(false),
                "--launch" => parsed.launch_after = Some(true),
                "--no-launch" => parsed.launch_after = Some(false),
                "--no-register" => parsed.register_system = false,
                "--remove-models" => parsed.remove_models = true,
                "--relocated" => {
                    i += 1;
                    if let Some(pid) = args.get(i).and_then(|s| s.parse::<u32>().ok()) {
                        parsed.relocated_from_pid = Some(pid);
                    }
                }
                "--snap" | "--tree" | "--settle" | "--scene" => {
                    parsed.headless_probe = true;
                }
                "--dir" => {
                    i += 1;
                    if let Some(dir) = args.get(i) {
                        parsed.custom_dir = Some(PathBuf::from(dir));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        parsed
    }
}

/// Complete reactive state for the Mac-style setup window.
pub struct SetupState {
    pub handle: Option<AppHandle<SetupState>>,
    pub stage: SetupStage,
    pub version: String,
    pub payload_summary: Result<ArchiveSummary, String>,
    pub vc_redist_ready: bool,
    pub install_dir_input: TextEdit,
    pub desktop_shortcut: bool,
    pub launch_after: bool,
    pub register_system: bool,
    pub remove_models_on_uninstall: bool,
    pub progress: f32,
    pub phase_label: String,
    pub detail_label: String,
    pub busy: Arc<AtomicBool>,
}

impl Default for SetupState {
    fn default() -> Self {
        Self::new(None, SetupArgs::from_env())
    }
}

impl SetupState {
    /// Builds initial state from CLI arguments and optional `AppHandle`.
    #[must_use]
    pub fn new(handle: Option<AppHandle<SetupState>>, args: SetupArgs) -> Self {
        let initial_dir = args.custom_dir.clone().unwrap_or_else(default_install_dir);
        let dir_text = initial_dir.to_string_lossy().into_owned();
        let payload_summary = inspect_zip_bytes(crate::PAYLOAD).map_err(|e| e.to_string());
        let stage = if args.uninstall {
            SetupStage::UninstallConfirm
        } else {
            SetupStage::Ready
        };
        let existing = read_receipt(&initial_dir);
        let default_desktop = existing.as_ref().is_none_or(|r| r.desktop_shortcut);

        Self {
            handle,
            stage,
            version: env!("CARGO_PKG_VERSION").to_string(),
            payload_summary,
            vc_redist_ready: is_vc_redist_x64_installed(),
            install_dir_input: TextEdit::new(dir_text),
            desktop_shortcut: args.desktop_shortcut.unwrap_or(default_desktop),
            launch_after: args.launch_after.unwrap_or(true),
            register_system: args.register_system,
            remove_models_on_uninstall: args.remove_models,
            progress: 0.0,
            phase_label: "准备安装 Ranga".to_string(),
            detail_label: "将安装到本地用户目录，不需要管理员权限".to_string(),
            busy: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Currently edited target install directory.
    #[must_use]
    pub fn install_dir(&self) -> PathBuf {
        let raw = self.install_dir_input.text.as_str().trim();
        if raw.is_empty() {
            default_install_dir()
        } else {
            PathBuf::from(raw)
        }
    }

    /// Returns whether the embedded payload contains installable files.
    #[must_use]
    pub fn has_valid_payload(&self) -> bool {
        self.payload_summary
            .as_ref()
            .is_ok_and(|s| s.file_count > 0)
    }

    /// Returns whether the chosen directory already holds a `models/` folder.
    #[must_use]
    pub fn target_has_models(&self) -> bool {
        has_existing_models(&self.install_dir())
    }

    /// Sets the chosen install path from the native folder picker dialog.
    pub fn set_install_dir(&mut self, dir: &Path) {
        let mut chosen = dir.to_path_buf();
        let tail_is_ranga = chosen
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("Ranga"));
        if !tail_is_ranga && !has_existing_models(&chosen) {
            chosen = chosen.join("Ranga");
        }
        self.install_dir_input = TextEdit::new(chosen.to_string_lossy());
    }

    /// Starts background installation from the embedded payload.
    pub fn start_install(&mut self) {
        if self.busy.swap(true, Ordering::AcqRel) {
            return;
        }
        let target_dir = self.install_dir();
        let desktop_shortcut = self.desktop_shortcut;
        let register_system = self.register_system;
        let version = self.version.clone();
        let Some(handle) = self.handle.clone() else {
            self.busy.store(false, Ordering::Release);
            return;
        };

        self.stage = SetupStage::Installing;
        self.progress = 0.04;
        self.phase_label = "正在准备安装…".to_string();
        self.detail_label = format!("目标目录：{}", target_dir.display());
        let busy_flag = Arc::clone(&self.busy);

        std::thread::spawn(move || {
            let opts = InstallOptions {
                install_dir: target_dir,
                version,
                channel: "stable".to_string(),
                desktop_shortcut,
                register_system,
                proxy_url: None,
            };
            let res = install_from_payload(crate::PAYLOAD, &opts, |ev| {
                let title = match ev.phase {
                    manga_install::InstallPhase::Preparing => "准备安装环境",
                    manga_install::InstallPhase::StoppingRunning => "停止运行中的旧进程",
                    manga_install::InstallPhase::Extracting => "正在写入程序文件",
                    manga_install::InstallPhase::InstallingRuntime => "检查系统 VC++ 运行库",
                    manga_install::InstallPhase::Registering => "注册快捷方式与原子切换",
                    manga_install::InstallPhase::Finished => "安装完成",
                };
                let detail = ev.detail;
                let progress = ev.progress;
                handle.update(move |s, _| {
                    s.progress = progress;
                    s.phase_label = title.to_string();
                    s.detail_label = detail;
                });
            });

            busy_flag.store(false, Ordering::Release);
            match res {
                Ok(_receipt) => {
                    handle.update(|s, _| {
                        s.progress = 1.0;
                        s.stage = SetupStage::Done;
                        s.phase_label = "安装完成".to_string();
                        s.detail_label = format!("已安装至 {}", s.install_dir().display());
                    });
                }
                Err(err) => {
                    let msg = err.to_string();
                    handle.update(move |s, _| {
                        s.stage = SetupStage::Failed(msg);
                    });
                }
            }
        });
    }

    /// Launches the installed `manga-ui.exe` and returns `true` when launch succeeded.
    pub fn launch_installed(&mut self) -> bool {
        let dir = self.install_dir();
        if let Err(err) = launch_installed_app(&dir) {
            self.stage = SetupStage::Failed(err.to_string());
            return false;
        }
        true
    }

    /// Starts background uninstallation from the target folder.
    pub fn start_uninstall(&mut self) {
        if self.busy.swap(true, Ordering::AcqRel) {
            return;
        }
        let target_dir = self.install_dir();
        let remove_models = self.remove_models_on_uninstall;
        let register_system = self.register_system;
        let Some(handle) = self.handle.clone() else {
            self.busy.store(false, Ordering::Release);
            return;
        };

        self.stage = SetupStage::Uninstalling;
        self.progress = 0.1;
        self.phase_label = "正在卸载 Ranga…".to_string();
        self.detail_label = format!("目标目录：{}", target_dir.display());
        let busy_flag = Arc::clone(&self.busy);

        std::thread::spawn(move || {
            let opts = UninstallOptions {
                install_dir: target_dir,
                remove_models,
                register_system,
            };
            let res = uninstall_from_dir(&opts, |ev| {
                let detail = ev.detail;
                let progress = ev.progress;
                handle.update(move |s, _| {
                    s.progress = progress;
                    s.detail_label = detail;
                });
            });
            busy_flag.store(false, Ordering::Release);
            match res {
                Ok(()) => {
                    handle.update(|s, _| {
                        s.progress = 1.0;
                        s.stage = SetupStage::Uninstalled;
                        s.phase_label = "卸载完成".to_string();
                    });
                }
                Err(err) => {
                    let msg = err.to_string();
                    handle.update(move |s, _| {
                        s.stage = SetupStage::Failed(msg);
                    });
                }
            }
        });
    }

    /// Previews the installing progress stage for visual verification scenes.
    pub fn load_installing_scene(&mut self) {
        self.stage = SetupStage::Installing;
        self.progress = 0.64;
        self.phase_label = "正在写入程序文件".to_string();
        self.detail_label = "正在写入 manga-ui.exe".to_string();
    }

    /// Previews the done stage for visual verification scenes.
    pub fn load_done_scene(&mut self) {
        self.stage = SetupStage::Done;
        self.progress = 1.0;
        self.phase_label = "安装完成".to_string();
        self.detail_label = format!("已安装至 {}", self.install_dir().display());
    }

    /// Previews the uninstall confirmation stage for visual verification scenes.
    pub fn load_uninstall_scene(&mut self) {
        self.stage = SetupStage::UninstallConfirm;
    }
}
