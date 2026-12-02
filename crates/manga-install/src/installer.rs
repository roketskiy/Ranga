//! High-level installation and uninstallation pipelines shared by GUI and silent modes.

use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

use crate::archive::extract_zip_bytes_with_progress;
use crate::archive::inspect_zip_bytes;
use crate::error::InstallError;
use crate::receipt::InstallReceipt;
use crate::receipt::PRODUCT_NAME;
use crate::receipt::UI_EXE_NAME;
use crate::receipt::UNINSTALL_EXE_NAME;
use crate::receipt::now_unix_secs;
use crate::receipt::write_receipt;
use crate::swap::swap_staged_into_root;
use crate::win;

/// Discrete installation phases rendered in the Mac-style progress sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstallPhase {
    Preparing,
    StoppingRunning,
    Extracting,
    InstallingRuntime,
    Registering,
    Finished,
}

/// Progress update emitted during installation.
#[derive(Clone, Debug)]
pub struct InstallProgress {
    pub phase: InstallPhase,
    /// Normalized overall progress in `0.0..=1.0`.
    pub progress: f32,
    pub detail: String,
}

/// Configuration for an installation run.
#[derive(Clone, Debug)]
pub struct InstallOptions {
    pub install_dir: PathBuf,
    pub version: String,
    pub channel: String,
    pub desktop_shortcut: bool,
    pub register_system: bool,
    pub proxy_url: Option<String>,
}

/// Configuration for an uninstallation run.
#[derive(Clone, Debug)]
pub struct UninstallOptions {
    pub install_dir: PathBuf,
    pub remove_models: bool,
    pub register_system: bool,
}

/// Installs Ranga from an embedded `.zip` payload into `opts.install_dir` atomically.
pub fn install_from_payload(
    payload_zip: &[u8],
    opts: &InstallOptions,
    mut on_progress: impl FnMut(InstallProgress),
) -> Result<InstallReceipt, InstallError> {
    emit(
        &mut on_progress,
        InstallPhase::Preparing,
        0.04,
        "正在校验安装包内容与目标路径…",
    );
    let summary = inspect_zip_bytes(payload_zip)?;
    if summary.file_count == 0 {
        return Err(InstallError::EmptyPayload);
    }

    let install_dir = opts.install_dir.clone();
    let Some(parent) = install_dir.parent() else {
        return Err(InstallError::System(format!(
            "安装目录 {} 无效（缺少父目录）",
            install_dir.display()
        )));
    };
    std::fs::create_dir_all(parent).map_err(|source| InstallError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    verify_writable_dir(parent)?;

    let staged = parent.join(format!(".Ranga.setup-staged-{}", std::process::id()));
    if staged.exists() {
        drop(std::fs::remove_dir_all(&staged));
    }

    emit(
        &mut on_progress,
        InstallPhase::StoppingRunning,
        0.10,
        "正在关闭正在运行的 Ranga 实例…",
    );
    if install_dir.exists() {
        win::stop_running_app_in_dir(&install_dir, Duration::from_secs(5));
    }

    let extract_result =
        extract_zip_bytes_with_progress(payload_zip, &staged, |done, total, name| {
            let frac = if total == 0 {
                1.0
            } else {
                (done as f32 / total as f32).clamp(0.0, 1.0)
            };
            let overall = 0.12 + frac * 0.56;
            let label = if name.is_empty() {
                "核心程序解压完成".to_string()
            } else {
                format!("正在写入 {name}")
            };
            emit(&mut on_progress, InstallPhase::Extracting, overall, &label);
        });
    if let Err(err) = extract_result {
        drop(std::fs::remove_dir_all(&staged));
        return Err(err);
    }

    if let Ok(self_exe) = std::env::current_exe()
        && self_exe.is_file()
    {
        let uninstall_dst = staged.join(UNINSTALL_EXE_NAME);
        if !uninstall_dst.exists() {
            drop(std::fs::copy(&self_exe, &uninstall_dst));
        }
    }

    emit(
        &mut on_progress,
        InstallPhase::InstallingRuntime,
        0.72,
        "正在检查系统 VC++ 运行库…",
    );
    let runtime_temp = parent.join(".Ranga.setup-tmp");
    let vcpp_res = win::ensure_vc_redist_x64(&runtime_temp, opts.proxy_url.as_deref(), |msg| {
        emit(&mut on_progress, InstallPhase::InstallingRuntime, 0.78, msg);
    });
    drop(std::fs::remove_dir_all(&runtime_temp));
    if let Err(err) = vcpp_res {
        drop(std::fs::remove_dir_all(&staged));
        return Err(err);
    }

    emit(
        &mut on_progress,
        InstallPhase::Registering,
        0.86,
        "正在部署文件并写入安装回执…",
    );
    if let Err(err) = swap_staged_into_root(&install_dir, &staged) {
        drop(std::fs::remove_dir_all(&staged));
        return Err(err);
    }

    let receipt = InstallReceipt {
        product: PRODUCT_NAME.to_string(),
        version: opts.version.clone(),
        channel: opts.channel.clone(),
        install_dir: install_dir.clone(),
        installed_at_unix: now_unix_secs(),
        desktop_shortcut: opts.desktop_shortcut,
    };
    write_receipt(&install_dir, &receipt)?;

    if opts.register_system {
        emit(
            &mut on_progress,
            InstallPhase::Registering,
            0.94,
            "正在创建快捷方式与卸载入口…",
        );
        win::register_windows_install(&install_dir, &opts.version, opts.desktop_shortcut)?;
    }

    emit(
        &mut on_progress,
        InstallPhase::Finished,
        1.0,
        "Ranga 已安装就绪",
    );
    Ok(receipt)
}

/// Uninstalls Ranga from `opts.install_dir`, optionally retaining `models/`.
pub fn uninstall_from_dir(
    opts: &UninstallOptions,
    mut on_progress: impl FnMut(InstallProgress),
) -> Result<(), InstallError> {
    emit(
        &mut on_progress,
        InstallPhase::StoppingRunning,
        0.15,
        "正在停止运行中的 Ranga…",
    );
    win::stop_running_app_in_dir(&opts.install_dir, Duration::from_secs(5));

    if opts.register_system {
        emit(
            &mut on_progress,
            InstallPhase::Registering,
            0.40,
            "正在移除快捷方式与系统卸载项…",
        );
        win::unregister_windows_install(&opts.install_dir);
    }

    emit(
        &mut on_progress,
        InstallPhase::Registering,
        0.70,
        "正在清理程序文件…",
    );

    if opts.install_dir.is_dir() {
        let entries = std::fs::read_dir(&opts.install_dir).map_err(|source| InstallError::Io {
            path: opts.install_dir.clone(),
            source,
        })?;
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            if !opts.remove_models && name == "models" {
                continue;
            }
            if path.is_dir() {
                drop(std::fs::remove_dir_all(&path));
            } else {
                remove_file_with_retry(&path);
            }
        }
        let keep_models = !opts.remove_models && opts.install_dir.join("models").exists();
        if !keep_models {
            remove_dir_with_retry(&opts.install_dir);
        }
    }

    emit(
        &mut on_progress,
        InstallPhase::Finished,
        1.0,
        if opts.remove_models || !opts.install_dir.join("models").exists() {
            "Ranga 已完整卸载并清理全部安装文件"
        } else {
            "Ranga 已卸载（已保留 models 目录）"
        },
    );
    Ok(())
}

/// Relocates an in-directory uninstaller executable to `%TEMP%` so it can delete
/// `install_dir\uninstall.exe` cleanly without spawning any console `cmd` or `ping` window.
/// Returns `Ok(true)` when a relocated child process was spawned and the caller should exit.
pub fn relocate_uninstaller_if_needed(
    install_dir: &Path,
    extra_args: &[String],
) -> Result<bool, InstallError> {
    let Ok(self_exe) = std::env::current_exe() else {
        return Ok(false);
    };
    let in_target_dir = self_exe
        .parent()
        .is_some_and(|parent| paths_equivalent(parent, install_dir));
    if !in_target_dir {
        return Ok(false);
    }

    let temp_dir = std::env::temp_dir();
    cleanup_stale_temp_uninstallers(&temp_dir);
    let temp_exe = temp_dir.join(format!("ranga-uninstaller-{}.exe", std::process::id()));
    std::fs::copy(&self_exe, &temp_exe).map_err(|source| InstallError::Io {
        path: temp_exe.clone(),
        source,
    })?;

    let mut args = vec![
        "--uninstall".to_string(),
        "--dir".to_string(),
        install_dir.to_string_lossy().into_owned(),
        "--relocated".to_string(),
        std::process::id().to_string(),
    ];
    args.extend_from_slice(extra_args);
    win::spawn_detached(&temp_exe, Some(&temp_dir), &args)?;
    Ok(true)
}

fn cleanup_stale_temp_uninstallers(temp_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(temp_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let text = name.to_string_lossy();
        if text == "ranga-uninstaller.exe"
            || (text.starts_with("ranga-uninstaller-") && text.ends_with(".exe"))
        {
            drop(std::fs::remove_file(entry.path()));
        }
    }
}

fn paths_equivalent(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => a == b,
    }
}

fn remove_file_with_retry(path: &Path) {
    for _ in 0..20 {
        if std::fs::remove_file(path).is_ok() || !path.exists() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn remove_dir_with_retry(dir: &Path) {
    for _ in 0..20 {
        if std::fs::remove_dir_all(dir).is_ok() || !dir.exists() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Checks whether a pre-existing `models/` folder lives in `install_dir`.
#[must_use]
pub fn has_existing_models(install_dir: &Path) -> bool {
    install_dir.join("models").is_dir()
}

/// Launches the installed `manga-ui.exe` inside `install_dir`.
pub fn launch_installed_app(install_dir: &Path) -> Result<(), InstallError> {
    let exe = install_dir.join(UI_EXE_NAME);
    win::spawn_detached(&exe, Some(install_dir), &[])
}

fn verify_writable_dir(dir: &Path) -> Result<(), InstallError> {
    let probe = dir.join(format!(".ranga-write-probe-{}", std::process::id()));
    std::fs::write(&probe, b"ok").map_err(|source| InstallError::Io {
        path: probe.clone(),
        source,
    })?;
    drop(std::fs::remove_file(probe));
    Ok(())
}

fn emit(
    on_progress: &mut impl FnMut(InstallProgress),
    phase: InstallPhase,
    progress: f32,
    detail: &str,
) {
    on_progress(InstallProgress {
        phase,
        progress: progress.clamp(0.0, 1.0),
        detail: detail.to_string(),
    });
}
