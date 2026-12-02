//! Installation receipt (`install.json`), canonical paths, and installed-copy detection.

use std::path::Path;
use std::path::PathBuf;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use serde::Deserialize;
use serde::Serialize;

use crate::error::InstallError;

/// Product display name used in shortcuts and Windows Apps & features.
pub const PRODUCT_NAME: &str = "Ranga";
/// Main desktop UI binary filename.
pub const UI_EXE_NAME: &str = "manga-ui.exe";
/// CLI binary filename.
pub const CLI_EXE_NAME: &str = "manga-cli.exe";
/// Uninstaller binary filename stored inside the managed install folder.
pub const UNINSTALL_EXE_NAME: &str = "uninstall.exe";
/// Installation receipt marker written beside `manga-ui.exe`.
pub const INSTALL_RECEIPT_FILE: &str = "install.json";

/// Persistent installation metadata identifying a managed Ranga installation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallReceipt {
    pub product: String,
    pub version: String,
    pub channel: String,
    pub install_dir: PathBuf,
    pub installed_at_unix: u64,
    pub desktop_shortcut: bool,
}

/// Default per-user installation directory (`%LOCALAPPDATA%\Programs\Ranga`) needing no elevation.
#[must_use]
pub fn default_install_dir() -> PathBuf {
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app_data.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("Programs").join(PRODUCT_NAME);
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("AppData")
                .join("Local")
                .join("Programs")
                .join(PRODUCT_NAME);
        }
    }
    PathBuf::from(r"C:\Ranga")
}

/// Cache folder for downloaded update archives and the external apply helper.
#[must_use]
pub fn updates_cache_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("RANGA_UPDATES_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app_data.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(PRODUCT_NAME)
                .join("Cache")
                .join("Updates");
        }
    }
    std::env::temp_dir().join("Ranga-Updates")
}

/// Returns the running executable's directory, if resolvable.
#[must_use]
pub fn current_exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
}

/// Returns `true` when `dir` holds an installation receipt from the setup program.
#[must_use]
pub fn is_installed_copy(dir: &Path) -> bool {
    dir.join(INSTALL_RECEIPT_FILE).is_file()
}

/// Reads `install.json` from `dir`, returning `None` if absent or unreadable.
#[must_use]
pub fn read_receipt(dir: &Path) -> Option<InstallReceipt> {
    let raw = std::fs::read_to_string(dir.join(INSTALL_RECEIPT_FILE)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Writes `receipt` atomically into `dir/install.json`.
pub fn write_receipt(dir: &Path, receipt: &InstallReceipt) -> Result<(), InstallError> {
    std::fs::create_dir_all(dir).map_err(|source| InstallError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let path = dir.join(INSTALL_RECEIPT_FILE);
    let tmp = dir.join("install.json.tmp");
    let json = serde_json::to_string_pretty(receipt)
        .map_err(|e| InstallError::System(format!("序列化安装回执失败: {e}")))?;
    std::fs::write(&tmp, json).map_err(|source| InstallError::Io {
        path: tmp.clone(),
        source,
    })?;
    if path.exists() {
        drop(std::fs::remove_file(&path));
    }
    std::fs::rename(&tmp, &path).map_err(|source| InstallError::Io { path, source })?;
    Ok(())
}

/// Current Unix epoch seconds.
#[must_use]
pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
