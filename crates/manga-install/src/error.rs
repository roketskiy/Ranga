//! Error type for installation, uninstall, and atomic update operations.

use std::path::PathBuf;

/// Recoverable failure during installation, uninstallation, or atomic update.
#[must_use]
#[derive(Debug, thiserror::Error)]
pub enum InstallError {
    #[error("文件系统操作失败 ({path}): {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("压缩包读取或解压失败: {0}")]
    Archive(String),

    #[error("网络请求或下载失败 ({url}): {reason}")]
    Network { url: String, reason: String },

    #[error("完整性校验失败: {0}")]
    Integrity(String),

    #[error("Windows 系统集成失败: {0}")]
    System(String),

    #[error("安装包内不含应用文件，请通过打包脚本传入有效负载后重新编译")]
    EmptyPayload,

    #[error("操作已取消")]
    Cancelled,
}
