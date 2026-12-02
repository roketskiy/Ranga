//! Atomic directory swap on the same NTFS volume with `models/` preservation and rollback.

use std::path::Path;
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

use crate::error::InstallError;
use crate::receipt::UNINSTALL_EXE_NAME;

const QUICK_RETRIES: u32 = 40;
const SLOW_RETRIES: u32 = 60;

/// Atomically replaces `root` with `staged`, preserving `root/models` and rolling back on error.
///
/// Both `root` and `staged` must reside under the same parent folder (same filesystem volume) so
/// folder renames are atomic metadata operations.
pub fn swap_staged_into_root(root: &Path, staged: &Path) -> Result<(), InstallError> {
    if !staged.is_dir() {
        return Err(InstallError::Io {
            path: staged.to_path_buf(),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "staged directory missing"),
        });
    }
    let Some(parent) = root.parent() else {
        return Err(InstallError::System(format!(
            "安装目录 {} 缺少父目录，无法执行原子替换",
            root.display()
        )));
    };
    std::fs::create_dir_all(parent).map_err(|source| InstallError::Io {
        path: parent.to_path_buf(),
        source,
    })?;

    if !root.exists() {
        return rename_with_retry(staged, root);
    }

    let pid = std::process::id();
    let old_root = unique_old_dir(parent, root, pid);
    rename_with_retry(root, &old_root)?;

    if let Err(err) = rename_with_retry(staged, root) {
        drop(rename_with_retry(&old_root, root));
        return Err(err);
    }

    let old_models = old_root.join("models");
    let new_models = root.join("models");
    if old_models.is_dir() {
        if !new_models.exists() {
            if let Err(err) = rename_with_retry(&old_models, &new_models) {
                let rollback_staged = staged;
                drop(rename_with_retry(root, rollback_staged));
                drop(rename_with_retry(&old_root, root));
                return Err(err);
            }
        } else {
            merge_missing_entries(&old_models, &new_models)?;
        }
    }

    let old_uninstall = old_root.join(UNINSTALL_EXE_NAME);
    let new_uninstall = root.join(UNINSTALL_EXE_NAME);
    if old_uninstall.is_file()
        && !new_uninstall.exists()
        && std::fs::rename(&old_uninstall, &new_uninstall).is_err()
    {
        drop(std::fs::copy(&old_uninstall, &new_uninstall));
    }

    drop(std::fs::remove_dir_all(&old_root));
    Ok(())
}

/// Renames `from` to `to`, retrying briefly if Windows Defender or a shutting process holds handles.
pub fn rename_with_retry(from: &Path, to: &Path) -> Result<(), InstallError> {
    let total_tries = QUICK_RETRIES + SLOW_RETRIES;
    for attempt in 0..total_tries {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(err) if attempt + 1 < total_tries => {
                let delay = if attempt < QUICK_RETRIES {
                    Duration::from_millis(25)
                } else {
                    Duration::from_millis(200)
                };
                thread::sleep(delay);
                let _last = err;
            }
            Err(source) => {
                return Err(InstallError::Io {
                    path: to.to_path_buf(),
                    source,
                });
            }
        }
    }
    unreachable!("retry loop returns on final attempt")
}

fn unique_old_dir(parent: &Path, root: &Path, pid: u32) -> PathBuf {
    let base_name = root.file_name().and_then(|n| n.to_str()).unwrap_or("Ranga");
    for seq in 0u32..1000 {
        let candidate = parent.join(format!(".{base_name}.old-{pid}-{seq}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    parent.join(format!(".{base_name}.old-{pid}-final"))
}

fn merge_missing_entries(src_dir: &Path, dst_dir: &Path) -> Result<(), InstallError> {
    let entries = std::fs::read_dir(src_dir).map_err(|source| InstallError::Io {
        path: src_dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| InstallError::Io {
            path: src_dir.to_path_buf(),
            source,
        })?;
        let src_path = entry.path();
        let dst_path = dst_dir.join(entry.file_name());
        if !dst_path.exists() {
            rename_with_retry(&src_path, &dst_path)?;
        } else if src_path.is_dir() && dst_path.is_dir() {
            merge_missing_entries(&src_path, &dst_path)?;
        }
    }
    Ok(())
}
