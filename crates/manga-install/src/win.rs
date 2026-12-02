//! Windows system integration: VC++ 2015–2022 detection/install, shortcuts, registry, and processes.

use std::fs::File;
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::process::Stdio;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use crate::error::InstallError;
use crate::receipt::PRODUCT_NAME;
use crate::receipt::UI_EXE_NAME;
use crate::receipt::UNINSTALL_EXE_NAME;

const VC_REDIST_X64_URL: &str = "https://aka.ms/vs/17/release/vc_redist.x64.exe";
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const DETACHED_PROCESS: u32 = 0x0000_0008;
const UNINSTALL_REG_SUBKEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Ranga";

/// Checks whether Microsoft Visual C++ 2015–2022 Redistributable (x64) is present on the host.
#[must_use]
pub fn is_vc_redist_x64_installed() -> bool {
    #[cfg(windows)]
    {
        let sys32 = Path::new(r"C:\Windows\System32");
        let dlls_ready = sys32.join("vcruntime140.dll").is_file()
            && sys32.join("vcruntime140_1.dll").is_file()
            && sys32.join("msvcp140.dll").is_file();
        if dlls_ready {
            return true;
        }
        for subkey in [
            r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64",
            r"SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\x64",
        ] {
            if let Ok(key) = windows_registry::LOCAL_MACHINE.open(subkey)
                && key.get_u32("Installed").unwrap_or(0) == 1
            {
                return true;
            }
        }
        false
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// Downloads and silently installs VC++ 2015–2022 Redistributable (x64) if missing.
pub fn ensure_vc_redist_x64(
    temp_dir: &Path,
    proxy_url: Option<&str>,
    mut on_status: impl FnMut(&str),
) -> Result<(), InstallError> {
    if is_vc_redist_x64_installed() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        std::fs::create_dir_all(temp_dir).map_err(|source| InstallError::Io {
            path: temp_dir.to_path_buf(),
            source,
        })?;
        let installer_exe = temp_dir.join("vc_redist.x64.exe");
        if !installer_exe.is_file() {
            on_status("正在下载 Microsoft VC++ 运行库…");
            download_small_file(VC_REDIST_X64_URL, &installer_exe, proxy_url)?;
        }
        on_status("正在安装 Microsoft VC++ 运行库…");
        let mut cmd = Command::new(&installer_exe);
        configure_hidden_command(&mut cmd);
        let status = cmd
            .args(["/install", "/quiet", "/norestart"])
            .status()
            .map_err(|e| InstallError::System(format!("启动 VC++ 安装程序失败: {e}")))?;
        let code = status.code().unwrap_or(-1);
        // 0 = success, 3010 = reboot required (runtime already usable), 1638 = newer already installed.
        if code != 0 && code != 3010 && code != 1638 {
            return Err(InstallError::System(format!(
                "VC++ 运行库安装返回错误码 {code}，请以管理员身份运行安装器或手动安装 Microsoft VC++ 2015-2022 x64"
            )));
        }
        drop(std::fs::remove_file(&installer_exe));
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (temp_dir, proxy_url);
        on_status("非 Windows 环境跳过 VC++ 检测");
        Ok(())
    }
}

/// Registers Start Menu shortcut, optional Desktop shortcut, and per-user Apps & features entry.
pub fn register_windows_install(
    install_dir: &Path,
    version: &str,
    create_desktop_shortcut: bool,
) -> Result<(), InstallError> {
    #[cfg(windows)]
    {
        let exe = install_dir.join(UI_EXE_NAME);
        let uninstall = install_dir.join(UNINSTALL_EXE_NAME);
        write_uninstall_registry(install_dir, version, &exe, &uninstall)?;

        let start_menu = start_menu_shortcut_path();
        if let Some(path) = start_menu {
            create_shortcut(&path, &exe, install_dir, "Ranga 日漫自动翻译工作台")?;
        }
        if create_desktop_shortcut && let Some(path) = desktop_shortcut_path() {
            create_shortcut(&path, &exe, install_dir, "Ranga 日漫自动翻译工作台")?;
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (install_dir, version, create_desktop_shortcut);
        Ok(())
    }
}

/// Updates only the registered `DisplayVersion` after an in-place atomic update.
pub fn refresh_registered_version(install_dir: &Path, version: &str) -> Result<(), InstallError> {
    #[cfg(windows)]
    {
        let exe = install_dir.join(UI_EXE_NAME);
        let uninstall = install_dir.join(UNINSTALL_EXE_NAME);
        write_uninstall_registry(install_dir, version, &exe, &uninstall)
    }
    #[cfg(not(windows))]
    {
        let _ = (install_dir, version);
        Ok(())
    }
}

/// Removes Start Menu/Desktop shortcuts and per-user Apps & features registry key.
pub fn unregister_windows_install(install_dir: &Path) {
    #[cfg(windows)]
    {
        if let Some(path) = start_menu_shortcut_path()
            && path.exists()
        {
            drop(std::fs::remove_file(path));
        }
        if let Some(path) = desktop_shortcut_path()
            && path.exists()
        {
            drop(std::fs::remove_file(path));
        }
        drop(windows_registry::CURRENT_USER.remove_tree(UNINSTALL_REG_SUBKEY));
        let _ = install_dir;
    }
    #[cfg(not(windows))]
    {
        let _ = install_dir;
    }
}

/// Requests any running Ranga GUI or `llama-server` processes in `install_dir` to close.
pub fn stop_running_app_in_dir(install_dir: &Path, wait_timeout: Duration) {
    #[cfg(windows)]
    {
        let _ = install_dir;
        for image in [UI_EXE_NAME, "llama-server.exe"] {
            let mut cmd = Command::new("taskkill");
            configure_hidden_command(&mut cmd);
            drop(cmd.args(["/IM", image, "/T"]).output());
        }
        let deadline = Instant::now() + wait_timeout;
        while Instant::now() < deadline {
            if !is_image_running(UI_EXE_NAME) {
                return;
            }
            thread::sleep(Duration::from_millis(120));
        }
        let mut force = Command::new("taskkill");
        configure_hidden_command(&mut force);
        drop(force.args(["/F", "/IM", UI_EXE_NAME, "/T"]).output());
        thread::sleep(Duration::from_millis(250));
    }
    #[cfg(not(windows))]
    {
        let _ = (install_dir, wait_timeout);
    }
}

/// Polls until `pid` has exited, up to `timeout`.
pub fn wait_for_pid_exit(pid: u32, timeout: Duration) -> bool {
    if pid == 0 {
        return true;
    }
    #[cfg(windows)]
    {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if !is_pid_running(pid) {
                return true;
            }
            thread::sleep(Duration::from_millis(80));
        }
        false
    }
    #[cfg(not(windows))]
    {
        let _ = (pid, timeout);
        true
    }
}

/// Launches `exe` detached with optional arguments and no console window.
pub fn spawn_detached(exe: &Path, cwd: Option<&Path>, args: &[String]) -> Result<(), InstallError> {
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
    }
    cmd.spawn()
        .map(|_| ())
        .map_err(|e| InstallError::System(format!("启动 {} 失败: {e}", exe.display())))
}

/// Spawns a tiny background `cmd.exe` command that deletes remaining files in `dir` after exit.
pub fn schedule_dir_cleanup_after_exit(dir: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let escaped = dir.to_string_lossy().replace('"', "");
        let script = format!("ping 127.0.0.1 -n 3 > nul & rmdir /s /q \"{escaped}\"");
        let mut cmd = Command::new("cmd.exe");
        cmd.args(["/C", &script])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
        drop(cmd.spawn());
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
    }
}

#[cfg(windows)]
fn configure_hidden_command(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    cmd.creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
}

#[cfg(windows)]
fn is_image_running(image: &str) -> bool {
    let mut cmd = Command::new("tasklist");
    configure_hidden_command(&mut cmd);
    let filter = format!("IMAGENAME eq {image}");
    let Ok(out) = cmd.args(["/FI", &filter, "/FO", "CSV", "/NH"]).output() else {
        return false;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    text.to_ascii_lowercase()
        .contains(&image.to_ascii_lowercase())
}

#[cfg(windows)]
fn is_pid_running(pid: u32) -> bool {
    let mut cmd = Command::new("tasklist");
    configure_hidden_command(&mut cmd);
    let filter = format!("PID eq {pid}");
    let Ok(out) = cmd.args(["/FI", &filter, "/FO", "CSV", "/NH"]).output() else {
        return false;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let needle = format!("\"{pid}\"");
    text.contains(&needle)
}

#[cfg(windows)]
fn write_uninstall_registry(
    install_dir: &Path,
    version: &str,
    exe: &Path,
    uninstall_exe: &Path,
) -> Result<(), InstallError> {
    let key = windows_registry::CURRENT_USER
        .create(UNINSTALL_REG_SUBKEY)
        .map_err(|e| InstallError::System(format!("写入卸载注册表失败: {e}")))?;
    let install_str = install_dir.to_string_lossy().into_owned();
    let icon_str = exe.to_string_lossy().into_owned();
    let uninstall_cmd = format!("\"{}\" --uninstall", uninstall_exe.display());

    key.set_string("DisplayName", PRODUCT_NAME)
        .map_err(|e| InstallError::System(format!("写入 DisplayName 失败: {e}")))?;
    key.set_string("DisplayVersion", version)
        .map_err(|e| InstallError::System(format!("写入 DisplayVersion 失败: {e}")))?;
    key.set_string("Publisher", "Ranga")
        .map_err(|e| InstallError::System(format!("写入 Publisher 失败: {e}")))?;
    key.set_string("InstallLocation", install_str)
        .map_err(|e| InstallError::System(format!("写入 InstallLocation 失败: {e}")))?;
    key.set_string("DisplayIcon", icon_str)
        .map_err(|e| InstallError::System(format!("写入 DisplayIcon 失败: {e}")))?;
    key.set_string("UninstallString", uninstall_cmd)
        .map_err(|e| InstallError::System(format!("写入 UninstallString 失败: {e}")))?;
    key.set_u32("NoModify", 1)
        .map_err(|e| InstallError::System(format!("写入 NoModify 失败: {e}")))?;
    key.set_u32("NoRepair", 1)
        .map_err(|e| InstallError::System(format!("写入 NoRepair 失败: {e}")))?;
    Ok(())
}

#[cfg(windows)]
fn create_shortcut(
    lnk_path: &Path,
    target_exe: &Path,
    working_dir: &Path,
    description: &str,
) -> Result<(), InstallError> {
    if let Some(parent) = lnk_path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| InstallError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let esc = |p: &Path| p.to_string_lossy().replace('\'', "''");
    let desc = description.replace('\'', "''");
    let script = format!(
        "$ws = New-Object -ComObject WScript.Shell; \
         $s = $ws.CreateShortcut('{}'); \
         $s.TargetPath = '{}'; \
         $s.WorkingDirectory = '{}'; \
         $s.IconLocation = '{},0'; \
         $s.Description = '{}'; \
         $s.Save()",
        esc(lnk_path),
        esc(target_exe),
        esc(working_dir),
        esc(target_exe),
        desc
    );
    let mut cmd = Command::new("powershell.exe");
    configure_hidden_command(&mut cmd);
    let out = cmd
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .output()
        .map_err(|e| InstallError::System(format!("创建快捷方式失败: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(InstallError::System(format!(
            "创建快捷方式 {} 失败: {stderr}",
            lnk_path.display()
        )));
    }
    Ok(())
}

#[cfg(windows)]
fn start_menu_shortcut_path() -> Option<PathBuf> {
    let appdata = std::env::var("APPDATA").ok()?;
    Some(
        PathBuf::from(appdata)
            .join("Microsoft")
            .join("Windows")
            .join("Start Menu")
            .join("Programs")
            .join("Ranga.lnk"),
    )
}

#[cfg(windows)]
fn desktop_shortcut_path() -> Option<PathBuf> {
    let profile = std::env::var("USERPROFILE").ok()?;
    Some(PathBuf::from(profile).join("Desktop").join("Ranga.lnk"))
}

#[cfg(windows)]
fn download_small_file(
    url: &str,
    dest: &Path,
    proxy_url: Option<&str>,
) -> Result<(), InstallError> {
    let mut attempts: Vec<Option<&str>> = Vec::new();
    if let Some(p) = proxy_url.filter(|p| !p.trim().is_empty()) {
        attempts.push(Some(p.trim()));
    }
    attempts.push(None);

    let mut last_err = String::from("未知网络错误");
    for candidate_proxy in attempts {
        let mut builder = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_body(Some(Duration::from_secs(180)));
        if let Some(proxy_str) = candidate_proxy
            && let Ok(proxy) = ureq::Proxy::new(proxy_str)
        {
            builder = builder.proxy(Some(proxy));
        }
        let agent = ureq::Agent::new_with_config(builder.build());
        match agent
            .get(url)
            .header("User-Agent", "Ranga-Setup/1.0")
            .call()
        {
            Ok(resp) => {
                let tmp = dest.with_extension("tmp");
                let mut reader = resp.into_body().into_reader();
                let mut out = File::create(&tmp).map_err(|source| InstallError::Io {
                    path: tmp.clone(),
                    source,
                })?;
                let mut buf = vec![0u8; 64 * 1024];
                loop {
                    let n = reader.read(&mut buf).map_err(|e| InstallError::Network {
                        url: url.to_string(),
                        reason: e.to_string(),
                    })?;
                    if n == 0 {
                        break;
                    }
                    out.write_all(&buf[..n])
                        .map_err(|source| InstallError::Io {
                            path: tmp.clone(),
                            source,
                        })?;
                }
                out.flush().map_err(|source| InstallError::Io {
                    path: tmp.clone(),
                    source,
                })?;
                drop(out);
                if dest.exists() {
                    drop(std::fs::remove_file(dest));
                }
                std::fs::rename(&tmp, dest).map_err(|source| InstallError::Io {
                    path: dest.to_path_buf(),
                    source,
                })?;
                return Ok(());
            }
            Err(err) => {
                last_err = err.to_string();
            }
        }
    }

    Err(InstallError::Network {
        url: url.to_string(),
        reason: last_err,
    })
}
