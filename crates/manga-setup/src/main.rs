//! Lightweight Mac-style Windows installer and uninstaller for Ranga.

#![forbid(unsafe_code)]
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod state;
mod views;

use std::time::Duration;

use manga_install::InstallOptions;
use manga_install::UninstallOptions;
use manga_install::default_install_dir;
use manga_install::install_from_payload;
use manga_install::launch_installed_app;
use manga_install::relocate_uninstaller_if_needed;
use manga_install::uninstall_from_dir;
use manga_install::win;
use rune::App;
use rune::AppSpec;
use rune::ColorScheme;

use state::SetupArgs;
use state::SetupState;

pub(crate) const LOGO: &[u8] = include_bytes!("../../manga-ui/assets/logo.png");
pub(crate) const PAYLOAD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/payload.zip"));

fn main() {
    let args = SetupArgs::from_env();
    if args.uninstall && args.relocated_from_pid.is_none() && !args.headless_probe {
        let target_dir = args.custom_dir.clone().unwrap_or_else(default_install_dir);
        let mut forward = Vec::new();
        if args.silent {
            forward.push("--silent".to_string());
        }
        if !args.register_system {
            forward.push("--no-register".to_string());
        }
        if args.remove_models {
            forward.push("--remove-models".to_string());
        }
        match relocate_uninstaller_if_needed(&target_dir, &forward) {
            Ok(true) => std::process::exit(0),
            Ok(false) => {}
            Err(err) => {
                eprintln!("无法将卸载程序迁移至临时目录: {err}");
            }
        }
    }

    if let Some(pid) = args.relocated_from_pid
        && pid != 0
    {
        let _exited = win::wait_for_pid_exit(pid, Duration::from_secs(10));
    }

    if args.silent {
        let code = run_silent(&args);
        std::process::exit(code);
    }

    if let Err(error) = rune::set_app_icon(LOGO) {
        eprintln!("无法设置安装程序图标: {error}");
    }

    let spec = AppSpec::<SetupState> {
        min_size: Some((520.0, 440.0)),
        scenes: &[
            ("installing", |s| s.load_installing_scene()),
            ("done", |s| s.load_done_scene()),
            ("uninstall", |s| s.load_uninstall_scene()),
        ],
        fonts: rune_theme_opencode::FONTS,
        families: rune_theme_opencode::FAMILIES,
        ..AppSpec::new(
            "安装 Ranga",
            (560.0, 470.0),
            SetupState::default,
            views::build_view,
        )
    };
    let app = App::new(spec)
        .color_scheme(ColorScheme::Light)
        .titlebar(rune::Titlebar::new(views::TITLEBAR_HEIGHT).controls(false));
    let handle = app.handle();
    let args_for_init = args.clone();
    app.init(move || SetupState::new(Some(handle.clone()), args_for_init))
        .run();
}

fn run_silent(args: &SetupArgs) -> i32 {
    let target_dir = args.custom_dir.clone().unwrap_or_else(default_install_dir);
    if args.uninstall {
        let opts = UninstallOptions {
            install_dir: target_dir,
            remove_models: args.remove_models,
            register_system: args.register_system,
        };
        if let Err(err) = uninstall_from_dir(&opts, |ev| {
            println!(
                "[{:>3}%] {}",
                (ev.progress * 100.0).round() as u32,
                ev.detail
            );
        }) {
            eprintln!("静默卸载失败: {err}");
            return 1;
        }
        return 0;
    }

    let opts = InstallOptions {
        install_dir: target_dir.clone(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        channel: "stable".to_string(),
        desktop_shortcut: args.desktop_shortcut.unwrap_or(false),
        register_system: args.register_system,
        proxy_url: None,
    };
    if let Err(err) = install_from_payload(PAYLOAD, &opts, |ev| {
        println!(
            "[{:>3}%] {}",
            (ev.progress * 100.0).round() as u32,
            ev.detail
        );
    }) {
        eprintln!("静默安装失败: {err}");
        return 1;
    }
    if args.launch_after == Some(true)
        && let Err(err) = launch_installed_app(&target_dir)
    {
        eprintln!("安装成功但启动失败: {err}");
        return 1;
    }
    0
}
