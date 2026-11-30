//! Native GPU desktop workbench entrypoint built on `anomalyco/rune`.

#![forbid(unsafe_code)]
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod log;
mod state;
mod views;

use rune::App;
use rune::AppSpec;
use rune::ColorScheme;

use state::WorkbenchState;

fn main() {
    let spec = AppSpec::<WorkbenchState> {
        min_size: Some((1120.0, 400.0)),
        scenes: &[("demo", |s| s.load_demo_scene())],
        fonts: rune_theme_opencode::FONTS,
        families: rune_theme_opencode::FAMILIES,
        on_key: Some(views::on_key),
        ..AppSpec::new("Ranga · 日漫自动翻译工作台", (1400.0, 900.0), WorkbenchState::default, views::build_view)
    };
    let app = App::new(spec)
        .color_scheme(ColorScheme::Light)
        .titlebar(rune::Titlebar::new(views::TITLEBAR_HEIGHT).controls(false))
        .on_close(|state, _| state.cleanup_on_exit())
        .on_quit(|state, _| state.cleanup_on_exit());
    let handle = app.handle();
    app.init(move || WorkbenchState::new(Some(handle))).run();
}
