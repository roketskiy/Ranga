//! Native GPU desktop workbench entrypoint built on `anomalyco/rune`.

#![forbid(unsafe_code)]

mod state;
mod views;

use rune::App;
use rune::AppSpec;

use state::WorkbenchState;

fn main() {
    let spec = AppSpec::<WorkbenchState> {
        scenes: &[("demo", |s| s.load_demo_scene())],
        ..AppSpec::new("Ranga · 日漫自动翻译工作台", (1380.0, 880.0), WorkbenchState::default, views::build_view)
    };
    let app = App::new(spec);
    let handle = app.handle();
    app.init(move || WorkbenchState::new(Some(handle))).run();
}
