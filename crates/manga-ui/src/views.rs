//! OpenCode Rune-style workbench views for Ranga.

use std::sync::OnceLock;

use manga_core::ArchiveFormat;
use manga_core::BubbleKind;
use manga_core::PageStage;
use manga_core::TextOrientation;
use rune::Color;
use rune::Cx;
use rune::El;
use rune::FileDialogOptions;
use rune::Icon;
use rune::Key;
use rune::KeyEvent;
use rune::Pixels;
use rune::ScrollSpec;
use rune::Spring;
use rune::SurfaceFit;
use rune::TextEdit;
use rune::TextStyle;
use rune::Tx;
use rune::col;
use rune::el;
use rune::icon;
use rune::row;
use rune::spacer;
use rune::text;
use rune_kit::Badge;
use rune_kit::BadgeVariant;
use rune_kit::Button;
use rune_kit::ButtonVariant;
use rune_kit::Card;
use rune_kit::ControlSize;
use rune_kit::Divider;
use rune_kit::IconButton;
use rune_kit::IconButtonVariant;
use rune_kit::Kit;
use rune_kit::Loader;
use rune_kit::Placement;
use rune_kit::Progress;
use rune_kit::ProgressCircle;
use rune_kit::Select;
use rune_kit::Spinner;
use rune_kit::Switch;
use rune_kit::TextInput;
use rune_kit::shell;
use rune_kit::shell::PaneMotion;
use rune_kit::shell::RowStatus;
use rune_kit::shell::Sidebar;
use rune_kit::shell::SidebarRow;
use rune_kit::shell::SidebarSection;
use rune_kit::shell::SplitView;
use rune_kit::shell::TOOLBAR_HEIGHT;
use rune_kit::shell::Toolbar;
use rune_theme_opencode::icons as oc;

use crate::state::EngineKind;
use crate::state::PreviewMode;
use crate::state::SettingsCategory;
use crate::state::SingleStage;
use crate::state::WorkbenchState;

pub(crate) const TITLEBAR_HEIGHT: f32 = 38.0;

static MAXIMIZE: Icon = Icon {
    name: "maximize-window",
    view: 16.0,
    body: r#"<rect x="3.5" y="3.5" width="9" height="9" rx="0.5" stroke="currentColor" fill="none"/>"#,
};
static RESTORE: Icon = Icon {
    name: "restore-window",
    view: 16.0,
    body: r#"<path d="M6.5 5.5V3.5H12.5V9.5H10.5M3.5 5.5H10.5V12.5H3.5Z" stroke="currentColor" fill="none" stroke-linejoin="round"/>"#,
};

/// Global keyboard shortcuts matching the OpenCode desktop shell.
pub fn on_key(s: &mut WorkbenchState, ev: &KeyEvent, _tx: &mut Tx) -> bool {
    if ev.key == Key::Escape && s.settings_open {
        s.settings_open = false;
        s.settings_engine_menu_open = false;
        return true;
    }
    if shell::is_sidebar_toggle(ev) {
        s.sidebar_pane.toggle();
        return true;
    }
    if ev.is_command('i') && ev.mods.alt {
        s.inspector_pane.toggle();
        return true;
    }
    false
}

/// Builds the OpenCode Rune-styled three-pane light workbench.
pub fn build_view(state: &WorkbenchState, cx: &mut Cx<WorkbenchState>) -> El {
    let mut kit = rune_theme_opencode::kit(false).clone();
    kit.c.bg_deep = kit.c.bg_base;
    let k = &kit;
    let c = &k.c;

    if state.settings_open {
        let mut menus = Vec::new();
        let settings = build_settings_screen(state, k, &mut menus);
        return el()
            .key("settings-root")
            .w_full()
            .h_full()
            .fill(c.bg_deep)
            .child(col().w_full().h_full().child(build_titlebar(k, cx.is_maximized())).child(settings))
            .children(menus);
    }

    let sidebar = build_sidebar(state, k);
    let mut menus = Vec::new();
    let main = build_main_pane(state, k, &mut menus);
    let inspector = build_inspector(state, k);
    let toolbar = build_toolbar(state, k, &mut menus);
    let pane_motion = Spring::new(0.28, 0.0);

    let split = SplitView::new(main)
        .sidebar(&state.sidebar_pane, |s: &mut WorkbenchState| &mut s.sidebar_pane, sidebar)
        .inspector(&state.inspector_pane, |s: &mut WorkbenchState| &mut s.inspector_pane, inspector)
        .toolbar(toolbar)
        .toolbar_in_panel()
        .flat_main(true)
        .sidebar_padding(8.0, 8.0)
        .hide_sidebar_toggle()
        .pane_motion(PaneMotion::new().spring(pane_motion))
        .reduced_motion(cx.is_reduced_motion())
        .grip_labels("调整侧边栏宽度", "调整校对栏宽度")
        .build(k);

    let separator = |key, left, right| {
        el().key(key)
            .pin(left, Some(0.0), right, Some(0.0))
            .w(1.0)
            .fill(c.border_strong)
            .motion(pane_motion)
            .a11y_hidden()
    };
    let mut panes = el().w_full().grow(1.0).min_h(0.0).child(split);
    if state.sidebar_pane.is_open() {
        let width = state.sidebar_pane.width();
        panes = panes.child(
            row()
                .key("sidebar-header")
                .absolute(0.0, 0.0)
                .w(width)
                .h(TOOLBAR_HEIGHT)
                .px(16.0)
                .gap(8.0)
                .center_y()
                .motion(pane_motion)
                .child(text("页面").font(k.ty.ui_medium).color(c.text_base))
                .child(spacer())
                .child(text(format!("{} 页", state.project.pages.len())).font(k.ty.mono).color(c.text_faint))
                .child(sidebar_toggle(k, true)),
        ).child(separator("sidebar-divider", Some(width), None));
    }
    if state.inspector_pane.is_open() {
        panes = panes.child(separator("inspector-divider", None, Some(state.inspector_pane.width() - 1.0)));
    }

    let border_color = if state.drop_hover { c.border_focus } else { Color::TRANSPARENT };
    let border_w = if state.drop_hover { 2.0 } else { 0.0 };

    el().key("workbench-root")
        .w_full()
        .h_full()
        .fill(c.bg_deep)
        .border(border_w, border_color)
        .on_drop_hover(|s: &mut WorkbenchState, over, _| {
            s.drop_hover = over;
        })
        .on_drop_files(|s: &mut WorkbenchState, paths, tx| {
            s.drop_hover = false;
            s.import_dropped_paths(paths);
            tx.instant();
        })
        .child(col().w_full().h_full().child(build_titlebar(k, cx.is_maximized())).child(panes))
        .children(menus)
}

fn build_titlebar(k: &Kit, maximized: bool) -> El {
    static LOGO_PIXELS: OnceLock<Pixels> = OnceLock::new();
    let logo = LOGO_PIXELS.get_or_init(|| {
        let image = image::load_from_memory(crate::LOGO)
            .unwrap_or_else(|err| panic!("embedded Ranga logo must be a valid image: {err}"))
            .into_rgba8();
        let image = image::imageops::resize(&image, 24, 24, image::imageops::FilterType::Lanczos3);
        let pixels = Pixels::new();
        pixels.set(image.width(), image.height(), image.into_raw());
        pixels
    });
    let c = &k.c;
    let (maximize_icon, maximize_label) = if maximized {
        (&RESTORE, "还原窗口")
    } else {
        (&MAXIMIZE, "最大化")
    };
    let button = |key, label, glyph: &'static Icon, action: fn(&mut WorkbenchState, &mut Tx)| {
        let close = key == "window-close";
        el().key(key)
            .role("button")
            .label(label)
            .focusable(true)
            .no_window_drag()
            .size(36.0, 25.0)
            .radius(5.0)
            .fill(c.bg_base)
            .border(1.0, c.border_muted)
            .hover_fill(if close { c.danger.fg.alpha(0.12) } else { c.hover })
            .press_fill(c.pressed)
            .center()
            .on_press_tx(action)
            .child(icon(glyph, 16.0).color(c.icon_muted).a11y_hidden())
    };
    row().key("window-titlebar")
        .w_full()
        .h(TITLEBAR_HEIGHT)
        .pl(16.0)
        .pr(9.0)
        .gap(5.0)
        .center_y()
        .window_drag()
        .border_sides([0.0, 0.0, 1.0, 0.0], c.border_muted)
        .child(el().size(24.0, 24.0).pixels_fit(logo, SurfaceFit::Fit).a11y_hidden())
        .child(text("Ranga · 日漫自动翻译工作台").font(k.ty.ui_medium).color(c.text_base))
        .child(spacer())
        .child(button("window-minimize", "最小化", &oc::MINUS, |_, tx| tx.minimize()))
        .child(button("window-maximize", maximize_label, maximize_icon, |_, tx| tx.toggle_maximized()))
        .child(button("window-close", "关闭", &oc::CLOSE, |_, tx| tx.close_window()))
}

fn sidebar_toggle(k: &Kit, open: bool) -> El {
    let label = if open { "隐藏侧边栏" } else { "显示侧边栏" };
    IconButton::new(&shell::SIDEBAR)
        .variant(IconButtonVariant::GhostMuted)
        .control_size(ControlSize::Regular)
        .label(label)
        .help(label)
        .expanded(open)
        .on_press(|s: &mut WorkbenchState| s.sidebar_pane.toggle())
        .build(k)
        .key("sidebar-toggle")
}

fn build_toolbar(state: &WorkbenchState, k: &Kit, menus: &mut Vec<El>) -> Toolbar {
    let preview = Select::new("preview-mode", &PreviewMode::ALL.map(PreviewMode::label))
        .label("预览视图")
        .width(76.0)
        .menu_width(128.0)
        .placement(Placement::BottomStart)
        .current(Some(state.preview_mode.label()))
        .open(state.preview_menu_open)
        .on_toggle(|s: &mut WorkbenchState| s.preview_menu_open = !s.preview_menu_open)
        .on_close(|s: &mut WorkbenchState| s.preview_menu_open = false)
        .on_choose(|s: &mut WorkbenchState, label, _| {
            s.preview_menu_open = false;
            if let Some(mode) = PreviewMode::ALL.into_iter().find(|mode| mode.label() == label) {
                s.set_preview_mode(mode);
            }
        })
        .build(k, menus);

    let compact = state.compact_toolbar;
    let busy = state.is_busy();
    let can_export = !state.project.pages.is_empty() && !busy;
    let follow_switch = Switch::new(state.auto_follow)
        .web()
        .on_toggle(|s: &mut WorkbenchState| s.auto_follow = !s.auto_follow);
    let follow_switch = if compact { follow_switch } else { follow_switch.label("跟随") }
        .build(k)
        .label("跟随处理进度")
        .help("跟随处理进度")
        .key("follow-switch");

    let (run_label, run_icon, run_action, run_variant, run_key, run_disabled) = if state.running {
        (
            "停止",
            &oc::STOP,
            WorkbenchState::stop_pipeline as fn(&mut WorkbenchState),
            ButtonVariant::Danger,
            "stop-pipeline",
            false,
        )
    } else {
        (
            "开始翻译",
            &oc::ARROW_RIGHT,
            WorkbenchState::start_auto_pipeline as fn(&mut WorkbenchState),
            ButtonVariant::Submit,
            "start-pipeline",
            state.importing || state.exporting || state.retranslating,
        )
    };
    let run_btn = if compact {
        IconButton::new(run_icon)
            .variant(IconButtonVariant::Submit)
            .disabled(run_disabled)
            .help(run_label)
            .on_press(run_action)
            .build(k)
    } else {
        Button::new(run_label)
            .icon(run_icon)
            .variant(run_variant)
            .control_size(ControlSize::Regular)
            .disabled(run_disabled)
            .on_press(run_action)
            .build(k)
    }
    .key(run_key);

    let export = |s: &mut WorkbenchState, tx: &mut Tx| {
        if s.is_busy() {
            s.status_line = "当前有任务正在运行，请等待完成后再导出".to_string();
            tx.instant();
            return;
        }
        if s.project.pages.is_empty() {
            s.status_line = "没有可导出的页面".to_string();
            tx.instant();
            return;
        }
        let default_name = s.default_export_filename();
        let opts = FileDialogOptions {
            title: "导出翻译漫画压缩包".to_string(),
            file_name: Some(default_name),
            ..FileDialogOptions::default()
        }
        .filter("CBZ 漫画包", &["cbz"])
        .filter("ZIP 压缩包", &["zip"]);
        tx.save_file(opts, |s: &mut WorkbenchState, res, tx| {
            match res {
                Ok(Some(path)) => {
                    let (normalized, fmt) = WorkbenchState::normalize_archive_export_path(&path);
                    s.export_to_path(&normalized, fmt);
                    tx.instant();
                }
                Ok(None) => {}
                Err(err) => {
                    s.status_line = format!("打开导出保存对话框失败：{err}");
                    tx.instant();
                }
            }
        });
    };
    let export_hint = if state.project.pages.is_empty() {
        "请先导入漫画后再导出 CBZ / ZIP"
    } else if busy {
        "请等待当前任务结束后再导出"
    } else {
        "导出翻译后的 CBZ / ZIP 漫画包"
    };
    let export_archive = if compact {
        IconButton::new(&oc::DOWNLOAD)
            .disabled(!can_export)
            .help(export_hint)
            .on_press_tx(export)
            .build(k)
    } else {
        Button::new("导出 CBZ")
            .icon(&oc::DOWNLOAD)
            .variant(ButtonVariant::Neutral)
            .control_size(ControlSize::Regular)
            .disabled(!can_export)
            .help(export_hint)
            .on_press_tx(export)
            .build(k)
    }
    .key("export-cbz");

    let export_dir = IconButton::new(&oc::FOLDER)
        .variant(IconButtonVariant::GhostMuted)
        .control_size(ControlSize::Regular)
        .disabled(!can_export)
        .help(if can_export { "导出 PNG 图片到目录" } else { export_hint })
        .on_press_tx(|s: &mut WorkbenchState, tx| {
            if s.is_busy() {
                s.status_line = "当前有任务正在运行，请等待完成后再导出".to_string();
                tx.instant();
                return;
            }
            if s.project.pages.is_empty() {
                s.status_line = "没有可导出的页面".to_string();
                tx.instant();
                return;
            }
            let opts = FileDialogOptions {
                title: "选择导出图片目录".to_string(),
                ..FileDialogOptions::default()
            };
            tx.open_folder(opts, |s: &mut WorkbenchState, res, tx| {
                match res {
                    Ok(Some(path)) => {
                        s.export_to_path(&path, ArchiveFormat::Folder);
                        tx.instant();
                    }
                    Ok(None) => {}
                    Err(err) => {
                        s.status_line = format!("打开目录选择对话框失败：{err}");
                        tx.instant();
                    }
                }
            });
        })
        .build(k)
        .key("export-folder");

    let inspector_btn = IconButton::new(&shell::INSPECTOR)
        .variant(IconButtonVariant::GhostMuted)
        .control_size(ControlSize::Regular)
        .expanded(state.inspector_pane.is_open())
        .help(if state.inspector_pane.is_open() { "隐藏校对面板" } else { "显示校对面板" })
        .shortcut("alt+i")
        .on_press(|s: &mut WorkbenchState| s.inspector_pane.toggle())
        .build(k)
        .key("inspector-toggle");

    let toolbar = Toolbar::new();
    let toolbar = if state.sidebar_pane.is_open() {
        toolbar
    } else {
        toolbar.leading(sidebar_toggle(k, false))
    };
    toolbar
        .leading(preview)
        .trailing(follow_switch)
        .trailing(run_btn)
        .trailing(export_archive)
        .trailing(export_dir)
        .trailing(inspector_btn)
}

fn build_sidebar(state: &WorkbenchState, k: &Kit) -> El {
    let c = &k.c;
    let busy = state.is_busy();

    let import_file = Button::new("打开文件")
        .icon(&oc::FILE_DOCUMENT)
        .variant(ButtonVariant::Neutral)
        .control_size(ControlSize::Regular)
        .disabled(busy)
        .help(if busy { "请等待当前任务完成后再导入" } else { "导入 .cbz / .zip 漫画包或图片" })
        .on_press_tx(|s: &mut WorkbenchState, tx| {
            if s.is_busy() {
                return;
            }
            let opts = FileDialogOptions {
                title: "选择漫画压缩包或图片".to_string(),
                ..FileDialogOptions::default()
            }
            .filter("漫画文件", &["cbz", "zip", "png", "jpg", "jpeg", "webp"]);
            tx.open_file(opts, |s: &mut WorkbenchState, res, tx| {
                match res {
                    Ok(Some(path)) => {
                        s.import_input_path(&path);
                        tx.instant();
                    }
                    Ok(None) => {}
                    Err(err) => {
                        s.status_line = format!("打开文件对话框失败：{err}");
                        tx.instant();
                    }
                }
            });
        })
        .build(k)
        .key("import-file")
        .grow(1.0);

    let import_dir = Button::new("文件夹")
        .icon(&oc::FOLDER)
        .variant(ButtonVariant::Neutral)
        .control_size(ControlSize::Regular)
        .disabled(busy)
        .help(if busy { "请等待当前任务完成后再导入" } else { "导入整目录漫画图片" })
        .on_press_tx(|s: &mut WorkbenchState, tx| {
            if s.is_busy() {
                return;
            }
            let opts = FileDialogOptions {
                title: "选择漫画图片文件夹".to_string(),
                ..FileDialogOptions::default()
            };
            tx.open_folder(opts, |s: &mut WorkbenchState, res, tx| {
                match res {
                    Ok(Some(path)) => {
                        s.import_input_path(&path);
                        tx.instant();
                    }
                    Ok(None) => {}
                    Err(err) => {
                        s.status_line = format!("打开文件夹对话框失败：{err}");
                        tx.instant();
                    }
                }
            });
        })
        .build(k)
        .key("import-folder");

    let import_row = row().key("import-actions").w_full().gap(6.0).child(import_file).child(import_dir);

    let mut sb = Sidebar::new()
        .label("页面与参数侧栏")
        .inset(8.0)
        .header_gap(6.0)
        .header_padding(2.0, 8.0)
        .row_gap(2.0)
        .header(import_row);

    if state.importing {
        let progress_note = if state.transfer_total > 0 {
            format!("已解析 {} / {} 页", state.transfer_loaded, state.transfer_total)
        } else {
            "正在扫描压缩包目录…".to_string()
        };
        let loading_card = col()
            .key("loading-queue-card")
            .w_full()
            .padding(12.0)
            .gap(8.0)
            .radius(k.radius.md)
            .fill(c.layer_01)
            .border(1.0, c.border_focus)
            .child(
                row()
                    .w_full()
                    .gap(8.0)
                    .center_y()
                    .child(Loader::new().size(15.0).color(c.border_focus).build(k))
                    .child(text("正在加载漫画包").font(k.ty.ui_medium).color(c.text_base)),
            )
            .child(
                text(state.transfer_target_name.as_str())
                    .font(k.ty.small)
                    .color(c.text_muted)
                    .truncate(),
            )
            .child(
                Progress::new(state.transfer_progress())
                    .label(progress_note)
                    .show_value()
                    .build(k),
            );
        sb = sb.child(col().w_full().py(4.0).child(loading_card));
    } else if state.project.pages.is_empty() {
        let empty = Card::new()
            .accent(c.border_focus)
            .title("等待导入漫画", Some(&oc::PHOTO))
            .description("将 .cbz / .zip 或图片拖入窗口，或点击上方按钮载入。")
            .build(k)
            .key("empty-queue-card");
        sb = sb.child(col().w_full().py(4.0).child(empty));
    } else {
        let close = Button::new("关闭漫画")
            .icon(&oc::CLOSE)
            .variant(ButtonVariant::GhostMuted)
            .control_size(ControlSize::Small)
            .disabled(busy)
            .help(if busy { "请等待当前任务结束后再关闭" } else { "关闭当前漫画，保留原文件和导出结果" })
            .on_press(WorkbenchState::close_manga)
            .build(k)
            .key("close-manga");
        sb = sb.header(
            row().key("loaded-manga")
                .w_full()
                .gap(6.0)
                .center_y()
                .child(text(state.project.title.as_str()).font(k.ty.caption()).color(c.text_muted).truncate().grow(1.0).min_w(0.0))
                .child(close),
        );
        let mut section = SidebarSection::new("页面队列").count(state.project.pages.len());
        for page in &state.project.pages {
            let idx = page.index;
            let active = idx == state.selected_page;
            let mut r = SidebarRow::new(format!("#{} {}", idx + 1, page.name))
                .subtitle(page.stage.label_zh())
                .badge(format!("{}", page.bubbles.len()))
                .selected(active)
                .on_select(move |s: &mut WorkbenchState, _| {
                    s.select_page(idx);
                });

            match page.stage {
                PageStage::TypesetDone => {
                    r = r.status(RowStatus::Other(
                        icon(&oc::CIRCLE_CHECK, 13.0).color(c.success.icon).a11y_hidden(),
                    ));
                }
                PageStage::Failed { .. } => {
                    r = r.status(RowStatus::Attention);
                }
                _ if state.running && active => {
                    r = r.status(RowStatus::Busy);
                }
                _ => {}
            }

            section = section.row(r.build(k).key(format!("page-row-{idx}")));
        }
        sb = sb.section(section);
    }

    sb = sb.footer(build_settings_entry(k));
    sb.build(k)
}

fn build_settings_entry(k: &Kit) -> El {
    let c = &k.c;
    col()
        .key("settings-entry")
        .w_full()
        .gap(8.0)
        .pt(6.0)
        .child(Divider::horizontal().build(k))
        .child(
            row()
                .key("settings-open")
                .role("button")
                .label("打开引擎与阈值设置")
                .focusable(true)
                .w_full()
                .h(30.0)
                .px(6.0)
                .radius(k.radius.sm)
                .center_y()
                .gap(6.0)
                .hover_fill(c.hover)
                .on_press(|s: &mut WorkbenchState| {
                    s.settings_open = true;
                })
                .child(icon(&oc::SLIDERS, 14.0).color(c.icon_muted).a11y_hidden())
                .child(text("引擎与阈值").font(k.ty.ui_medium).color(c.text_base))
                .child(spacer())
                .child(icon(&oc::CHEVRON_RIGHT, 13.0).color(c.icon_faint).a11y_hidden()),
        )
}

/// Independent settings screen: category navigation on the left, setting rows on the right.
fn build_settings_screen(state: &WorkbenchState, k: &Kit, menus: &mut Vec<El>) -> El {
    row()
        .key("settings-body")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(build_settings_nav(state, k))
        .child(build_settings_content(state, k, menus))
}

fn build_settings_nav(state: &WorkbenchState, k: &Kit) -> El {
    let c = &k.c;
    let back = row()
        .key("settings-back")
        .role("button")
        .label("返回应用")
        .focusable(true)
        .h(30.0)
        .px(6.0)
        .radius(k.radius.sm)
        .center_y()
        .gap(6.0)
        .hover_fill(c.hover)
        .on_press(|s: &mut WorkbenchState| {
            s.settings_open = false;
            s.settings_engine_menu_open = false;
        })
        .child(icon(&oc::ARROW_LEFT, 14.0).color(c.icon_muted).a11y_hidden())
        .child(text("返回应用").font(k.ty.ui_medium).color(c.text_base));

    let mut nav = col()
        .key("settings-nav")
        .w(232.0)
        .shrink()
        .h_full()
        .px(16.0)
        .py(16.0)
        .gap(2.0)
        .child(back)
        .child(el().h(14.0));

    for category in SettingsCategory::ALL {
        let active = state.settings_category == category;
        let glyph = match category {
            SettingsCategory::Engine => &oc::SERVER,
            SettingsCategory::Thresholds => &oc::SLIDERS,
            SettingsCategory::General => &oc::SETTINGS_GEAR,
        };
        nav = nav.child(
            row()
                .key(format!("settings-nav-{category:?}"))
                .role("button")
                .label(category.label())
                .focusable(true)
                .w_full()
                .h(30.0)
                .px(8.0)
                .radius(k.radius.sm)
                .center_y()
                .gap(8.0)
                .fill(if active { c.pressed } else { Color::TRANSPARENT })
                .hover_fill(c.hover)
                .on_press(move |s: &mut WorkbenchState| {
                    s.settings_category = category;
                    s.settings_engine_menu_open = false;
                })
                .child(icon(glyph, 14.0).color(if active { c.icon_base } else { c.icon_muted }).a11y_hidden())
                .child(text(category.label()).font(k.ty.ui_medium).color(c.text_base)),
        );
    }
    nav
}

fn build_settings_content(state: &WorkbenchState, k: &Kit, menus: &mut Vec<El>) -> El {
    let c = &k.c;
    let title_style = TextStyle { size: 16.0, ..k.ty.ui_medium };
    let header = col()
        .key("settings-header")
        .w_full()
        .gap(4.0)
        .child(text("设置").font(title_style).color(c.text_base))
        .child(text("自定义翻译引擎、检测阈值与默认行为").font(k.ty.small).color(c.text_muted));

    let rows = match state.settings_category {
        SettingsCategory::Engine => build_engine_rows(state, k, menus),
        SettingsCategory::Thresholds => build_threshold_rows(state, k),
        SettingsCategory::General => build_general_rows(state, k),
    };

    let body = col()
        .key("settings-content-inner")
        .w_full()
        .max_w(860.0)
        .gap(16.0)
        .px(32.0)
        .py(24.0)
        .child(header)
        .child(text(state.settings_category.label()).font(k.ty.small_medium).color(c.text_base))
        .child(settings_card(k, state.settings_category, rows));

    col()
        .key("settings-content")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .child(body.scroll(ScrollSpec { stick_bottom: false }).grow(1.0).min_h(0.0).w_full())
}

fn build_engine_rows(state: &WorkbenchState, k: &Kit, menus: &mut Vec<El>) -> Vec<El> {
    let engine_labels = ["本地 Hy-MT3", "远程 OpenAI"];
    let engine_idx = usize::from(state.engine_kind == EngineKind::RemoteOpenAi);
    let engine_select = Select::new("settings-engine", &engine_labels)
        .label("翻译引擎")
        .width(150.0)
        .menu_width(170.0)
        .placement(Placement::BottomStart)
        .current(Some(engine_labels[engine_idx]))
        .open(state.settings_engine_menu_open)
        .on_toggle(|s: &mut WorkbenchState| {
            s.settings_engine_menu_open = !s.settings_engine_menu_open;
        })
        .on_close(|s: &mut WorkbenchState| {
            s.settings_engine_menu_open = false;
        })
        .on_choose(|s: &mut WorkbenchState, label, _| {
            s.settings_engine_menu_open = false;
            s.engine_kind = if label == "远程 OpenAI" { EngineKind::RemoteOpenAi } else { EngineKind::LocalHyMt3 };
            s.apply_engine_settings();
        })
        .build(k, menus);

    let mut rows = vec![settings_row(
        k,
        "翻译引擎",
        "本地 Hy-MT3 离线推理，或远程 OpenAI 兼容接口",
        engine_select,
    )];

    if state.engine_kind == EngineKind::LocalHyMt3 {
        rows.push(settings_row(
            k,
            "GGUF 模型路径",
            "本地 llama-server 加载的翻译模型权重文件",
            settings_input(&state.local_model_path, "GGUF 模型路径", |s| &mut s.local_model_path)
                .build(k)
                .key("settings-local-model"),
        ));
    } else {
        rows.push(settings_row(
            k,
            "Base URL",
            "远程 OpenAI 兼容接口地址",
            settings_input(&state.remote_base_url, "Base URL", |s| &mut s.remote_base_url)
                .build(k)
                .key("settings-remote-url"),
        ));
        rows.push(settings_row(
            k,
            "API Key",
            "远程接口的访问密钥",
            settings_input(&state.remote_api_key, "API Key", |s| &mut s.remote_api_key)
                .secure()
                .build(k)
                .key("settings-remote-key"),
        ));
        rows.push(settings_row(
            k,
            "模型",
            "远程接口使用的模型名称",
            settings_input(&state.remote_model, "模型", |s| &mut s.remote_model)
                .build(k)
                .key("settings-remote-model"),
        ));
    }

    rows.push(settings_row(
        k,
        "代理地址",
        "模型下载与远程请求使用的 HTTP 代理，留空表示直连",
        settings_input(&state.proxy_url, "代理地址", |s| &mut s.proxy_url)
            .width(Some(260.0))
            .build(k)
            .key("settings-proxy"),
    ));
    rows
}

fn build_threshold_rows(state: &WorkbenchState, k: &Kit) -> Vec<El> {
    vec![
        settings_row(
            k,
            "气泡阈值",
            "气泡检测置信度下限，范围 0.10 – 0.95",
            settings_input(&state.bubble_thresh_input, "气泡阈值", |s| &mut s.bubble_thresh_input)
                .width(Some(120.0))
                .text_style(k.ty.mono)
                .build(k)
                .key("settings-bubble-thresh"),
        ),
        settings_row(
            k,
            "文字阈值",
            "文字行检测置信度下限，范围 0.05 – 0.90",
            settings_input(&state.text_thresh_input, "文字阈值", |s| &mut s.text_thresh_input)
                .width(Some(120.0))
                .text_style(k.ty.mono)
                .build(k)
                .key("settings-text-thresh"),
        ),
        settings_row(
            k,
            "字号倍率",
            "嵌字渲染的默认字号缩放，范围 0.40 – 2.50",
            settings_input(&state.font_scale_input, "字号倍率", |s| &mut s.font_scale_input)
                .width(Some(120.0))
                .text_style(k.ty.mono)
                .build(k)
                .key("settings-font-scale"),
        ),
    ]
}

fn build_general_rows(state: &WorkbenchState, k: &Kit) -> Vec<El> {
    vec![settings_row(
        k,
        "自动清理中间产物",
        "关闭文件、停止、完成或退出应用时清理临时图片，仅保留日志",
        Switch::new(state.auto_clean_intermediates)
            .web()
            .on_toggle(|s: &mut WorkbenchState| s.toggle_auto_clean_intermediates())
            .build(k)
            .label("自动清理中间产物")
            .key("settings-auto-clean"),
    )]
}

/// One settings row: title and description on the left, control on the right.
fn settings_row(k: &Kit, title: &str, description: &str, control: El) -> El {
    let c = &k.c;
    row()
        .w_full()
        .px(20.0)
        .py(14.0)
        .gap(16.0)
        .center_y()
        .justify_between()
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(3.0)
                .child(text(title).font(k.ty.ui_medium).color(c.text_base))
                .child(text(description).font(k.ty.small).color(c.text_muted).wrap()),
        )
        .child(control)
}

/// Rounded card holding setting rows separated by dividers.
fn settings_card(k: &Kit, category: SettingsCategory, rows: Vec<El>) -> El {
    let c = &k.c;
    let mut card = col()
        .key(format!("settings-card-{category:?}"))
        .w_full()
        .radius(k.radius.md)
        .border(1.0, c.border_muted)
        .fill(c.bg_base);
    for (i, r) in rows.into_iter().enumerate() {
        if i > 0 {
            card = card.child(Divider::horizontal().build(k));
        }
        card = card.child(r);
    }
    card
}

fn settings_input(
    edit: &TextEdit,
    label: &str,
    access: fn(&mut WorkbenchState) -> &mut TextEdit,
) -> TextInput {
    TextInput::new(edit)
        .label(label)
        .width(Some(320.0))
        .height(28.0)
        .on_edit(access)
        .on_change(|s: &mut WorkbenchState, tx| {
            s.apply_engine_settings();
            tx.instant();
        })
}

fn build_main_pane(state: &WorkbenchState, k: &Kit, menus: &mut Vec<El>) -> El {
    let c = &k.c;
    let busy = state.is_busy();
    let transfer_active = state.importing || state.exporting;
    let frac = if transfer_active {
        state.transfer_progress().unwrap_or(0.0)
    } else {
        state.overall_progress()
    };
    let pct = (frac * 100.0).round() as u32;
    let bar_value = if transfer_active {
        state.transfer_progress()
    } else {
        Some(frac)
    };

    let stage_menu = Select::new("single-stage", &SingleStage::ALL.map(SingleStage::label))
        .label("执行当前页的单步操作")
        .placeholder("执行单步")
        .width(108.0)
        .menu_width(172.0)
        .placement(Placement::BottomStart)
        .step_closed(false)
        .disabled(busy || state.project.pages.is_empty())
        .open(state.stage_menu_open)
        .on_toggle(|s: &mut WorkbenchState| s.stage_menu_open = !s.stage_menu_open)
        .on_close(|s: &mut WorkbenchState| s.stage_menu_open = false)
        .on_choose(|s: &mut WorkbenchState, label, _| {
            s.stage_menu_open = false;
            if let Some(stage) = SingleStage::ALL.into_iter().find(|stage| stage.label() == label) {
                s.run_single_stage_test(stage);
            }
        })
        .build(k, menus);

    let mut status_right = row().gap(8.0).center_y().shrink().min_w(0.0);
    if busy {
        status_right = status_right.child(Loader::new().size(14.0).color(c.text_muted).build(k));
    }
    status_right = status_right.child(
        text(state.status_line.as_str())
            .font(k.ty.caption())
            .color(c.text_muted)
            .truncate()
            .shrink(),
    );
    if bar_value.is_some() {
        status_right = status_right
            .child(ProgressCircle::new(frac).size(13.0).label("总进度").build(k))
            .child(text(format!("{pct}%")).font(k.ty.mono).color(c.text_muted));
    }
    if !transfer_active && let Some(elapsed_label) = state.pipeline_timer.formatted_label() {
        status_right = status_right.child(
            text(elapsed_label)
                .key("pipeline-elapsed")
                .font(k.ty.mono)
                .color(c.text_muted),
        );
    }
    if !state.compact_toolbar {
        status_right = status_right.child(el().w(72.0).child(Progress::new(bar_value).build(k)));
    }

    let status_bar = row()
        .key("stage-and-status-band")
        .w_full()
        .h(34.0)
        .px(12.0)
        .fill(c.bg_base)
        .justify_between()
        .center_y()
        .gap(12.0)
        .child(stage_menu)
        .child(status_right);

    let viewport = if state.importing {
        let detail = if state.transfer_total > 0 {
            if state.transfer_current_item.is_empty() {
                format!("正在解析第 {} / {} 页…", state.transfer_loaded, state.transfer_total)
            } else {
                format!(
                    "正在解压第 {} / {} 页 · {}",
                    state.transfer_loaded, state.transfer_total, state.transfer_current_item
                )
            }
        } else {
            "正在读取压缩包索引并校验图片页面…".to_string()
        };
        let progress_label = if state.transfer_total > 0 {
            "解析进度"
        } else {
            "扫描压缩包中…"
        };
        col()
            .key("loading-canvas")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .center()
            .padding(24.0)
            .child(
                col()
                    .w_full()
                    .max_w(400.0)
                    .padding(24.0)
                    .gap(14.0)
                    .center()
                    .radius(k.radius.lg)
                    .fill(c.layer_01)
                    .border(1.0, c.border_base)
                    .child(Spinner::new().size(28.0).color(c.text_base).build(k))
                    .child(
                        text(format!("正在加载：{}", state.transfer_target_name))
                            .font(k.ty.ui_medium)
                            .color(c.text_base)
                            .truncate(),
                    )
                    .child(
                        text(detail)
                            .font(k.ty.small)
                            .color(c.text_muted)
                            .truncate(),
                    )
                    .child(
                        Progress::new(state.transfer_progress())
                            .label(progress_label)
                            .show_value()
                            .build(k),
                    ),
            )
    } else if state.project.pages.is_empty() {
        col()
            .key("empty-canvas")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .center()
            .gap(10.0)
            .child(icon(&oc::PHOTO, 32.0).color(c.icon_faint).a11y_hidden())
            .child(text("拖入 .cbz / .zip 漫画包或图片开始处理").font(k.ty.ui_medium).color(c.text_muted))
            .child(
                text("支持逐阶段独立调试，本地 Hy-MT3-1.8B 离线推理与 OpenAI 接口双引擎切换")
                    .font(k.ty.small)
                    .color(c.text_faint),
            )
    } else if state.preview_mode == PreviewMode::SplitCompare {
        row()
            .key("split-canvas")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .padding(12.0)
            .gap(12.0)
            .child(image_pane("orig-pane", "原图", &state.original_pixels, k))
            .child(image_pane("stage-pane", "译图", &state.stage_pixels, k))
    } else {
        col()
            .key("single-canvas")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .padding(12.0)
            .child(
                el().key("stage-fit")
                    .w_full()
                    .h_full()
                    .radius(k.radius.sm)
                    .fill(c.bg_base)
                    .border(0.5, c.border_base)
                    .pixels_fit(&state.stage_pixels, SurfaceFit::Fit),
            )
    };

    col()
        .key("main-workspace")
        .on_layout(|s: &mut WorkbenchState, [_, _, width, _]| s.compact_toolbar = width < 440.0)
        .w_full()
        .h_full()
        .min_h(0.0)
        .fill(c.bg_base)
        .child(status_bar)
        .child(Divider::horizontal().build(k))
        .child(viewport)
}

fn image_pane(key: &str, badge: &str, pixels: &rune::Pixels, k: &Kit) -> El {
    let c = &k.c;
    el().key(key.to_string())
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .radius(k.radius.sm)
        .fill(c.bg_base)
        .border(0.5, c.border_base)
        .child(el().w_full().h_full().pixels_fit(pixels, SurfaceFit::Fit))
        .child(
            el().pin(Some(8.0), None, None, Some(8.0))
                .child(Badge::new(badge).variant(BadgeVariant::Neutral).build(k)),
        )
}

fn build_inspector(state: &WorkbenchState, k: &Kit) -> El {
    let c = &k.c;
    let busy = state.is_busy();
    let has_pages = !state.project.pages.is_empty();
    let bubble_count = state.project.pages.get(state.selected_page).map_or(0, |p| p.bubbles.len());

    let retranslate_btn = Button::new("重翻")
        .icon(&oc::REFRESH)
        .variant(ButtonVariant::GhostMuted)
        .control_size(ControlSize::Regular)
        .disabled(busy || !has_pages)
        .help("仅重新翻译当前选中页")
        .on_press(|s: &mut WorkbenchState| s.retranslate_active_page())
        .build(k)
        .key("retranslate-page");

    let apply_btn = Button::new("应用重绘")
        .icon(&oc::CHECK)
        .variant(ButtonVariant::Submit)
        .control_size(ControlSize::Regular)
        .disabled(busy || !has_pages)
        .on_press(|s: &mut WorkbenchState| s.apply_edits_and_rerender())
        .build(k)
        .key("apply-rerender");

    let header = row()
        .key("inspector-header")
        .w_full()
        .h(TOOLBAR_HEIGHT)
        .px(12.0)
        .gap(8.0)
        .center_y()
        .child(text("气泡校对").font(k.ty.ui_medium).color(c.text_base))
        .child(Badge::new(format!("{bubble_count}")).variant(BadgeVariant::Subtle).build(k))
        .child(spacer())
        .child(retranslate_btn)
        .child(apply_btn);

    let mut list = col().key("bubble-list").w_full().padding(10.0).gap(8.0);
    if let Some(page) = state.project.pages.get(state.selected_page) {
        let mut ordered = page.bubbles.clone();
        ordered.sort_by_key(|b| b.reading_order);

        if ordered.is_empty() {
            let empty = Card::new()
                .title("当前页暂无识别框", None)
                .description("可点击“开始翻译”，或从“执行单步”选择“气泡识别”。")
                .build(k)
                .key("empty-inspector-card");
            list = list.child(empty);
        } else {
            let ocr_done = matches!(
                page.stage,
                PageStage::OcrDone | PageStage::Inpainted | PageStage::Translated | PageStage::TypesetDone
            );
            for bubble in ordered {
                list = list.child(build_bubble_card(state, &bubble, ocr_done, k));
            }
        }
    }

    col()
        .key("right-inspector")
        .w_full()
        .h_full()
        .min_h(0.0)
        .fill(c.bg_deep)
        .child(header)
        .child(Divider::horizontal().build(k))
        .child(
            list.scroll(ScrollSpec { stick_bottom: false })
                .grow(1.0)
                .min_h(0.0)
                .w_full(),
        )
}

fn build_bubble_card(
    state: &WorkbenchState,
    bubble: &manga_core::BubbleRegion,
    ocr_done: bool,
    k: &Kit,
) -> El {
    let c = &k.c;
    let bid = bubble.id;
    let preserved = ocr_done && bubble.should_preserve_original();
    let edit_ref = state.bubble_edits.iter().find(|e| e.bubble_id == bid);
    let kind_tag = WorkbenchState::bubble_kind_label(bubble.kind);
    let orient_tag = match bubble.layout_override {
        Some(TextOrientation::Vertical) => "竖排",
        Some(TextOrientation::Horizontal) => "横排",
        None => "自动排",
    };

    let valid_confs: Vec<f32> = bubble
        .lines
        .iter()
        .filter(|l| !l.is_furigana && !l.text_ja.is_empty())
        .map(|l| l.confidence)
        .collect();

    let mut meta_row = row()
        .w_full()
        .gap(6.0)
        .center_y()
        .child(text(format!("#{}", bubble.reading_order + 1)).font(k.ty.mono).color(c.text_base))
        .child(
            Badge::new(kind_tag)
                .variant(if bubble.kind == BubbleKind::Speech { BadgeVariant::Neutral } else { BadgeVariant::Subtle })
                .build(k),
        );

    if preserved {
        meta_row = meta_row.child(Badge::new("原样保留").variant(BadgeVariant::Subtle).build(k));
    }

    if !valid_confs.is_empty() {
        let avg = valid_confs.iter().sum::<f32>() / valid_confs.len() as f32;
        let pct = (avg * 100.0).round() as u32;
        meta_row = meta_row.child(Badge::new(format!("{pct}%")).variant(BadgeVariant::Subtle).build(k));
    }

    meta_row = meta_row.child(spacer()).child(
        Button::new(orient_tag)
            .variant(ButtonVariant::GhostMuted)
            .control_size(ControlSize::Small)
            .help("切换竖排 / 横排 / 自动")
            .on_press(move |s: &mut WorkbenchState| s.toggle_bubble_orientation(bid))
            .build(k)
            .key(format!("orient-{bid}")),
    );

    let ja_line = if bubble.source_ja.is_empty() { "（未识别文本）" } else { bubble.source_ja.as_str() };
    let mut card = col()
        .key(format!("bubble-card-{bid}"))
        .w_full()
        .padding(10.0)
        .gap(6.0)
        .radius(k.radius.md)
        .fill(c.layer_01)
        .border(0.5, c.border_base)
        .child(meta_row)
        .child(text(ja_line).font(k.ty.small).color(c.text_muted).wrap());

    if preserved {
        card = card.child(
            text("纯表情符号或空标记，已保持原图不变")
                .font(k.ty.caption())
                .color(c.text_faint),
        );
    } else if let Some(entry) = edit_ref {
        let field = TextInput::new(&entry.edit_zh)
            .label(format!("气泡 {} 译文", bubble.reading_order + 1))
            .placeholder("输入中文译文…")
            .width(None)
            .height(30.0)
            .text_style(k.ty.small)
            .on_edit(move |s: &mut WorkbenchState| {
                if let Some(entry) = s.bubble_edits.iter_mut().find(|e| e.bubble_id == bid) {
                    &mut entry.edit_zh
                } else {
                    &mut s.scratch_edit
                }
            })
            .on_submit(|s: &mut WorkbenchState, _| s.apply_edits_and_rerender())
            .build(k)
            .key(format!("bubble-zh-{bid}"));
        card = card.child(field);
    }

    card
}
