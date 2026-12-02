//! Clean macOS-inspired setup and uninstall views for `manga-setup`.

use std::sync::OnceLock;

use rune::Color;
use rune::Cx;
use rune::El;
use rune::FileDialogOptions;
use rune::Pixels;
use rune::SurfaceFit;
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
use rune_kit::ControlSize;
use rune_kit::Divider;
use rune_kit::Kit;
use rune_kit::Progress;
use rune_kit::Switch;
use rune_kit::TextInput;
use rune_theme_opencode::icons as oc;

use crate::state::SetupStage;
use crate::state::SetupState;

pub(crate) const TITLEBAR_HEIGHT: f32 = 38.0;

/// Root view builder for the Mac-style installer window.
pub(crate) fn build_view(state: &SetupState, cx: &mut Cx<SetupState>) -> El {
    let _cx = cx;
    let mut kit = rune_theme_opencode::kit(false).clone();
    kit.c.bg_deep = Color::p3(0.96, 0.96, 0.97);
    let k = &kit;
    let c = &k.c;
    let body = match &state.stage {
        SetupStage::Ready => build_ready_view(state, k),
        SetupStage::Installing => build_installing_view(state, k),
        SetupStage::Done => build_done_view(state, k),
        SetupStage::Failed(err) => build_failed_view(state, err, k),
        SetupStage::UninstallConfirm => build_uninstall_confirm_view(state, k),
        SetupStage::Uninstalling => build_installing_view(state, k),
        SetupStage::Uninstalled => build_uninstalled_view(state, k),
    };

    el().key("setup-window-root")
        .w_full()
        .h_full()
        .fill(c.bg_deep)
        .child(
            col()
                .w_full()
                .h_full()
                .child(build_mac_titlebar(state, k))
                .child(body),
        )
}

fn build_mac_titlebar(state: &SetupState, k: &Kit) -> El {
    let c = &k.c;
    let title = match state.stage {
        SetupStage::UninstallConfirm | SetupStage::Uninstalling | SetupStage::Uninstalled => {
            "卸载 Ranga"
        }
        _ => "安装 Ranga",
    };

    let dot = |key: &str,
               label: &str,
               fill: Color,
               hover: Color,
               action: fn(&mut SetupState, &mut Tx)| {
        el().key(key.to_string())
            .role("button")
            .label(label)
            .focusable(true)
            .no_window_drag()
            .size(12.0, 12.0)
            .radius(6.0)
            .fill(fill)
            .hover_fill(hover)
            .border(0.5, c.border_strong.alpha(0.35))
            .on_press_tx(action)
    };

    let red = dot(
        "mac-close",
        "关闭安装程序",
        Color::p3(1.0, 0.373, 0.341),
        Color::p3(0.878, 0.267, 0.243),
        |_: &mut SetupState, tx| tx.close_window(),
    );
    let yellow = dot(
        "mac-minimize",
        "最小化",
        Color::p3(0.996, 0.737, 0.180),
        Color::p3(0.875, 0.635, 0.137),
        |_: &mut SetupState, tx| tx.minimize(),
    );
    let inactive_green = el()
        .key("mac-zoom-disabled")
        .size(12.0, 12.0)
        .radius(6.0)
        .fill(Color::p3(0.847, 0.847, 0.863))
        .border(0.5, c.border_strong.alpha(0.2))
        .a11y_hidden();

    row()
        .key("mac-titlebar")
        .w_full()
        .h(TITLEBAR_HEIGHT)
        .px(16.0)
        .center_y()
        .window_drag()
        .fill(c.bg_base)
        .border_sides([0.0, 0.0, 1.0, 0.0], c.border_muted)
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(red)
                .child(yellow)
                .child(inactive_green),
        )
        .child(spacer())
        .child(text(title).font(k.ty.ui_medium).color(c.text_base))
        .child(spacer())
        .child(el().w(52.0).a11y_hidden())
}

fn build_ready_view(state: &SetupState, k: &Kit) -> El {
    let c = &k.c;
    let payload_ready = state.has_valid_payload();
    let dir_row = col()
        .w_full()
        .gap(8.0)
        .child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(
                    TextInput::new(&state.install_dir_input)
                        .label("安装目录")
                        .placeholder("选择安装文件夹…")
                        .width(None)
                        .height(34.0)
                        .text_style(k.ty.small)
                        .on_edit(|s: &mut SetupState| &mut s.install_dir_input)
                        .build(k)
                        .key("install-dir-input")
                        .grow(1.0)
                        .min_w(0.0),
                )
                .child(
                    Button::new("浏览…")
                        .variant(ButtonVariant::Neutral)
                        .control_size(ControlSize::Regular)
                        .on_press_tx(|_s: &mut SetupState, tx: &mut Tx| {
                            let opts = FileDialogOptions {
                                title: "选择 Ranga 安装目录".to_string(),
                                ..FileDialogOptions::default()
                            };
                            tx.open_folder(opts, |s: &mut SetupState, res, _| {
                                if let Ok(Some(path)) = res {
                                    s.set_install_dir(&path);
                                }
                            });
                        })
                        .build(k)
                        .key("install-browse-btn"),
                ),
        )
        .child(
            text(if state.target_has_models() {
                "检测到已有 models 目录，本次安装或更新将保留全部已下载模型。"
            } else {
                "默认安装到当前用户目录，免管理员权限并支持后续无缝原子更新。"
            })
            .font(k.ty.caption())
            .color(c.text_muted),
        );

    let options_card = mac_card(
        "setup-options-card",
        k,
        vec![
            inset_row(k, "安装位置", None, dir_row),
            switch_row(
                k,
                "创建桌面快捷方式",
                "方便从桌面一键启动工作台",
                state.desktop_shortcut,
                "opt-desktop-shortcut",
                |s| s.desktop_shortcut = !s.desktop_shortcut,
            ),
            switch_row(
                k,
                "安装完成后立即打开 Ranga",
                "首次打开将进入运行库与模型准备页",
                state.launch_after,
                "opt-launch-after",
                |s| s.launch_after = !s.launch_after,
            ),
        ],
    );

    let mut notice_row = row().w_full().gap(8.0).center_y().child(
        Badge::new(if state.vc_redist_ready {
            "VC++ 运行库：已就绪"
        } else {
            "VC++ 运行库：安装时自动补全"
        })
        .variant(BadgeVariant::Subtle)
        .build(k),
    );
    if !payload_ready {
        notice_row = notice_row.child(
            Badge::new("未嵌入应用负载（仅预览模式）")
                .variant(BadgeVariant::Neutral)
                .build(k),
        );
    }

    let install_btn = Button::new("立即安装")
        .icon(&oc::DOWNLOAD)
        .variant(ButtonVariant::Submit)
        .control_size(ControlSize::Regular)
        .disabled(!payload_ready)
        .on_press(|s: &mut SetupState| s.start_install())
        .build(k)
        .key("setup-install-btn");

    let cancel_btn = Button::new("取消")
        .variant(ButtonVariant::Outline)
        .control_size(ControlSize::Regular)
        .on_press_tx(|_: &mut SetupState, tx| tx.close_window())
        .build(k)
        .key("setup-cancel-btn");

    sheet_layout(
        k,
        hero_header(
            state,
            k,
            "安装 Ranga",
            "日漫自动翻译工作台 · 轻量安装包，模型与显卡运行库将在打开软件后按需下载",
        ),
        col()
            .w_full()
            .gap(12.0)
            .child(options_card)
            .child(notice_row),
        row()
            .w_full()
            .gap(10.0)
            .center_y()
            .child(spacer())
            .child(cancel_btn)
            .child(install_btn),
    )
}

fn build_installing_view(state: &SetupState, k: &Kit) -> El {
    let c = &k.c;
    let pct = (state.progress * 100.0).round().clamp(0.0, 100.0) as u32;
    let title = if matches!(state.stage, SetupStage::Uninstalling) {
        "正在卸载 Ranga…"
    } else {
        "正在安装 Ranga…"
    };

    let progress_card = col()
        .key("setup-progress-card")
        .w_full()
        .padding(18.0)
        .gap(12.0)
        .radius(12.0)
        .fill(c.bg_base)
        .border(1.0, c.border_muted)
        .child(
            row()
                .w_full()
                .center_y()
                .justify_between()
                .child(
                    text(state.phase_label.as_str())
                        .font(k.ty.ui_medium)
                        .color(c.text_base),
                )
                .child(text(format!("{pct}%")).font(k.ty.mono).color(c.text_base)),
        )
        .child(Progress::new(Some(state.progress)).build(k))
        .child(
            text(state.detail_label.as_str())
                .font(k.ty.small)
                .color(c.text_muted)
                .truncate(),
        );

    sheet_layout(
        k,
        hero_header(state, k, title, "请稍候，安装过程通常只需要几秒钟"),
        progress_card,
        row()
            .w_full()
            .center_y()
            .child(spacer())
            .child(
                text("正在安全部署至用户目录…")
                    .font(k.ty.caption())
                    .color(c.text_faint),
            )
            .child(spacer()),
    )
}

fn build_done_view(state: &SetupState, k: &Kit) -> El {
    let c = &k.c;
    let summary_card = mac_card(
        "setup-done-card",
        k,
        vec![
            inset_row(
                k,
                "已安装到",
                None,
                text(state.install_dir().display().to_string())
                    .font(k.ty.mono)
                    .color(c.text_base)
                    .wrap(),
            ),
            inset_row(
                k,
                "后续更新",
                None,
                text("已在安装目录写入回执 install.json，后续版本更新将保持同盘原子切换并保留 models 目录。")
                    .font(k.ty.small)
                    .color(c.text_muted)
                    .wrap(),
            ),
        ],
    );

    let close_btn = Button::new("完成")
        .variant(ButtonVariant::Outline)
        .control_size(ControlSize::Regular)
        .on_press_tx(|_: &mut SetupState, tx| tx.close_window())
        .build(k)
        .key("setup-close-btn");

    let launch_btn = Button::new("打开 Ranga")
        .icon(&oc::ARROW_RIGHT)
        .variant(ButtonVariant::Submit)
        .control_size(ControlSize::Regular)
        .on_press_tx(|s: &mut SetupState, tx: &mut Tx| {
            if s.launch_installed() {
                tx.close_window();
            }
        })
        .build(k)
        .key("setup-launch-btn");

    sheet_layout(
        k,
        hero_header(
            state,
            k,
            "安装完成",
            "Ranga 已就绪。首次打开后可在欢迎页按需一键下载 CUDA / DirectML 与 AI 模型。",
        ),
        summary_card,
        row()
            .w_full()
            .gap(10.0)
            .center_y()
            .child(spacer())
            .child(close_btn)
            .child(launch_btn),
    )
}

fn build_failed_view(state: &SetupState, err: &str, k: &Kit) -> El {
    let c = &k.c;
    let err_card = col()
        .key("setup-error-card")
        .w_full()
        .padding(16.0)
        .gap(8.0)
        .radius(12.0)
        .fill(c.bg_base)
        .border(1.0, c.danger.fg.alpha(0.35))
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(icon(&oc::WARNING, 16.0).color(c.danger.fg))
                .child(text("操作未能完成").font(k.ty.ui_medium).color(c.danger.fg)),
        )
        .child(text(err).font(k.ty.small).color(c.text_base).wrap());

    let back_btn = Button::new("返回")
        .variant(ButtonVariant::Outline)
        .control_size(ControlSize::Regular)
        .on_press(|s: &mut SetupState| s.stage = SetupStage::Ready)
        .build(k)
        .key("setup-back-btn");

    let retry_btn = Button::new("重试")
        .icon(&oc::REFRESH)
        .variant(ButtonVariant::Submit)
        .control_size(ControlSize::Regular)
        .on_press(|s: &mut SetupState| s.start_install())
        .build(k)
        .key("setup-retry-btn");

    sheet_layout(
        k,
        hero_header(
            state,
            k,
            "安装遇到问题",
            "请检查目标目录写入权限或网络状态后重试",
        ),
        err_card,
        row()
            .w_full()
            .gap(10.0)
            .center_y()
            .child(spacer())
            .child(back_btn)
            .child(retry_btn),
    )
}

fn build_uninstall_confirm_view(state: &SetupState, k: &Kit) -> El {
    let c = &k.c;
    let card = mac_card(
        "uninstall-card",
        k,
        vec![
            inset_row(
                k,
                "卸载目录",
                None,
                text(state.install_dir().display().to_string())
                    .font(k.ty.mono)
                    .color(c.text_base)
                    .wrap(),
            ),
            switch_row(
                k,
                "同时删除已下载模型与运行库（models）",
                "关闭此项将保留您已经下载的大体积模型文件",
                state.remove_models_on_uninstall,
                "uninstall-remove-models",
                |s| s.remove_models_on_uninstall = !s.remove_models_on_uninstall,
            ),
        ],
    );

    let cancel_btn = Button::new("取消")
        .variant(ButtonVariant::Outline)
        .control_size(ControlSize::Regular)
        .on_press_tx(|_: &mut SetupState, tx| tx.close_window())
        .build(k)
        .key("uninstall-cancel-btn");

    let confirm_btn = Button::new("确认卸载")
        .icon(&oc::TRASH)
        .variant(ButtonVariant::Danger)
        .control_size(ControlSize::Regular)
        .on_press(|s: &mut SetupState| s.start_uninstall())
        .build(k)
        .key("uninstall-confirm-btn");

    sheet_layout(
        k,
        hero_header(
            state,
            k,
            "卸载 Ranga",
            "将移除程序文件、开始菜单、桌面快捷方式与系统注册项",
        ),
        card,
        row()
            .w_full()
            .gap(10.0)
            .center_y()
            .child(spacer())
            .child(cancel_btn)
            .child(confirm_btn),
    )
}

fn build_uninstalled_view(state: &SetupState, k: &Kit) -> El {
    let close_btn = Button::new("关闭")
        .variant(ButtonVariant::Submit)
        .control_size(ControlSize::Regular)
        .on_press_tx(|_: &mut SetupState, tx| tx.close_window())
        .build(k)
        .key("uninstall-close-btn");

    sheet_layout(
        k,
        hero_header(state, k, "卸载完成", state.detail_label.as_str()),
        el().h(12.0),
        row().w_full().center_y().child(spacer()).child(close_btn),
    )
}

fn hero_header(state: &SetupState, k: &Kit, title: &str, subtitle: &str) -> El {
    let c = &k.c;
    let logo = app_logo_pixels();
    let title_style = TextStyle {
        size: 19.0,
        ..k.ty.ui_medium
    };

    col().w_full().gap(6.0).child(
        row()
            .w_full()
            .gap(14.0)
            .center_y()
            .child(
                el().size(52.0, 52.0)
                    .radius(12.0)
                    .fill(c.bg_base)
                    .border(1.0, c.border_muted)
                    .center()
                    .child(
                        el().size(38.0, 38.0)
                            .pixels_fit(logo, SurfaceFit::Fit)
                            .a11y_hidden(),
                    ),
            )
            .child(
                col()
                    .grow(1.0)
                    .min_w(0.0)
                    .gap(4.0)
                    .child(
                        row()
                            .gap(8.0)
                            .center_y()
                            .child(text(title).font(title_style).color(c.text_base))
                            .child(
                                Badge::new(format!("v{}", state.version))
                                    .variant(BadgeVariant::Subtle)
                                    .build(k),
                            ),
                    )
                    .child(text(subtitle).font(k.ty.small).color(c.text_muted).wrap()),
            ),
    )
}

fn sheet_layout(k: &Kit, header: El, center: El, footer: El) -> El {
    let _c = &k.c;
    col()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .px(28.0)
        .py(20.0)
        .gap(16.0)
        .child(header)
        .child(center)
        .child(spacer())
        .child(footer)
}

fn mac_card(key: &str, k: &Kit, rows: Vec<El>) -> El {
    let c = &k.c;
    let mut card = col()
        .key(key.to_string())
        .w_full()
        .radius(12.0)
        .fill(c.bg_base)
        .border(1.0, c.border_muted);
    for (idx, item) in rows.into_iter().enumerate() {
        if idx > 0 {
            card = card.child(Divider::horizontal().build(k));
        }
        card = card.child(item);
    }
    card
}

fn inset_row(k: &Kit, label: &str, hint: Option<&str>, content: El) -> El {
    let c = &k.c;
    let mut block = col()
        .w_full()
        .px(16.0)
        .py(12.0)
        .gap(6.0)
        .child(text(label).font(k.ty.ui_medium).color(c.text_base))
        .child(content);
    if let Some(msg) = hint {
        block = block.child(text(msg).font(k.ty.caption()).color(c.text_muted));
    }
    block
}

fn switch_row(
    k: &Kit,
    label: &str,
    hint: &str,
    checked: bool,
    key: &str,
    toggle: fn(&mut SetupState),
) -> El {
    let c = &k.c;
    row()
        .w_full()
        .px(16.0)
        .py(11.0)
        .gap(12.0)
        .center_y()
        .justify_between()
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(2.0)
                .child(text(label).font(k.ty.ui_medium).color(c.text_base))
                .child(text(hint).font(k.ty.caption()).color(c.text_muted)),
        )
        .child(
            Switch::new(checked)
                .web()
                .on_toggle(toggle)
                .build(k)
                .label(label)
                .key(key.to_string()),
        )
}

fn app_logo_pixels() -> &'static Pixels {
    static LOGO_PIXELS: OnceLock<Pixels> = OnceLock::new();
    LOGO_PIXELS.get_or_init(|| {
        let image = image::load_from_memory(crate::LOGO)
            .unwrap_or_else(|err| panic!("embedded Ranga logo must be a valid image: {err}"))
            .into_rgba8();
        let image = image::imageops::resize(&image, 76, 76, image::imageops::FilterType::Lanczos3);
        let pixels = Pixels::new();
        pixels.set(image.width(), image.height(), image.into_raw());
        pixels
    })
}
