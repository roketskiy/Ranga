//! Rune view tree for the Ranga automated manga translation workbench.

use manga_core::ArchiveFormat;
use rune::Color;
use rune::Cx;
use rune::El;
use rune::FileDialogOptions;
use rune::ScrollSpec;
use rune::SurfaceFit;
use rune::col;
use rune::el;
use rune::row;
use rune::text;
use rune::text_input;
use rune::tok;
use rune::tok::Theme;
use rune::tok::radius;
use rune::tok::space;
use rune::tok::type_;

use crate::state::EngineKind;
use crate::state::PreviewMode;
use crate::state::SingleStage;
use crate::state::WorkbenchState;

const ACCENT_GREEN: Color = Color { r: 0.22, g: 0.78, b: 0.52, a: 1.0 };
const ACCENT_AMBER: Color = Color { r: 0.94, g: 0.68, b: 0.24, a: 1.0 };
const ACCENT_RED: Color = Color { r: 0.88, g: 0.34, b: 0.36, a: 1.0 };

/// Builds the full three-column workbench layout.
pub fn build_view(state: &WorkbenchState, cx: &mut Cx<WorkbenchState>) -> El {
    let t = tok::theme(cx.system_dark());
    let [top, right, bottom, left] = cx.safe_area();
    let accent = tok::accent(0, cx.system_dark());

    let main_area = row()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(space::S2)
        .child(left_sidebar(state, t, accent))
        .child(center_canvas(state, t, accent))
        .child(right_inspector(state, t, accent));

    col()
        .key("workbench-root")
        .w_full()
        .h_full()
        .pt(space::S2 + top)
        .pr(space::S2 + right)
        .pb(space::S2 + bottom)
        .pl(space::S2 + left)
        .gap(space::S2)
        .fill(t.bg)
        .on_drop_hover(|s: &mut WorkbenchState, over, _| {
            s.drop_hover = over;
        })
        .on_drop_files(|s: &mut WorkbenchState, paths, _| {
            s.drop_hover = false;
            s.import_dropped_paths(paths);
        })
        .child(top_toolbar(state, t, accent))
        .child(progress_banner(state, t, accent))
        .child(main_area)
}

fn top_toolbar(state: &WorkbenchState, t: Theme, accent: Color) -> El {
    let import_file = action_btn("import-file", "导入 CBZ / ZIP / 图片", t.control_off, t.text)
        .on_press_tx(|_: &mut WorkbenchState, tx| {
            let opts = FileDialogOptions {
                title: "选择漫画压缩包或图片".to_string(),
                ..FileDialogOptions::default()
            }
            .filter("漫画文件", &["cbz", "zip", "png", "jpg", "jpeg", "webp"]);
            tx.open_file(opts, |s: &mut WorkbenchState, res, _| {
                if let Ok(Some(path)) = res {
                    s.import_input_path(&path);
                }
            });
        });

    let import_dir = action_btn("import-folder", "导入文件夹", t.control_off, t.text)
        .on_press_tx(|_: &mut WorkbenchState, tx| {
            let opts = FileDialogOptions {
                title: "选择漫画图片文件夹".to_string(),
                ..FileDialogOptions::default()
            };
            tx.open_folder(opts, |s: &mut WorkbenchState, res, _| {
                if let Ok(Some(path)) = res {
                    s.import_input_path(&path);
                }
            });
        });

    let run_btn = if state.running {
        action_btn("stop-pipeline", "停止流水线", ACCENT_RED, Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 })
            .on_press(|s: &mut WorkbenchState| s.stop_pipeline())
    } else {
        action_btn("start-pipeline", "开始全自动翻译", accent, Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 })
            .on_press(|s: &mut WorkbenchState| s.start_auto_pipeline())
    };

    let follow_label = if state.auto_follow { "自动跟随进度：开" } else { "自动跟随进度：关" };
    let follow_btn = action_btn(
        "toggle-follow",
        follow_label,
        if state.auto_follow { accent.alpha(0.20) } else { t.control_off },
        t.text,
    )
    .on_press(|s: &mut WorkbenchState| s.auto_follow = !s.auto_follow);

    let export_archive = action_btn("export-cbz", "导出 CBZ / ZIP", ACCENT_GREEN, Color { r: 0.05, g: 0.12, b: 0.08, a: 1.0 })
        .on_press_tx(|s: &mut WorkbenchState, tx| {
            let default_name = format!("{}_zh.cbz", s.project.title);
            let opts = FileDialogOptions {
                title: "导出翻译漫画压缩包".to_string(),
                file_name: Some(default_name),
                ..FileDialogOptions::default()
            }
            .filter("CBZ 漫画包", &["cbz"])
            .filter("ZIP 压缩包", &["zip"]);
            tx.save_file(opts, |s: &mut WorkbenchState, res, _| {
                if let Ok(Some(path)) = res {
                    let fmt = ArchiveFormat::from_output_path(&path);
                    s.export_to_path(&path, fmt);
                }
            });
        });

    let export_dir = action_btn("export-folder", "导出目录", t.control_off, t.text)
        .on_press_tx(|_: &mut WorkbenchState, tx| {
            let opts = FileDialogOptions {
                title: "选择导出图片目录".to_string(),
                ..FileDialogOptions::default()
            };
            tx.open_folder(opts, |s: &mut WorkbenchState, res, _| {
                if let Ok(Some(path)) = res {
                    s.export_to_path(&path, ArchiveFormat::Folder);
                }
            });
        });

    row()
        .key("toolbar")
        .w_full()
        .px(space::S3)
        .py(space::S2)
        .radius(radius::MD)
        .fill(t.card)
        .border(1.0, t.card_border)
        .justify_between()
        .center_y()
        .child(
            row()
                .gap(space::S2)
                .center_y()
                .child(text("Ranga · 日漫自动翻译工作台").font(type_::TITLE).color(t.text))
                .child(import_file)
                .child(import_dir),
        )
        .child(
            row()
                .gap(space::S2)
                .center_y()
                .child(follow_btn)
                .child(run_btn)
                .child(export_archive)
                .child(export_dir),
        )
}

fn progress_banner(state: &WorkbenchState, t: Theme, accent: Color) -> El {
    let frac = state.overall_progress();
    let pct = (frac * 100.0).round() as u32;
    let fill_color = if state.running { ACCENT_AMBER } else if pct == 100 { ACCENT_GREEN } else { accent };
    let bar_fill = el()
        .key("progress-fill")
        .h(6.0)
        .w_frac(frac)
        .radius(3.0)
        .fill(fill_color);
    let track = el()
        .key("progress-track")
        .w(260.0)
        .h(6.0)
        .radius(3.0)
        .fill(t.control_off)
        .child(bar_fill);

    let border_color = if state.drop_hover { accent } else { t.card_border };
    row()
        .key("status-banner")
        .w_full()
        .px(space::S3)
        .py(space::S2)
        .radius(radius::SM)
        .fill(t.card)
        .border(if state.drop_hover { 2.0 } else { 1.0 }, border_color)
        .justify_between()
        .center_y()
        .child(
            text(state.status_line.as_str())
                .font(type_::BODY)
                .color(t.text_secondary)
                .truncate()
                .shrink(),
        )
        .child(
            row()
                .gap(space::S2)
                .center_y()
                .child(text(format!("{} · {}%", state.current_stage_label, pct)).font(type_::LABEL).color(t.text))
                .child(track),
        )
}

fn left_sidebar(state: &WorkbenchState, t: Theme, accent: Color) -> El {
    let mut page_list = col().key("page-list").w_full().gap(4.0);
    if state.project.pages.is_empty() {
        page_list = page_list.child(
            col()
                .w_full()
                .padding(space::S3)
                .radius(radius::SM)
                .fill(t.control_off.alpha(0.45))
                .child(text("暂无页面").font(type_::LABEL).color(t.text))
                .child(
                    text("将 .cbz / .zip / 图片拖入窗口，或点击上方导入按钮。")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    } else {
        for page in &state.project.pages {
            let idx = page.index;
            let active = idx == state.selected_page;
            let bg = if active { accent.alpha(0.22) } else { t.control_off.alpha(0.45) };
            let border = if active { accent } else { t.card_border };
            let item = col()
                .key(format!("page-item-{idx}"))
                .w_full()
                .px(space::S2)
                .py(space::S1)
                .radius(radius::SM)
                .fill(bg)
                .border(1.0, border)
                .on_press(move |s: &mut WorkbenchState| s.select_page(idx))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .child(text(format!("#{} {}", idx + 1, page.name)).font(type_::LABEL).color(t.text).truncate().shrink())
                        .child(text(format!("{}框", page.bubbles.len())).font(type_::LABEL).color(t.text_secondary)),
                )
                .child(text(page.stage.label_zh()).font(type_::BODY).color(t.text_secondary));
            page_list = page_list.child(item);
        }
    }

    let engine_panel = translation_engine_panel(state, t, accent);

    col()
        .key("left-sidebar")
        .w(280.0)
        .h_full()
        .min_h(0.0)
        .gap(space::S2)
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .padding(space::S2)
                .gap(space::S2)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .child(text(format!("页面队列（{} 页）", state.project.pages.len())).font(type_::TITLE).color(t.text))
                .child(
                    page_list
                        .scroll(ScrollSpec { stick_bottom: false })
                        .grow(1.0)
                        .min_h(0.0)
                        .w_full(),
                ),
        )
        .child(engine_panel)
}

fn translation_engine_panel(state: &WorkbenchState, t: Theme, accent: Color) -> El {
    let is_local = state.engine_kind == EngineKind::LocalHyMt3;
    let local_tab = action_btn(
        "engine-local",
        "本地 Hy-MT3",
        if is_local { accent } else { t.control_off },
        if is_local { Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 } } else { t.text },
    )
    .on_press(|s: &mut WorkbenchState| {
        s.engine_kind = EngineKind::LocalHyMt3;
        s.apply_engine_settings();
    });

    let remote_tab = action_btn(
        "engine-remote",
        "远程 OpenAI",
        if !is_local { accent } else { t.control_off },
        if !is_local { Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 } } else { t.text },
    )
    .on_press(|s: &mut WorkbenchState| {
        s.engine_kind = EngineKind::RemoteOpenAi;
        s.apply_engine_settings();
    });

    let mut fields = col().w_full().gap(6.0);
    if is_local {
        fields = fields
            .child(text("GGUF 模型路径（tencent/Hy-MT3-1.8B）").font(type_::LABEL).color(t.text_secondary))
            .child(
                text_input(&state.local_model_path, type_::BODY)
                    .key("local-model-input")
                    .label("GGUF 模型路径")
                    .w_full()
                    .h(32.0)
                    .px(8.0)
                    .radius(radius::SM)
                    .fill(t.bg)
                    .color(t.text)
                    .on_edit(|s: &mut WorkbenchState| &mut s.local_model_path),
            );
    } else {
        fields = fields
            .child(text("OpenAI Base URL").font(type_::LABEL).color(t.text_secondary))
            .child(
                text_input(&state.remote_base_url, type_::BODY)
                    .key("remote-url-input")
                    .label("OpenAI Base URL")
                    .w_full()
                    .h(30.0)
                    .px(8.0)
                    .radius(radius::SM)
                    .fill(t.bg)
                    .color(t.text)
                    .on_edit(|s: &mut WorkbenchState| &mut s.remote_base_url),
            )
            .child(text("API Key").font(type_::LABEL).color(t.text_secondary))
            .child(
                text_input(&state.remote_api_key, type_::BODY)
                    .key("remote-key-input")
                    .label("OpenAI API Key")
                    .placeholder("sk-...", t.text_secondary)
                    .w_full()
                    .h(30.0)
                    .px(8.0)
                    .radius(radius::SM)
                    .fill(t.bg)
                    .color(t.text)
                    .on_edit(|s: &mut WorkbenchState| &mut s.remote_api_key),
            )
            .child(text("模型名称").font(type_::LABEL).color(t.text_secondary))
            .child(
                text_input(&state.remote_model, type_::BODY)
                    .key("remote-model-input")
                    .label("远程模型名称")
                    .w_full()
                    .h(30.0)
                    .px(8.0)
                    .radius(radius::SM)
                    .fill(t.bg)
                    .color(t.text)
                    .on_edit(|s: &mut WorkbenchState| &mut s.remote_model),
            );
    }

    fields = fields
        .child(text("代理地址（模型下载与远程接口）").font(type_::LABEL).color(t.text_secondary))
        .child(
            text_input(&state.proxy_url, type_::BODY)
                .key("proxy-input")
                .label("代理地址")
                .w_full()
                .h(30.0)
                .px(8.0)
                .radius(radius::SM)
                .fill(t.bg)
                .color(t.text)
                .on_edit(|s: &mut WorkbenchState| &mut s.proxy_url),
        )
        .child(text("单步调试参数（气泡阈值 / 文字阈值 / 字号倍率）").font(type_::LABEL).color(t.text_secondary))
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(
                    text_input(&state.bubble_thresh_input, type_::BODY)
                        .key("bubble-thresh-input")
                        .label("气泡阈值")
                        .grow(1.0)
                        .h(28.0)
                        .px(6.0)
                        .radius(radius::SM)
                        .fill(t.bg)
                        .color(t.text)
                        .on_edit(|s: &mut WorkbenchState| &mut s.bubble_thresh_input),
                )
                .child(
                    text_input(&state.text_thresh_input, type_::BODY)
                        .key("text-thresh-input")
                        .label("文字阈值")
                        .grow(1.0)
                        .h(28.0)
                        .px(6.0)
                        .radius(radius::SM)
                        .fill(t.bg)
                        .color(t.text)
                        .on_edit(|s: &mut WorkbenchState| &mut s.text_thresh_input),
                )
                .child(
                    text_input(&state.font_scale_input, type_::BODY)
                        .key("font-scale-input")
                        .label("字号倍率")
                        .grow(1.0)
                        .h(28.0)
                        .px(6.0)
                        .radius(radius::SM)
                        .fill(t.bg)
                        .color(t.text)
                        .on_edit(|s: &mut WorkbenchState| &mut s.font_scale_input),
                ),
        );

    col()
        .key("engine-panel")
        .w_full()
        .padding(space::S2)
        .gap(space::S2)
        .radius(radius::MD)
        .fill(t.card)
        .border(1.0, t.card_border)
        .child(text("翻译引擎设置").font(type_::TITLE).color(t.text))
        .child(row().w_full().gap(6.0).child(local_tab).child(remote_tab))
        .child(fields)
}

fn center_canvas(state: &WorkbenchState, t: Theme, accent: Color) -> El {
    let modes = [
        PreviewMode::BestResult,
        PreviewMode::Final,
        PreviewMode::Inpainted,
        PreviewMode::Overlay,
        PreviewMode::Original,
        PreviewMode::SplitCompare,
    ];
    let mut tabs = row().w_full().gap(6.0);
    for mode in modes {
        let active = state.preview_mode == mode;
        let btn = action_btn(
            &format!("mode-{mode:?}"),
            mode.label(),
            if active { accent } else { t.control_off },
            if active { Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 } } else { t.text },
        )
        .on_press(move |s: &mut WorkbenchState| s.set_preview_mode(mode));
        tabs = tabs.child(btn);
    }

    let viewport = if state.project.pages.is_empty() {
        col()
            .key("empty-canvas")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .center()
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(text("拖入漫画 .cbz / .zip / 图片开始处理").font(type_::TITLE).color(t.text_secondary))
    } else if state.preview_mode == PreviewMode::SplitCompare {
        row()
            .key("split-canvas")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .gap(space::S2)
            .child(
                el().key("orig-pane")
                    .grow(1.0)
                    .h_full()
                    .radius(radius::SM)
                    .fill(t.bg)
                    .pixels_fit(&state.original_pixels, SurfaceFit::Fit),
            )
            .child(
                el().key("stage-pane")
                    .grow(1.0)
                    .h_full()
                    .radius(radius::SM)
                    .fill(t.bg)
                    .pixels_fit(&state.stage_pixels, SurfaceFit::Fit),
            )
    } else {
        el().key("single-canvas")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .radius(radius::SM)
            .fill(t.bg)
            .pixels_fit(&state.stage_pixels, SurfaceFit::Fit)
    };

    let stages = [
        SingleStage::Bubbles,
        SingleStage::TextLoc,
        SingleStage::Ocr,
        SingleStage::Inpaint,
        SingleStage::Translate,
        SingleStage::Typeset,
    ];
    let mut stage_bar = row().key("single-stage-bar").w_full().gap(6.0).center_y();
    stage_bar = stage_bar.child(text("单步测试：").font(type_::LABEL).color(t.text_secondary));
    for st in stages {
        let btn = action_btn(&format!("stage-{st:?}"), st.label(), t.control_off, t.text)
            .on_press(move |s: &mut WorkbenchState| s.run_single_stage_test(st));
        stage_bar = stage_bar.child(btn);
    }

    col()
        .key("center-canvas")
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .min_h(0.0)
        .padding(space::S2)
        .gap(space::S2)
        .radius(radius::MD)
        .fill(t.card)
        .border(1.0, t.card_border)
        .child(tabs)
        .child(stage_bar)
        .child(viewport)
}

fn right_inspector(state: &WorkbenchState, t: Theme, accent: Color) -> El {
    let retranslate_btn = action_btn("retranslate-page", "重翻本页", t.control_off, t.text)
        .on_press(|s: &mut WorkbenchState| s.retranslate_active_page());
    let apply_btn = action_btn("apply-rerender", "应用并重绘", accent, Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 })
        .on_press(|s: &mut WorkbenchState| s.apply_edits_and_rerender());

    let mut list = col().key("bubble-list").w_full().gap(space::S2);
    if let Some(page) = state.project.pages.get(state.selected_page) {
        let mut ordered = page.bubbles.clone();
        ordered.sort_by_key(|b| b.reading_order);

        if ordered.is_empty() {
            list = list.child(
                text("当前页尚未检测到气泡，启动流水线后将自动填充。")
                    .font(type_::BODY)
                    .color(t.text_secondary)
                    .wrap(),
            );
        } else {
            for bubble in ordered {
                let bid = bubble.id;
                let edit_ref = state.bubble_edits.iter().find(|e| e.bubble_id == bid);
                let kind_tag = WorkbenchState::bubble_kind_label(bubble.kind);
                let orient_tag = match bubble.layout_override {
                    Some(manga_core::TextOrientation::Vertical) => "竖排(手动)",
                    Some(manga_core::TextOrientation::Horizontal) => "横排(手动)",
                    None => "竖/横自动",
                };

                let valid_confs: Vec<f32> = bubble
                    .lines
                    .iter()
                    .filter(|l| !l.is_furigana && !l.text_ja.is_empty())
                    .map(|l| l.confidence)
                    .collect();
                let conf_badge = if valid_confs.is_empty() {
                    String::new()
                } else {
                    let avg = valid_confs.iter().sum::<f32>() / valid_confs.len() as f32;
                    format!(" · {:.0}%", avg * 100.0)
                };

                let mut card = col()
                    .key(format!("bubble-card-{bid}"))
                    .w_full()
                    .padding(space::S2)
                    .gap(6.0)
                    .radius(radius::SM)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .center_y()
                            .child(
                                text(format!("#{} · {kind_tag}{conf_badge}", bubble.reading_order + 1))
                                    .font(type_::LABEL)
                                    .color(accent),
                            )
                            .child(
                                action_btn(&format!("orient-{bid}"), orient_tag, t.control_off, t.text_secondary)
                                    .on_press(move |s: &mut WorkbenchState| s.toggle_bubble_orientation(bid)),
                            ),
                    )
                    .child(
                        text(format!("日文：{}", if bubble.source_ja.is_empty() { "（未识别）" } else { &bubble.source_ja }))
                            .font(type_::BODY)
                            .color(t.text_secondary)
                            .wrap(),
                    );

                if let Some(entry) = edit_ref {
                    let field = text_input(&entry.edit_zh, type_::BODY)
                        .key(format!("bubble-zh-{bid}"))
                        .label(format!("气泡 {} 译文", bubble.reading_order + 1))
                        .placeholder("输入中文译文…", t.text_secondary)
                        .w_full()
                        .h(34.0)
                        .px(8.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .color(t.text)
                        .on_edit(move |s: &mut WorkbenchState| {
                            if let Some(entry) = s.bubble_edits.iter_mut().find(|e| e.bubble_id == bid) {
                                &mut entry.edit_zh
                            } else {
                                &mut s.scratch_edit
                            }
                        })
                        .on_submit(|s: &mut WorkbenchState, _| s.apply_edits_and_rerender());
                    card = card.child(field);
                }

                list = list.child(card);
            }
        }
    }

    col()
        .key("right-inspector")
        .w(320.0)
        .h_full()
        .min_h(0.0)
        .padding(space::S2)
        .gap(space::S2)
        .radius(radius::MD)
        .fill(t.card)
        .border(1.0, t.card_border)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(text("气泡识别与校对").font(type_::TITLE).color(t.text))
                .child(row().gap(6.0).child(retranslate_btn).child(apply_btn)),
        )
        .child(
            list.scroll(ScrollSpec { stick_bottom: false })
                .grow(1.0)
                .min_h(0.0)
                .w_full(),
        )
}

fn action_btn(key: &str, label: &str, fill: Color, fg: Color) -> El {
    el().key(key.to_string())
        .role("button")
        .label(label.to_string())
        .focusable(true)
        .h(30.0)
        .px(10.0)
        .center()
        .radius(radius::SM)
        .fill(fill)
        .child(text(label.to_string()).font(type_::LABEL).color(fg))
}
