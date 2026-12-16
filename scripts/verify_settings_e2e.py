"""End-to-end GUI verification for Ranga settings persistence, 2s toast lifecycle, and undo."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
EXE_PATH = REPO_ROOT / "target" / "debug" / "Ranga.exe"
OUT_DIR = REPO_ROOT / "artifacts" / "e2e-settings"
SETTINGS_PATH = OUT_DIR / "settings.json"


def run_ranga(args: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["RANGA_SETTINGS_PATH"] = str(SETTINGS_PATH)
    env.pop("RANGA_OPENAI_API_KEY", None)
    cmd = [str(EXE_PATH), "--scene", "settings", *args]
    res = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        timeout=timeout,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Ranga exited with {res.returncode}\ncmd: {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    return res


def write_script(name: str, events: list[dict]) -> Path:
    path = OUT_DIR / name
    path.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_tree(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["accessibility"]


def walk_nodes(node: dict):
    yield node
    for child in node.get("children", []):
        yield from walk_nodes(child)


def find_node(root: dict, *, key: str | None = None, role: str | None = None, name: str | None = None) -> dict | None:
    for node in walk_nodes(root):
        if key is not None and node.get("key") != key:
            continue
        if role is not None and node.get("role") != role:
            continue
        if name is not None and node.get("name") != name:
            continue
        return node
    return None


def bounds_center(node: dict) -> tuple[float, float]:
    x, y, w, h = node["bounds"]
    return (x + w * 0.5, y + h * 0.5)


def collect_texts(node: dict) -> list[str]:
    texts: list[str] = []
    for n in walk_nodes(node):
        if n.get("name"):
            texts.append(n["name"])
        if n.get("description"):
            texts.append(n["description"])
        if n.get("value"):
            texts.append(n["value"])
    return texts


def read_settings_json() -> dict:
    assert SETTINGS_PATH.is_file(), f"Missing persisted settings file: {SETTINGS_PATH}"
    return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))


def step1_discover_remote_menu_point() -> tuple[float, float]:
    script = write_script(
        "step1_menu.json",
        [
            {"t": 0.05, "type": "tap", "key": "settings-engine-trigger"},
            {"t": 0.25, "type": "mark", "name": "menu_open"},
        ],
    )
    tree_path = OUT_DIR / "step1_menu_tree.json"
    run_ranga(["--script", str(script), "--at", "mark:menu_open", "--tree", str(tree_path)])
    root = load_tree(tree_path)
    remote_item = find_node(root, name="远程 OpenAI")
    if remote_item is None:
        # Fallback: locate menu item inside open menu popup by label text.
        for node in walk_nodes(root):
            if node.get("name") == "远程 OpenAI" or (
                isinstance(node.get("label"), str) and "远程 OpenAI" in node["label"]
            ):
                remote_item = node
                break
    assert remote_item is not None, f"Could not find '远程 OpenAI' menu item in {tree_path}"
    return bounds_center(remote_item)


def step2_edit_settings_and_verify_2s_toast(remote_xy: tuple[float, float]) -> None:
    if SETTINGS_PATH.exists():
        SETTINGS_PATH.unlink()

    events = [
        {"t": 0.05, "type": "tap", "key": "settings-engine-trigger"},
        {"t": 0.20, "type": "tap", "x": remote_xy[0], "y": remote_xy[1]},
        {"t": 0.35, "type": "tap", "key": "settings-remote-url"},
        {"t": 0.45, "type": "key", "name": "a", "cmd": True},
        {"t": 0.50, "paste": "https://api.example.test/v1"},
        {"t": 0.65, "type": "tap", "key": "settings-remote-key"},
        {"t": 0.75, "type": "key", "name": "a", "cmd": True},
        {"t": 0.80, "paste": "sk-secret-e2e-token"},
        {"t": 0.95, "type": "tap", "key": "settings-remote-model"},
        {"t": 1.05, "type": "key", "name": "a", "cmd": True},
        {"t": 1.10, "paste": "deepseek-chat"},
        {"t": 1.25, "type": "tap", "key": "settings-proxy"},
        {"t": 1.35, "type": "key", "name": "a", "cmd": True},
        {"t": 1.40, "type": "key", "name": "Backspace"},
        {"t": 1.55, "type": "tap", "key": "settings-nav-Thresholds"},
        {"t": 1.70, "type": "tap", "key": "settings-bubble-thresh"},
        {"t": 1.80, "type": "key", "name": "a", "cmd": True},
        {"t": 1.85, "type": "type", "text": "0.35", "every": 0.03},
        {"t": 2.05, "type": "tap", "key": "settings-nav-General"},
        {"t": 2.20, "type": "tap", "key": "settings-auto-clean"},
        # Move pointer away from the bottom-right toast region so hover pause doesn't keep it open.
        {"t": 2.30, "type": "move", "x": 20.0, "y": 20.0},
        {"t": 2.35, "type": "mark", "name": "toast_visible"},
        {"t": 4.55, "type": "mark", "name": "toast_expired"},
    ]
    script = write_script("step2_edit_all.json", events)

    visible_tree_path = OUT_DIR / "step2_toast_visible_tree.json"
    visible_snap_path = OUT_DIR / "step2_toast_visible.png"
    run_ranga(
        [
            "--script",
            str(script),
            "--at",
            "mark:toast_visible",
            "--tree",
            str(visible_tree_path),
            "--snap",
            str(visible_snap_path),
        ]
    )

    visible_root = load_tree(visible_tree_path)
    toast_node = find_node(visible_root, key="settings-toast")
    assert toast_node is not None, "Expected settings toast to be visible right after change"
    toast_texts = collect_texts(toast_node)
    assert any("设置已保存" in s for s in toast_texts), f"Unexpected toast title/texts: {toast_texts}"
    assert any("自动清理中间产物" in s for s in toast_texts), f"Expected change description in toast: {toast_texts}"
    undo_btn = find_node(toast_node, role="button", name="撤销")
    assert undo_btn is not None, f"Expected Undo button in toast: {toast_texts}"

    # Verify API key is never leaked in toast text if we inspect API key edit toast separately.
    saved = read_settings_json()
    assert saved["engine"] == "remote_open_ai", saved
    assert saved["remote_base_url"] == "https://api.example.test/v1", saved
    assert saved["remote_api_key"] == "sk-secret-e2e-token", saved
    assert saved["remote_model"] == "deepseek-chat", saved
    assert saved["proxy_url"] is None, saved
    assert abs(saved["bubble_score_thresh"] - 0.35) < 1e-4, saved
    assert saved["auto_clean_intermediates"] is False, saved

    # Re-run from a clean file so the toggle switch starts from the same initial state.
    if SETTINGS_PATH.exists():
        SETTINGS_PATH.unlink()
    expired_tree_path = OUT_DIR / "step2_toast_expired_tree.json"
    expired_snap_path = OUT_DIR / "step2_toast_expired.png"
    run_ranga(
        [
            "--script",
            str(script),
            "--at",
            "mark:toast_expired",
            "--tree",
            str(expired_tree_path),
            "--snap",
            str(expired_snap_path),
        ]
    )
    expired_root = load_tree(expired_tree_path)
    assert find_node(expired_root, key="settings-toast") is None, "Toast should auto-dismiss after 2s"
    assert read_settings_json()["auto_clean_intermediates"] is False
    print("PASS: step 2 (immediate persistence, toast content, 2s auto-dismiss)")


def step3_verify_undo_and_invalid_input() -> None:
    # First trigger threshold change to locate the exact Undo button coordinates and verify invalid intermediate state.
    probe_events = [
        {"t": 0.05, "type": "tap", "key": "settings-nav-Thresholds"},
        {"t": 0.20, "type": "tap", "key": "settings-bubble-thresh"},
        {"t": 0.30, "type": "key", "name": "a", "cmd": True},
        {"t": 0.35, "type": "type", "text": "abc", "every": 0.02},
        {"t": 0.50, "type": "mark", "name": "invalid_toast"},
        {"t": 0.55, "type": "key", "name": "a", "cmd": True},
        {"t": 0.60, "type": "type", "text": "0.65", "every": 0.03},
        {"t": 0.80, "type": "move", "x": 20.0, "y": 20.0},
        {"t": 0.85, "type": "mark", "name": "undo_ready"},
    ]
    probe_script = write_script("step3_probe_undo.json", probe_events)
    invalid_tree_path = OUT_DIR / "step3_invalid_tree.json"
    run_ranga(["--script", str(probe_script), "--at", "mark:invalid_toast", "--tree", str(invalid_tree_path)])
    invalid_root = load_tree(invalid_tree_path)
    invalid_toast = find_node(invalid_root, key="settings-toast")
    assert invalid_toast is not None, "Expected invalid format toast"
    assert any("格式暂未生效" in s for s in collect_texts(invalid_toast))
    # Invalid input must NOT overwrite persisted 0.35!
    assert abs(read_settings_json()["bubble_score_thresh"] - 0.35) < 1e-4

    # Reset settings.json to 0.35 before the clean undo run because probe_script updated it to 0.65.
    saved = read_settings_json()
    saved["bubble_score_thresh"] = 0.35
    SETTINGS_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")

    # Re-run to get undo_ready tree and coordinates while settings starts at 0.35.
    undo_ready_tree_path = OUT_DIR / "step3_undo_ready_tree.json"
    undo_ready_snap_path = OUT_DIR / "step3_undo_ready.png"
    run_ranga(
        [
            "--script",
            str(probe_script),
            "--at",
            "mark:undo_ready",
            "--tree",
            str(undo_ready_tree_path),
            "--snap",
            str(undo_ready_snap_path),
        ]
    )
    undo_ready_root = load_tree(undo_ready_tree_path)
    toast_node = find_node(undo_ready_root, key="settings-toast")
    assert toast_node is not None, "Expected saved toast before undo"
    toast_texts = collect_texts(toast_node)
    assert any("0.35 → 0.65" in s for s in toast_texts), f"Expected '0.35 → 0.65' in toast: {toast_texts}"
    undo_btn = find_node(toast_node, role="button", name="撤销")
    assert undo_btn is not None, "Expected Undo button"
    ux, uy = bounds_center(undo_btn)

    # Restore 0.35 then run full script including clicking Undo and waiting 2.2s for Undone toast to expire.
    saved["bubble_score_thresh"] = 0.35
    SETTINGS_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")

    undo_events = probe_events + [
        {"t": 0.95, "type": "tap", "x": ux, "y": uy},
        {"t": 1.10, "type": "move", "x": 20.0, "y": 20.0},
        {"t": 1.15, "type": "mark", "name": "after_undo"},
        {"t": 3.30, "type": "mark", "name": "after_undo_expired"},
    ]
    undo_script = write_script("step3_exec_undo.json", undo_events)

    after_undo_tree_path = OUT_DIR / "step3_after_undo_tree.json"
    after_undo_snap_path = OUT_DIR / "step3_after_undo.png"
    run_ranga(
        [
            "--script",
            str(undo_script),
            "--at",
            "mark:after_undo",
            "--tree",
            str(after_undo_tree_path),
            "--snap",
            str(after_undo_snap_path),
        ]
    )
    after_undo_root = load_tree(after_undo_tree_path)
    undone_toast = find_node(after_undo_root, key="settings-toast")
    assert undone_toast is not None, "Expected Undone confirmation toast"
    undone_texts = collect_texts(undone_toast)
    assert any("已撤销更改" in s for s in undone_texts), f"Unexpected undone toast: {undone_texts}"
    assert find_node(undone_toast, role="button", name="撤销") is None, "Undone toast should not show Undo again"

    bubble_input = find_node(after_undo_root, role="text-input", name="气泡阈值")
    assert bubble_input is not None
    assert bubble_input.get("value") == "0.35", f"Expected bubble threshold restored to 0.35, got {bubble_input}"
    assert abs(read_settings_json()["bubble_score_thresh"] - 0.35) < 1e-4

    after_undo_expired_tree = OUT_DIR / "step3_after_undo_expired_tree.json"
    run_ranga(
        [
            "--script",
            str(undo_script),
            "--at",
            "mark:after_undo_expired",
            "--tree",
            str(after_undo_expired_tree),
        ]
    )
    assert find_node(load_tree(after_undo_expired_tree), key="settings-toast") is None
    print("PASS: step 3 (invalid input protection, grouped undo rollback, undone toast auto-dismiss)")


def step4_verify_restart_persistence() -> None:
    engine_tree = OUT_DIR / "step4_restarted_engine_tree.json"
    engine_snap = OUT_DIR / "step4_restarted_engine.png"
    run_ranga(["--at", "0.1", "--tree", str(engine_tree), "--snap", str(engine_snap)])
    eroot = load_tree(engine_tree)
    engine_combo = find_node(eroot, key="settings-engine-trigger")
    assert engine_combo is not None and engine_combo.get("value") == "远程 OpenAI", engine_combo
    url_input = find_node(eroot, role="text-input", name="Base URL")
    assert url_input is not None and url_input.get("value") == "https://api.example.test/v1", url_input
    model_input = find_node(eroot, role="text-input", name="模型")
    assert model_input is not None and model_input.get("value") == "deepseek-chat", model_input
    proxy_input = find_node(eroot, role="text-input", name="代理地址")
    assert proxy_input is not None and (proxy_input.get("value") or "") == "", proxy_input

    nav_script = write_script(
        "step4_nav.json",
        [
            {"t": 0.05, "type": "tap", "key": "settings-nav-Thresholds"},
            {"t": 0.20, "type": "mark", "name": "thresholds"},
            {"t": 0.30, "type": "tap", "key": "settings-nav-General"},
            {"t": 0.45, "type": "mark", "name": "general"},
        ],
    )
    thresh_tree = OUT_DIR / "step4_restarted_thresholds_tree.json"
    run_ranga(["--script", str(nav_script), "--at", "mark:thresholds", "--tree", str(thresh_tree)])
    troot = load_tree(thresh_tree)
    bubble_input = find_node(troot, role="text-input", name="气泡阈值")
    assert bubble_input is not None and bubble_input.get("value") == "0.35", bubble_input

    gen_tree = OUT_DIR / "step4_restarted_general_tree.json"
    run_ranga(["--script", str(nav_script), "--at", "mark:general", "--tree", str(gen_tree)])
    groot = load_tree(gen_tree)
    auto_clean_switch = find_node(groot, key="settings-auto-clean", role="switch")
    assert auto_clean_switch is not None, groot
    assert "checked" not in auto_clean_switch.get("states", []), auto_clean_switch
    print("PASS: step 4 (fresh restart restores all persisted settings)")


def step5_export_quality() -> None:
    saved = read_settings_json()
    saved.pop('export_quality', None)
    SETTINGS_PATH.write_text(json.dumps(saved), encoding='utf-8')
    nav = [{"t": 0.05, "type": "tap", "key": "settings-nav-General"}]
    trigger = {"t": 0.2, "type": "tap", "key": "settings-export-quality-trigger"}

    def capture(name: str, actions: list[dict]) -> dict:
        script = write_script(name, actions + [{"t": 0.9, "type": "mark", "name": "ready"}])
        tree = OUT_DIR / f"{name}.json.tree"
        run_ranga(["--script", str(script), "--at", "mark:ready", "--tree", str(tree),
                   "--snap", str(OUT_DIR / f"{name}.png")])
        return load_tree(tree)

    menu = capture('quality-menu', nav + [trigger])
    for name in ['智能（推荐）', '高画质', '极致压缩', '无损']:
        assert find_node(menu, name=name), name
    x, y = bounds_center(find_node(menu, name='无损'))
    capture('quality-selected', nav + [trigger, {"t": 0.45, "type": "tap", "x": x, "y": y}])
    assert read_settings_json()['export_quality'] == 'Lossless'
    restarted = capture('quality-restart', nav)
    assert 'PNG' in str(restarted) and '逐像素' in str(restarted)
    print('PASS: export quality menu, migration and restart')


def main() -> None:
    if not EXE_PATH.is_file():
        print(f"Missing {EXE_PATH}; build Ranga first.", file=sys.stderr)
        sys.exit(1)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    remote_xy = step1_discover_remote_menu_point()
    step2_edit_settings_and_verify_2s_toast(remote_xy)
    step3_verify_undo_and_invalid_input()
    step4_verify_restart_persistence()
    step5_export_quality()
    print(f"ALL SETTINGS E2E CHECKS PASSED. Artifacts at {OUT_DIR}")


if __name__ == "__main__":
    main()
