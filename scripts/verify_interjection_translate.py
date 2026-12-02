"""End-to-end verification: kana interjection bubbles are translated again.

Regression guard for the removal of the pure-interjection preservation rule:
interjections ("きゃー", "あっ") must reach the translation backend and receive
Chinese output, while hearts/symbols ("♥") and empty OCR stay preserved untouched.
Runs manga-cli stage-translate against a local mock OpenAI server (no GPU needed).
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import subprocess
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "artifacts" / "interjection-e2e"
REPLIES = {"1": "呀——", "2": "啊", "3": "你好"}


class MockOpenAiHandler(BaseHTTPRequestHandler):
    received: list[str] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        MockOpenAiHandler.received.append(body["messages"][-1]["content"])
        payload = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": json.dumps(REPLIES, ensure_ascii=False)}}]},
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args) -> None:
        return


def bubble(bid: int, order: int, ja: str) -> dict:
    rect = {"x": 10.0, "y": 10.0, "width": 80.0, "height": 60.0}
    return {
        "id": bid,
        "reading_order": order,
        "kind": "Speech",
        "bbox": rect,
        "contour": [
            {"x": 10.0, "y": 10.0},
            {"x": 90.0, "y": 10.0},
            {"x": 90.0, "y": 70.0},
            {"x": 10.0, "y": 70.0},
        ],
        "safe_rect": rect,
        "inpaint_mode": {"BubbleSolidFill": {"rgba": [255, 255, 255, 255]}},
        "lines": [],
        "source_ja": ja,
        "translated_zh": "",
        "layout_override": None,
        "font_scale_override": None,
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    page = {
        "index": 0,
        "name": "interjection-e2e.png",
        "width": 200,
        "height": 200,
        "stage": "OcrDone",
        "bubbles": [
            bubble(1, 0, "きゃー"),
            bubble(2, 1, "♥"),
            bubble(3, 2, "あっ"),
            bubble(4, 3, "こんにちは"),
            bubble(5, 4, ""),
        ],
        "source_image_path": "interjection-e2e.png",
    }
    page_json = WORK / "page.json"
    page_json.write_text(json.dumps(page, ensure_ascii=False, indent=2), encoding="utf-8")

    server = HTTPServer(("127.0.0.1", 0), MockOpenAiHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out_dir = WORK / "out"
    try:
        cmd = [
            str(REPO / "target" / "debug" / "manga-cli.exe"),
            "stage-translate",
            str(page_json),
            str(out_dir),
            "--backend", "remote",
            "--url", f"http://127.0.0.1:{port}/v1",
            "--key", "test-key",
            "--model", "test-model",
        ]
        proc = subprocess.run(
            cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120
        )
        assert proc.returncode == 0, f"stage-translate failed:\n{proc.stdout}\n{proc.stderr}"
    finally:
        server.shutdown()

    assert len(MockOpenAiHandler.received) == 1, f"expected one batch request, got {len(MockOpenAiHandler.received)}"
    prompt = MockOpenAiHandler.received[0]
    for src in ("きゃー", "あっ", "こんにちは"):
        assert src in prompt, f"interjection/dialogue {src!r} was not sent to the backend"
    assert "♥" not in prompt, "heart symbol must stay preserved and never reach the backend"

    result = json.loads((out_dir / "stage5_translated.json").read_text(encoding="utf-8"))
    zh = [b["translated_zh"] for b in result["bubbles"]]
    assert zh == ["呀——", "", "啊", "你好", ""], f"unexpected translations: {zh}"
    print("PASS: interjections translated (きゃー->呀——, あっ->啊); hearts and empty marks preserved")


if __name__ == "__main__":
    main()
