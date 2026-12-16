"""End-to-end verification for Ranga: CBZ/ZIP outputs and Remote OpenAI ChatCompletions protocol."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading
import zipfile
from PIL import Image


class MockOpenAiHandler(BaseHTTPRequestHandler):
    received_requests: list[dict] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        auth = self.headers.get("Authorization", "")
        MockOpenAiHandler.received_requests.append({"path": self.path, "auth": auth, "body": body})

        user_content = body["messages"][-1]["content"]
        # Return valid JSON mapping for page-level structured requests.
        if '"1"' in user_content:
            reply = json.dumps(
                {
                    "1": "早上好，今天天气真不错",
                    "2": "是啊，快去学校吧",
                    "3": "扑通扑通",
                    "4": "两人的新生活就此开始",
                },
                ensure_ascii=False,
            )
        else:
            reply = "远端接口测试译文"

        payload = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": reply}}]},
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:
        return


def verify_archive(path: Path, expected_pages: int) -> None:
    assert path.is_file(), f"Missing archive {path}"
    with zipfile.ZipFile(path, "r") as zf:
        names = [n for n in zf.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg"))]
        assert len(names) == expected_pages, f"Expected {expected_pages} pages in {path}, got {names}"
        for name in names:
            with zf.open(name) as f:
                img = Image.open(f)
                assert img.format == ("PNG" if name.lower().endswith(".png") else "JPEG"), name
                assert img.width > 0 and img.height > 0, f"Invalid image {name}"


def main() -> None:
    verify_archive(Path("artifacts/fixtures/translated_sample.cbz"), 2)
    print("PASS: local Hy-MT3 CBZ output verified")

    server = HTTPServer(("127.0.0.1", 0), MockOpenAiHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        env = os.environ.copy()
        env["RANGA_OPENAI_API_KEY"] = "test-key-123"
        env["RANGA_OPENAI_MODEL"] = "gpt-test-model"
        out_zip = Path("artifacts/fixtures/remote_translated.zip")
        cmd = [
            "target/debug/manga-cli.exe",
            "translate",
            "artifacts/fixtures/sample_manga.zip",
            str(out_zip),
            f"http://127.0.0.1:{port}/v1",
        ]
        res = subprocess.run(cmd, env=env, timeout=180, check=True, capture_output=True, text=True, encoding="utf-8")
        print(res.stdout)
        verify_archive(out_zip, 2)
        assert len(MockOpenAiHandler.received_requests) >= 1, "No OpenAI ChatCompletions requests received"
        first = MockOpenAiHandler.received_requests[0]
        assert first["path"] == "/v1/chat/completions", f"Unexpected path {first['path']}"
        assert first["auth"] == "Bearer test-key-123", f"Unexpected auth {first['auth']}"
        assert first["body"]["model"] == "gpt-test-model"
        print("PASS: remote OpenAI ChatCompletions ZIP output verified")
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
