"""테스트 화면을 내 컴퓨터에서 여는 작은 웹 서버. 표준 라이브러리만 쓴다.

테스트 화면은 인식과 판정을 브라우저 안에서 한다(engine.js, runs.js). 서버는 파일만 내준다.
GitHub Pages에 올린 것과 같은 화면이고, 다른 점은 둘이다.
    /settings.json   내 config.toml에서 바로 만든다
    /model/이름      models 폴더에 같은 이름의 모델이 있으면 그것을 내준다
"""

import json
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..config import Config

WEB = Path(__file__).parent
SETTINGS = WEB / "settings.json"
MAX_RATE = 2.0  # 1초에 분석할 프레임의 기본값이 이보다 커지지 않게 한다. 브라우저에서는 한 장에 1초쯤 걸린다


def settings(config: Config, models: list[str]) -> dict:
    """화면이 쓰는 설정. config.toml의 값을 그대로 옮긴다."""
    timing = config.timing
    return {
        "labels": list(config.shape.labels), "input_size": config.shape.input_size,
        "confidence": config.shape.confidence, "overlap": config.shape.overlap,
        "model": config.shape.model.name, "models": models,
        "rate": min(float(config.camera.frames_per_second), MAX_RATE),
        "timing": {
            "rent_seconds": timing.rent_seconds, "return_seconds": timing.return_seconds,
            "move_confirm_seconds": timing.move_confirm_seconds,
            "return_miss_tolerance_seconds": timing.return_miss_tolerance_seconds,
            "max_frame_gap_seconds": timing.max_frame_gap_seconds,
        },
        "shelf": {"floors": config.shelf.floors, "slots": config.shelf.slots,
                  "edge_tolerance": config.shelf.edge_tolerance},
        "dictionary": config.markers.dictionary, "corners": list(config.markers.corners),
        "kinds": [{"name": k.name, "label": k.label, "marker_ids": list(k.marker_ids)}
                  for k in config.kinds],
    }


def bundled_models() -> list[str]:
    return sorted(p.name for p in (WEB / "model").glob("*.onnx"))


def write_settings(config: Config, path: Path = SETTINGS) -> Path:
    """GitHub Pages에 올릴 settings.json을 만든다. 모델은 web/model 폴더에 있는 것만 적는다."""
    path.write_text(json.dumps(settings(config, bundled_models()), ensure_ascii=False, indent=1) + "\n",
                    "utf-8")
    return path


class _Handler(SimpleHTTPRequestHandler):
    config: Config
    extensions_map = SimpleHTTPRequestHandler.extensions_map | {
        ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
        ".onnx": "application/octet-stream"}

    def log_message(self, format, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # 고친 파일이 바로 보이게 한다
        # 브라우저가 모델을 여러 스레드로 돌릴 수 있게 한다.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def _models(self) -> list[str]:
        local = (p.name for p in self.config.shape.model.parent.glob("*.onnx"))
        return sorted(set(local) | set(bundled_models()))

    def do_GET(self) -> None:
        path = unquote(urlsplit(self.path).path)
        if path == "/settings.json":
            body = json.dumps(settings(self.config, self._models()), ensure_ascii=False).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def translate_path(self, path: str) -> str:
        name = unquote(urlsplit(path).path)
        if name.startswith("/model/") and "/" not in name[7:]:
            local = self.config.shape.model.parent / name[7:]
            if local.suffix == ".onnx" and local.is_file():
                return str(local)
        return super().translate_path(path)


def create_server(config: Config, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    class Handler(_Handler):
        pass

    Handler.config = config
    server = ThreadingHTTPServer((host, port), partial(Handler, directory=str(WEB)))
    server.daemon_threads = True
    return server


def serve(config: Config, host: str, port: int) -> int:
    try:
        server = create_server(config, host, port)
    except OSError as error:
        print(f"서버를 열 수 없습니다({host}:{port}): {error}")
        return 1
    shown = "localhost" if host in ("127.0.0.1", "localhost") else host
    print(f"테스트 화면: http://{shown}:{port}  (끝내려면 Ctrl+C)")
    print("인식과 판정은 브라우저 안에서 합니다. 올린 파일은 서버로 오지 않고 저장되지 않습니다.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
