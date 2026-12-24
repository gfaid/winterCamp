"""테스트 화면의 웹 서버. 표준 라이브러리만 쓴다.

    GET  /                          화면
    GET  /api/info                  고를 수 있는 값과 물품 종류
    GET  /api/runs                  올린 목록
    POST /api/runs?name=파일이름    파일 올리기(본문이 파일 그대로)
    GET  /api/runs/번호?since=n     진행 상태와 n번째부터의 수량 기록
    GET  /api/runs/번호/frames/n    n번째로 분석한 프레임의 기록
    GET  /api/runs/번호/image/n     그 프레임의 사진
    POST /api/runs/번호/cancel      분석 멈추기
    POST /api/runs/번호/feedback    테스터의 의견 남기기

로그인이 없다. 믿을 수 있는 네트워크에서만 연다.
"""

import json
import re
import shutil
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ..config import Config
from .runs import IMAGES, MAX_VIDEO_SECONDS, VERDICTS, VIDEOS, Runs, UploadError

PAGE = Path(__file__).with_name("index.html")
_RUN = re.compile(r"^/api/runs/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})(?:/(frames|image|cancel|feedback)(?:/(\d{1,7}))?)?$")


TEMPORARY_RUNS = 20  # 저장하지 않을 때 서버가 켜져 있는 동안 남겨 둘 개수


def create_server(config: Config, uploads: Path, host: str = "127.0.0.1", port: int = 8000,
                  limit_mb: int = 300, make_detector=None, saving: bool = True) -> ThreadingHTTPServer:
    extra = {"make_detector": make_detector} if make_detector else {}
    runs = Runs(config, uploads, limit_mb * 1_000_000, keep=None if saving else TEMPORARY_RUNS, **extra)

    class Handler(_Handler):
        pass

    Handler.runs = runs
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.runs = runs
    return server


class _Handler(BaseHTTPRequestHandler):
    runs: Runs
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # 프레임마다 요청이 오므로 기록하지 않는다
        pass

    # ---------- 응답 ----------

    def _send(self, body: bytes, kind: str, status=HTTPStatus.OK, cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, max-age=3600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, status=HTTPStatus.OK) -> None:
        self._send(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8",
                   status)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self.close_connection = True  # 읽지 않은 본문이 남아 있을 수 있다
        self._json({"error": message}, status)

    # ---------- 요청 ----------

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path == "/":
            return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/info":
            return self._json(self._info())
        if url.path == "/api/runs":
            return self._json(self.runs.list())
        match = _RUN.match(url.path)
        run = match and self.runs.get(match[1])
        if not run:
            return self._error(HTTPStatus.NOT_FOUND, "없는 주소입니다.")
        action, number = match[2], int(match[3] or 0)
        if action is None:
            since = parse_qs(url.query).get("since", ["0"])[0]
            return self._json(_state(run, int(since) if since.isdigit() else 0))
        if action == "frames":
            records = run.load_records()
            if number < len(records):
                return self._json(records[number])
        if action == "image":
            picture = self.runs.picture(run, number)
            if picture:
                return self._send(picture, "image/jpeg", cache=run.meta["status"] == "done")
        self._error(HTTPStatus.NOT_FOUND, "없는 프레임입니다.")

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            return self._error(HTTPStatus.LENGTH_REQUIRED, "파일 크기를 알 수 없습니다.")
        length = int(length)
        self._taken = _Counted(self.rfile)
        try:
            if url.path == "/api/runs":
                chosen = {k: v[0] for k, v in parse_qs(url.query).items()}
                options = self.runs.options(chosen)
                run = self.runs.create(chosen.get("name", ""), self._taken, length, options)
                return self._json({"id": run.id}, HTTPStatus.CREATED)
            match = _RUN.match(url.path)
            run = match and self.runs.get(match[1])
            if not run or match[2] not in ("cancel", "feedback") or length > 10_000:
                return self._error(HTTPStatus.NOT_FOUND, "없는 주소입니다.")
            body = self.rfile.read(length)
            if match[2] == "cancel":
                run.cancelled = True
                return self._json({"ok": True})
            try:
                body = json.loads(body)
            except ValueError:
                body = None
            if not isinstance(body, dict):
                raise UploadError("보낸 내용을 읽을 수 없습니다.")
            self._json(self.runs.feedback(run, body))
        except UploadError as error:
            # 본문을 읽기 전에 거절하면 브라우저가 답을 받지 못한다. 지나치게 크지 않으면 읽어서 버린다.
            left = length - self._taken.count if url.path == "/api/runs" else 0
            while 0 < left <= 2 * self.runs.limit:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                left -= len(chunk)
            self._error(HTTPStatus.BAD_REQUEST, str(error))

    def _info(self) -> dict:
        config, runs = self.runs.config, self.runs
        defaults = runs.defaults()
        return {
            "models": runs.models(), "defaults": vars(defaults) | {},
            "labels": list(config.shape.labels),
            "kinds": [{"name": k.name, "label": k.label, "count": len(k.marker_ids)}
                      for k in config.kinds],
            "saving": runs.keep is None, "temporary_runs": TEMPORARY_RUNS,
            "limit_mb": runs.limit // 1_000_000, "max_video_seconds": MAX_VIDEO_SECONDS,
            "formats": sorted(IMAGES | VIDEOS), "verdicts": list(VERDICTS),
            "shelf": {"floors": config.shelf.floors, "slots": config.shelf.slots},
        }


class _Counted:
    """올린 본문을 얼마나 읽었는지 센다."""

    def __init__(self, stream):
        self._stream, self.count = stream, 0

    def read(self, size: int) -> bytes:
        data = self._stream.read(size)
        self.count += len(data)
        return data


def _state(run, since: int) -> dict:
    """진행 상태. 수량 기록은 화면이 이미 받은 since번째 뒤부터만 보낸다."""
    with run.lock:
        meta = dict(run.meta, events=list(run.meta["events"]))
        records = run.records
        loaded = records is not None
        new = list(records[since:]) if loaded else []
        latest = records[-1] if loaded and records else None
    if not loaded:  # 예전에 끝난 기록
        records = run.load_records()
        new, latest = records[since:], records[-1] if records else None
    return meta | {
        "latest": latest,
        "series": [{"n": r["n"], "time": r["time"], "usable": r["usable"], "counts": r["counts"]}
                   for r in new],
    }


def serve(config: Config, uploads: Path, host: str, port: int, limit_mb: int, save: bool = False) -> int:
    if not list(config.shape.model.parent.glob("*.onnx")):
        print(f"형태 인식 모델이 없습니다: {config.shape.model}\n"
              "training 폴더의 안내대로 학습한 shelf.onnx를 models 폴더에 넣으세요.")
        return 1
    # 저장하지 않을 때는 임시 폴더에 두었다가 서버를 끌 때 지운다. 분석과 다시 재생에는 원본이 필요하다.
    temporary = None if save else Path(tempfile.mkdtemp(prefix="shared-shelf-web-"))
    uploads = temporary or uploads
    try:
        server = create_server(config, uploads, host, port, limit_mb, saving=save)
    except OSError as error:
        if temporary:
            shutil.rmtree(temporary, ignore_errors=True)
        print(f"서버를 열 수 없습니다({host}:{port}): {error}")
        return 1
    shown = "localhost" if host in ("127.0.0.1", "localhost") else host
    print(f"테스트 화면: http://{shown}:{port}  (끝내려면 Ctrl+C)")
    if save:
        print(f"올린 파일과 결과: {Path(uploads).resolve()}")
    else:
        print("올린 파일과 결과는 저장하지 않습니다. 서버를 끄면 모두 지워집니다(저장하려면 --save-uploads).")
    if host not in ("127.0.0.1", "localhost"):
        print("로그인이 없습니다. 같은 네트워크의 누구나 올리고 볼 수 있으니 믿을 수 있는 곳에서만 여세요.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if temporary:
            shutil.rmtree(temporary, ignore_errors=True)
    return 0
