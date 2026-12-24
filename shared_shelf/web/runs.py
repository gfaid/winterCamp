"""올린 파일과 분석 결과를 폴더에 남기고, 한 번에 하나씩 분석한다.

폴더 하나가 올린 파일 하나다.
    source.확장자   올린 원본
    run.json        설정, 모델, 진행 상태, 사건, 요약, 테스터의 의견
    frames.jsonl    분석한 프레임마다 한 줄(탐지한 상자, 판정 상태)
"""

import hashlib
import json
import logging
import queue
import secrets
import shutil
import threading
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..config import Config
from ..shape import OnnxDetector
from .analysis import BASES, Analyzer, Options, score, summarize, with_counts

log = logging.getLogger(__name__)

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_VIDEO_SECONDS = 600  # 이보다 긴 영상은 앞부분만 분석한다
VIEW_SIDE = 1280  # 화면에 보내는 사진의 긴 변
VERDICTS = ("맞음", "일부 틀림", "틀림")


class UploadError(ValueError):
    """올린 파일이나 선택한 값을 받을 수 없다."""


class Run:
    def __init__(self, folder: Path, meta: dict):
        self.folder, self.meta = folder, meta
        self.records: list[dict] | None = None  # 끝난 기록은 필요할 때 파일에서 읽는다
        self.latest: tuple[int, bytes] | None = None  # 방금 분석한 프레임의 사진
        self.cancelled = False
        self.lock = threading.Lock()

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def source(self) -> Path:
        return self.folder / self.meta["source"]

    def save(self) -> None:
        temporary = self.folder / "run.json.tmp"
        temporary.write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), "utf-8")
        temporary.replace(self.folder / "run.json")

    def load_records(self) -> list[dict]:
        with self.lock:
            if self.records is None:
                path = self.folder / "frames.jsonl"
                lines = path.read_text("utf-8").splitlines() if path.exists() else []
                self.records = [json.loads(line) for line in lines if line.strip()]
            return self.records


class Runs:
    def __init__(self, config: Config, folder: Path, limit: int, make_detector=OnnxDetector,
                 keep: int | None = None):
        self.config, self.folder, self.limit = config, Path(folder), limit
        self.keep = keep  # 남겨 둘 개수. None이면 모두 남긴다(저장하는 경우)
        self._make_detector = make_detector
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[Run] = queue.Queue()
        self._hashes: dict[tuple, str] = {}
        self.folder.mkdir(parents=True, exist_ok=True)
        for path in sorted(self.folder.glob("*/run.json")):
            try:
                meta = json.loads(path.read_text("utf-8"))
            except (OSError, ValueError):
                continue
            if meta.get("status") in ("queued", "running"):  # 분석 중에 프로그램이 꺼졌다
                meta.update(status="failed", error="분석이 끝나기 전에 프로그램이 종료됐습니다.")
            self._runs[meta["id"]] = Run(path.parent, meta)
        threading.Thread(target=self._work, daemon=True).start()

    # ---------- 고를 수 있는 값 ----------

    def models(self) -> list[str]:
        return sorted(p.name for p in self.config.shape.model.parent.glob("*.onnx"))

    def defaults(self) -> Options:
        return Options(model=self.config.shape.model.name, confidence=self.config.shape.confidence,
                       seconds=self.config.timing.rent_seconds, basis="auto",
                       rate=min(self.config.camera.frames_per_second, 5.0),
                       counts={k.label: len(k.marker_ids) for k in self.config.kinds})

    def options(self, chosen: dict[str, str]) -> Options:
        """화면에서 고른 값을 확인한다. 고르지 않은 값은 설정을 따른다."""
        base = self.defaults()
        try:
            result = Options(
                model=chosen.get("model") or base.model,
                confidence=float(chosen.get("confidence") or base.confidence),
                seconds=float(chosen.get("seconds") or base.seconds),
                basis=chosen.get("basis") or base.basis,
                rate=float(chosen.get("rate") or base.rate),
                # 종류별 총 수량은 count_라벨=개수로 받는다.
                counts={label: int(chosen.get(f"count_{label}") or count)
                        for label, count in base.counts.items()},
            )
        except ValueError:
            raise UploadError("숫자가 아닌 값이 있습니다.") from None
        if result.model not in self.models():
            raise UploadError(f"models 폴더에 없는 모델입니다: {result.model}")
        if not (0.05 <= result.confidence <= 0.95 and 1 <= result.seconds <= 60
                and 0.5 <= result.rate <= 15 and result.basis in BASES
                and all(1 <= count <= 100 for count in result.counts.values())):
            raise UploadError("고른 값이 허용 범위를 벗어났습니다.")
        return result

    # ---------- 올리기 ----------

    def create(self, name: str, stream, length: int, options: Options) -> Run:
        suffix = Path(name).suffix.lower()
        if suffix not in IMAGES | VIDEOS:
            raise UploadError(f"받을 수 없는 형식입니다: {suffix or '확장자 없음'}")
        if not 0 < length <= self.limit:
            raise UploadError(f"파일이 비었거나 {self.limit // 1_000_000}MB보다 큽니다.")
        now = datetime.now()
        run_id = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        folder = self.folder / run_id
        folder.mkdir()
        left = length
        with (folder / f"source{suffix}").open("wb") as f:
            while left:
                chunk = stream.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left:
            for path in folder.iterdir():
                path.unlink()
            folder.rmdir()
            raise UploadError("파일이 끝까지 전송되지 않았습니다.")
        model = self.config.shape.model.parent / options.model
        run = Run(folder, {
            "id": run_id, "name": Path(name).name[:120], "source": f"source{suffix}",
            "kind": "image" if suffix in IMAGES else "video", "bytes": length,
            "uploaded": now.isoformat(timespec="seconds"),
            "options": asdict(options),
            "model": {"file": options.model, "sha256": self._hash(model)},
            "labels": list(self.config.shape.labels),
            "kinds": [{"name": k.name, "label": k.label, "count": len(k.marker_ids)}
                      for k in with_counts(self.config, options.counts).kinds],
            "status": "queued", "frames": 0, "events": [],
        })
        run.records = []
        run.save()
        with self._lock:
            self._runs[run_id] = run
            old = [r for r in sorted(self._runs.values(), key=lambda r: r.id)
                   if r.meta["status"] in ("done", "failed")]
            dropped = old[:max(len(old) - self.keep, 0)] if self.keep is not None else []
            for other in dropped:
                del self._runs[other.id]
        for other in dropped:  # 저장하지 않을 때는 오래된 파일부터 지워 디스크를 비운다
            shutil.rmtree(other.folder, ignore_errors=True)
        self._queue.put(run)
        return run

    def _hash(self, path: Path) -> str:
        """어느 모델로 낸 결과인지 남긴다. 다시 학습하면 파일 이름이 같아도 값이 달라진다."""
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key not in self._hashes:
            self._hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        return self._hashes[key]

    # ---------- 보기 ----------

    def get(self, run_id: str) -> Run | None:
        with self._lock:
            return self._runs.get(run_id)

    def list(self) -> list[dict]:
        with self._lock:
            runs = sorted(self._runs.values(), key=lambda r: r.id, reverse=True)
        keys = ("id", "name", "kind", "uploaded", "status", "frames", "feedback")
        return [{k: r.meta.get(k) for k in keys} | {"events": sum(not e.get("initial") for e in r.meta["events"])} for r in runs]

    def picture(self, run: Run, number: int) -> bytes | None:
        """number번째로 분석한 프레임을 화면에 맞게 줄인 jpg."""
        latest = run.latest
        if latest and latest[0] == number:
            return latest[1]
        records = run.load_records()
        if not 0 <= number < len(records):
            return None
        if run.meta["kind"] == "image":
            image = read_image(run.source)
        else:
            capture = cv2.VideoCapture(str(run.source))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES, records[number]["frame"])
                image = capture.read()[1]
            finally:
                capture.release()
        return None if image is None else to_jpeg(image)

    def feedback(self, run: Run, body: dict) -> dict:
        """테스터가 본 결과. 나중에 사진을 고를 때 쓴다."""
        if run.meta["status"] != "done":
            raise UploadError("분석이 끝난 뒤에 남길 수 있습니다.")
        if body.get("verdict") not in (None, *VERDICTS):
            raise UploadError("결과가 맞았는지 다시 골라 주세요.")
        names = {k["name"] for k in run.meta["kinds"]}
        expected = {}
        for name, value in (body.get("expected") or {}).items():
            if name in names and isinstance(value, int) and 0 <= value <= 100:
                expected[name] = value
        if not expected and not body.get("verdict"):
            raise UploadError("결과가 맞았는지 고르거나 실제 수량을 적어 주세요.")
        accuracy = score(run.load_records(), expected)
        with run.lock:
            run.meta["feedback"] = {
                "verdict": body.get("verdict"), "expected": expected, "accuracy": accuracy,
                "memo": str(body.get("memo") or "")[:1000],
                "saved": datetime.now().isoformat(timespec="seconds"),
            }
            run.save()
        return run.meta["feedback"]

    # ---------- 분석 ----------

    def _work(self) -> None:
        while True:
            run = self._queue.get()
            started = time.monotonic()
            try:
                run.meta["status"] = "running"
                run.save()
                self._analyze(run)
                run.meta["status"] = "done"
            except Exception as error:  # 한 파일의 실패로 다음 파일까지 멈추지 않게 한다
                log.exception("분석 실패: %s", run.id)
                run.meta.update(status="failed", error=str(error) or type(error).__name__)
            run.meta["took"] = round(time.monotonic() - started, 2)
            run.save()

    def _analyze(self, run: Run) -> None:
        options = Options(**run.meta["options"])
        shape = replace(self.config.shape, model=self.config.shape.model.parent / options.model,
                        confidence=options.confidence)
        video = run.meta["kind"] == "video"
        analyzer = Analyzer(with_counts(self.config, options.counts), self._make_detector(shape),
                            options, judging=video)
        with (run.folder / "frames.jsonl").open("w", encoding="utf-8") as output:
            for frame, seconds, image in (self._frames(run, options) if video
                                          else self._still(run)):
                record = {"n": len(run.records), "frame": frame} | analyzer.step(image, seconds)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                run.latest = (record["n"], to_jpeg(image))
                with run.lock:
                    run.records.append(record)
                    run.meta["frames"] = len(run.records)
                    run.meta["events"] += record["events"]
                if run.cancelled:
                    run.meta["stopped"] = "테스터가 분석을 멈췄습니다."
                    break
        if not run.records:
            raise UploadError("읽을 수 있는 프레임이 없습니다. 다른 형식으로 저장해 올려 주세요.")
        run.meta["basis"] = analyzer.basis
        run.meta["summary"] = summarize(run.records, [k["name"] for k in run.meta["kinds"]])
        if video:
            run.meta["stock"] = analyzer.stock()

    def _still(self, run: Run):
        image = read_image(run.source)
        if image is None:
            raise UploadError("사진을 읽을 수 없습니다.")
        run.meta["size"] = [image.shape[1], image.shape[0]]
        yield 0, 0.0, image

    def _frames(self, run: Run, options: Options):
        capture = cv2.VideoCapture(str(run.source))
        try:
            if not capture.isOpened():
                raise UploadError("영상을 열 수 없습니다. mp4(H.264)로 저장해 올려 주세요.")
            rate = capture.get(cv2.CAP_PROP_FPS)
            rate = rate if 1 <= rate <= 240 else 30.0
            step = max(1, round(rate / options.rate))
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            run.meta.update(fps=round(rate, 3), step=step,
                            expected_frames=max(1, min(total, int(MAX_VIDEO_SECONDS * rate)) // step)
                            if total > 0 else None)
            frame = 0
            while capture.grab():
                if frame / rate > MAX_VIDEO_SECONDS:
                    run.meta["stopped"] = f"앞의 {MAX_VIDEO_SECONDS // 60}분만 분석했습니다."
                    break
                if frame % step == 0:
                    read, image = capture.retrieve()
                    if read:
                        run.meta.setdefault("size", [image.shape[1], image.shape[0]])
                        yield frame, frame / rate, image
                frame += 1
        finally:
            capture.release()


def read_image(path: Path) -> np.ndarray | None:
    # 한글 경로에서도 읽히도록 파일을 직접 읽어 넘긴다.
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def to_jpeg(image: np.ndarray) -> bytes:
    scale = VIEW_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def export(folder: Path, output: Path, labels: list[str], every: float = 1.0) -> int:
    """분석이 끝난 영상과 사진에서 학습용 초안(사진과 YOLO 라벨)을 꺼낸다.

    라벨은 모델이 낸 값 그대로이므로 검수한 뒤에만 학습에 쓴다.
    파일 이름은 "up-올린번호_순번"이어서, 한 영상의 사진이 학습과 시험에 나뉘지 않는다.
    """
    for name in ("images", "labels"):
        (output / name).mkdir(parents=True, exist_ok=True)
    saved = 0
    for path in sorted(Path(folder).glob("*/run.json")):
        meta = json.loads(path.read_text("utf-8"))
        frames = path.parent / "frames.jsonl"
        if meta.get("status") != "done" or not frames.exists():
            continue
        records, last = [], None
        for line in frames.read_text("utf-8").splitlines():
            record = json.loads(line)
            if last is None or record["time"] - last >= every - 1e-6:
                records.append(record)
                last = record["time"]
        wanted = {r["frame"]: r for r in records}
        source = path.parent / meta["source"]
        if meta["kind"] == "image":
            pictures = [(0, read_image(source))]
        else:
            pictures = _read_frames(source, set(wanted))  # 순서대로 읽어야 프레임이 어긋나지 않는다
        for frame, image in pictures:
            if image is None:
                continue
            stem = f"up-{meta['id']}_{wanted[frame]['n']:05d}"
            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (output / "images" / f"{stem}.jpg").write_bytes(data.tobytes())
            lines = []
            for item in wanted[frame]["items"]:
                if item["label"] in labels:
                    x0, y0, x1, y1 = item["box"]
                    lines.append(f"{labels.index(item['label'])} {(x0 + x1) / 2:.6f} "
                                 f"{(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n")
            (output / "labels" / f"{stem}.txt").write_text("".join(lines), "utf-8")
            saved += 1
    return saved


def _read_frames(source: Path, wanted: set[int]):
    capture = cv2.VideoCapture(str(source))
    try:
        frame = 0
        while wanted and capture.grab():
            if frame in wanted:
                wanted.discard(frame)
                yield frame, capture.retrieve()[1]
            frame += 1
    finally:
        capture.release()
