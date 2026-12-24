"""training_images.csv의 공개 사진을 받아 라벨을 만들고, 사람이 검수한 결과로 학습 자료를 만든다.

    python training/build_public.py fetch                      # LVIS와 Commons 사진 받기
    python training/build_public.py roboflow --zip 파일.zip     # 직접 받은 Study desk items
    python training/build_public.py lvis --json lvis_v1_val.json.zip
    python training/build_public.py raw ext_raw_*.zip          # 모아 둔 확장 사진과 원본 라벨
    python training/build_public.py draft                      # 자동 초안(ultralytics 필요)
    python training/build_public.py review                     # 검수용 review_*.html 만들기
    python training/build_public.py apply 검수결과.json
    python training/build_public.py pack --source desk         # 다른 PC로 옮길 pack_*.zip 만들기
    python training/build_public.py unpack pack_desk_*.zip
    python training/build_public.py finish                     # images, labels, 출처, 제외 목록

모든 상태는 dataset/public/state.json에 있다. 검수하지 않은 사진은 finish에서 빠진다.
사진 이름은 "묶음_번호.jpg"다. 같은 묶음은 prepare_dataset.py --public이 쪼개지 않는다.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

UNKNOWN = "확인 못함"
CLASSES = ("calculator", "mouse", "keyboard")
SOURCES = ("desk", "lvis", "commons", "openimages")
KOREAN = {"계산기": 0, "마우스": 1, "키보드": 2}
DESK_GAP = 10  # IMG 번호가 이만큼 넘게 떨어지면 다른 묶음으로 본다
MAX_SIDE = 1600  # 학습 크기(960)보다 넉넉하게 줄인다
AGENT = "shelf-training-image-fetcher/1.0"
LIBRARY = f"Python-urllib/{sys.version_info.major}.{sys.version_info.minor}"
THUMB = 1280  # Wikimedia가 미리 만들어 두는 축소본의 폭
LVIS_NAMES = {"calculator": 0, "mouse_(computer_equipment)": 1, "computer_keyboard": 2,
              "laptop_computer": 3}
LAPTOP = 3  # 노트북 자판을 거르는 데만 쓴다
PROMPTS = {"calculator": 0, "pocket calculator": 0, "computer mouse": 1,
           "computer keyboard": 2, "laptop": LAPTOP, "laptop keyboard": LAPTOP}


# ---------- 목록 ----------

def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k: "" if (v or "").strip() == UNKNOWN else (v or "").strip() for k, v in r.items()}
            for r in rows]


def origin(row: dict) -> str:
    if "universe.roboflow.com" in row["page_url"]:
        return "desk"
    if "commons.wikimedia.org" in row["page_url"]:
        return "commons"
    if "COCO id" in row["notes"]:
        return "lvis"
    if "Open Images V7" in row["notes"]:
        return "openimages"
    raise ValueError(f"출처를 알 수 없는 행입니다: {row}")


def desk_name(row: dict) -> str:
    return re.search(r"IMG_E?\d+", row["notes"])[0]


def desk_groups(names: list[str], gap: int = DESK_GAP) -> dict[str, str]:
    """번호가 이어진 사진은 같은 책상을 연속으로 찍은 것으로 보고 첫 번호로 묶는다."""
    number = {n: int(re.search(r"\d+", n)[0]) for n in names}
    groups, first, last = {}, None, None
    for name in sorted(names, key=lambda n: (number[n], n)):
        if last is None or number[name] - last > gap:
            first = number[name]
        groups[name], last = f"desk-{first}", number[name]
    return groups


def build_entries(rows: list[dict]) -> dict[str, dict]:
    groups = desk_groups([desk_name(r) for r in rows if origin(r) == "desk"])
    entries = {}
    for row in rows:
        kind = origin(row)
        if kind == "desk":
            name = desk_name(row)
            key = f"{groups[name]}_{name.removeprefix('IMG_')}"
        elif kind == "lvis":
            key = f"lvis-{re.search(r'COCO id (\d+)', row['notes'])[1]}_0"
        elif kind == "openimages":  # 같은 사람이 찍은 사진은 한 묶음으로 본다
            group = _short(row["author"] or row["page_url"])
            key = f"oi-{group}_{re.search(r'/ id (\w+)', row['notes'])[1]}"
        else:
            # 같은 사람이 같은 종류를 찍은 사진은 연속 촬영일 수 있어 한 묶음으로 본다.
            group = _short(f"{row['author'] or row['page_url']}|{row['class']}")
            key = f"commons-{group}_{_short(row['page_url'])}"
        if key in entries:
            raise ValueError(f"같은 사진이 두 번 있습니다: {key}")
        entries[key] = {"source": kind, "row": row, "status": "waiting", "reason": "",
                        "boxes": [], "flags": []}
    return entries


def _short(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def expected(row: dict) -> set[int]:
    """목록에 보인다고 적힌 품목. 적혀 있지 않으면 class로 본다."""
    found = re.search(r"보이는 품목: ([^;]+)", row["notes"])
    if found:
        return {KOREAN[n.strip()] for n in found[1].split("+") if n.strip() in KOREAN}
    if row["class"] == "mixed":
        return {i for name, i in KOREAN.items() if name in row["notes"]}
    return {CLASSES.index(row["class"])} if row["class"] in CLASSES else set()


# ---------- 상태 ----------

class Work:
    def __init__(self, folder: Path, rows: list[dict]):
        self.folder, self.path = folder, folder / "state.json"
        self.entries = build_entries(rows)
        if self.path.exists():
            saved = json.loads(self.path.read_text("utf-8"))
            for key, entry in self.entries.items():
                entry.update({k: v for k, v in saved.get(key, {}).items() if k != "row"})
        (folder / "raw").mkdir(parents=True, exist_ok=True)

    def save(self) -> None:
        self.path.write_text(json.dumps(self.entries, ensure_ascii=False, indent=1), "utf-8")

    def image(self, key: str) -> Path:
        return self.folder / "raw" / f"{key}.jpg"

    def of(self, source: str) -> dict[str, dict]:
        return {k: e for k, e in self.entries.items() if e["source"] == source}

    def exclude(self, key: str, reason: str) -> None:
        self.entries[key].update(status="excluded", reason=reason)


def store_image(data: bytes, path: Path, rotate: bool) -> None:
    """jpg로 바꾸고 줄인다. 촬영 위치 같은 EXIF 정보는 남기지 않는다."""
    with Image.open(io.BytesIO(data)) as image:
        if rotate:
            image = ImageOps.exif_transpose(image)
        if image.mode in ("I;16", "I", "F"):
            image = image.convert("F").point(lambda v: v / 256).convert("L")
        image = image.convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        image.save(path, quality=92)


# ---------- 사진과 라벨 ----------

class Busy(Exception):
    """서버가 요청을 줄이라고 했다. 멈췄다가 나중에 이어서 받는다."""


def thumbnail(url: str, width: str) -> list[str]:
    """Wikimedia에서 받을 주소. 큰 사진은 축소본을 먼저 쓰고, 없으면 원본을 쓴다."""
    head, _, path = url.partition("/commons/")
    if not path or not width.isdigit() or int(width) <= THUMB:
        return [url]
    name = path.rsplit("/", 1)[1]
    small = f"{THUMB}px-{name}"
    if name.lower().endswith((".tif", ".tiff")):
        small = f"lossy-page1-{small}.jpg"
    return [f"{head}/commons/thumb/{path}/{small}", url]


def download(url: str, tries: int = 4, contact: str = "") -> bytes:
    """429를 받으면 서버가 정한 시간만큼 한 번 쉬고, 또 받으면 전체를 멈춘다."""
    waited = False
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={
                "User-Agent": f"{AGENT} ({contact}) {LIBRARY}" if contact else AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 429:
                if b"robot policy" in error.read():  # 기다려도 풀리지 않는 거절이다
                    raise Busy("서버가 로봇 정책(https://w.wiki/4wJS)에 맞지 않는 요청이라며 거절했습니다. "
                               "기다려도 풀리지 않으니 --contact의 연락처를 확인하세요")
                wait = error.headers.get("Retry-After", "")
                wait = int(wait) if wait.isdigit() else 60
                if waited or wait > 900:
                    raise Busy(f"서버가 요청을 제한했습니다. {wait}초 뒤에 같은 명령을 다시 실행하면 이어서 받습니다")
                print(f"서버가 {wait}초 쉬라고 해서 기다립니다", file=sys.stderr, flush=True)
                time.sleep(wait)
                waited = True
                continue
            if error.code not in (500, 502, 503, 504) or attempt == tries - 1:
                raise
            time.sleep(10 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError


def fetch(work: Work, pause: float, only: str | None = None, contact: str = "") -> None:
    if contact and not re.fullmatch(r"(https?://[!-'*-~]+|[!-'*-~]+@[!-'*-~]+\.[!-'*-~]+)", contact):
        raise ValueError("--contact에는 이메일이나 http로 시작하는 주소를 넣으세요")
    for key, entry in work.entries.items():
        source, row = entry["source"], entry["row"]
        if source == "desk" or (only and source != only) or work.image(key).exists():
            continue
        if source == "commons" and not contact:
            raise ValueError("Wikimedia는 연락처를 밝힌 프로그램만 받아줍니다. "
                             "--contact에 이메일이나 저장소 주소를 넣으세요")
        urls = [row["image_url"]]
        if source == "commons":
            urls = thumbnail(row["image_url"], row["width"])
        if source == "lvis":  # Flickr 원본은 지워질 수 있어 같은 사진의 COCO 배포본을 먼저 쓴다
            number = int(re.search(r"\d+", key)[0])
            urls = [f"https://s3.amazonaws.com/images.cocodataset.org/{part}/{number:012d}.jpg"
                    for part in ("val2017", "train2017")] + urls
        problem = None
        for url in urls:
            try:
                # COCO 라벨은 EXIF 방향을 무시하고 붙었다.
                data = download(url, contact=contact if source == "commons" else "")
                store_image(data, work.image(key), rotate=source != "lvis")
                problem = None
                break
            except (OSError, ValueError) as error:
                problem = error
        if problem:
            work.exclude(key, f"다운로드 실패: {problem}")
            print(f"실패 {key}: {problem}", file=sys.stderr)
        elif entry["reason"].startswith("다운로드 실패"):
            entry.update(status="waiting", reason="")
        if source == "commons":
            time.sleep(pause)
        work.save()


def overlap(a, b, over: str = "union") -> float:
    """box는 [왼쪽, 위, 오른쪽, 아래]. over="a"면 a가 b에 들어간 비율."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda x: (x[2] - x[0]) * (x[3] - x[1])  # noqa: E731
    return w * h / (area(a) if over == "a" else area(a) + area(b) - w * h)


def drop_laptop_keys(boxes: list[list]) -> list[list]:
    """노트북에 붙은 자판은 키보드 물품이 아니다. box는 [종류, 왼쪽, 위, 오른쪽, 아래]."""
    laptops = [b[1:] for b in boxes if b[0] == LAPTOP]
    return [b for b in boxes if b[0] != LAPTOP and not (
        b[0] == 2 and any(overlap(b[1:], x, "a") > 0.5 for x in laptops))]


def add_lvis(work: Work, paths: list[Path]) -> None:
    images, found = {}, defaultdict(list)
    for path in paths:  # val과 train은 사진이 겹치지 않는다
        with zipfile.ZipFile(path) as z:
            data = json.loads(z.read(next(n for n in z.namelist() if n.endswith(".json"))))
        kinds = {c["id"]: LVIS_NAMES[c["name"]] for c in data["categories"] if c["name"] in LVIS_NAMES}
        images.update({i["id"]: i for i in data["images"]})
        for a in data["annotations"]:
            if a["category_id"] in kinds:
                found[a["image_id"]].append((kinds[a["category_id"]], a["bbox"]))
    for key, entry in work.of("lvis").items():
        if entry["status"] in ("reviewed", "excluded"):
            continue
        image = images.get(int(re.search(r"\d+", key)[0]))
        if image is None:
            work.exclude(key, "라벨을 못 맞춤: LVIS v1에 없는 번호")
            continue
        w, h = image["width"], image["height"]
        boxes = [[c, x / w, y / h, (x + bw) / w, (y + bh) / h]
                 for c, (x, y, bw, bh) in found[image["id"]]]
        kept = drop_laptop_keys(boxes)
        removed = sum(b[0] == 2 for b in boxes) - sum(b[0] == 2 for b in kept)
        entry.update(status="labeled", boxes=_round(kept),
                     flags=[f"노트북 자판 {removed}개 제외"] if removed else [])


def _round(boxes):
    return [[int(b[0]), *(round(min(max(v, 0.0), 1.0), 5) for v in b[1:5])] for b in boxes]


def read_names(text: str) -> list[str]:
    """data.yaml의 names. 한 줄 목록과 여러 줄 목록을 모두 읽는다."""
    found = re.search(r"^names:\s*\[(.*?)\]", text, re.M | re.S)
    if found:
        return [n.strip().strip("'\"") for n in found[1].split(",")]
    found = re.search(r"^names:\s*\n((?:[ \t]*(?:-|\d+:).*\n?)+)", text, re.M)
    if not found:
        raise ValueError("data.yaml에서 names를 찾지 못했습니다")
    return [re.sub(r"^\s*(?:-|\d+:)\s*", "", n).strip().strip("'\"") for n in found[1].splitlines()]


def parse_yolo(text: str, kinds: dict[int, int]) -> list[list]:
    boxes = []
    for line in text.splitlines():
        values = line.split()
        if len(values) < 5 or int(float(values[0])) not in kinds:
            continue
        v = [float(x) for x in values[1:]]
        if len(v) == 4:
            box = [v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2]
        else:  # 다각형 라벨은 감싸는 사각형으로 바꾼다
            box = [min(v[0::2]), min(v[1::2]), max(v[0::2]), max(v[1::2])]
        boxes.append([kinds[int(float(values[0]))], *box])
    return _round(boxes)


def add_roboflow(work: Work, path: Path) -> None:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        yaml = next(n for n in names if n.endswith("data.yaml"))
        kinds = {i: CLASSES.index(n.lower()) for i, n in enumerate(read_names(z.read(yaml).decode()))
                 if n.lower() in CLASSES}
        if len(kinds) != len(CLASSES):
            raise ValueError(f"data.yaml에 세 품목이 모두 있지 않습니다: {read_names(z.read(yaml).decode())}")
        photos = defaultdict(list)
        for n in names:
            found = re.match(r"(IMG_E?\d+)(?=[_.\- ])", Path(n).name)
            if found and "/images/" in f"/{n}":
                photos[found[1]].append(n)
        for key, entry in work.of("desk").items():
            if entry["status"] in ("reviewed", "excluded") and not entry["reason"].startswith("라벨을 못 맞춤"):
                continue
            hits = photos.get(desk_name(entry["row"]), [])
            if len(hits) != 1:
                work.exclude(key, "라벨을 못 맞춤: " + (
                    f"같은 번호의 사진이 {len(hits)}장" if hits else "zip에 같은 번호의 사진이 없음"))
                continue
            label = re.sub(r"(^|/)images/", r"\1labels/", hits[0])
            label = str(Path(label).with_suffix(".txt").as_posix())
            if label not in names:
                work.exclude(key, "라벨을 못 맞춤: 라벨 파일이 없음")
                continue
            store_image(z.read(hits[0]), work.image(key), rotate=False)
            entry.update(status="labeled", reason="", flags=[],
                         boxes=parse_yolo(z.read(label).decode(), kinds))


def add_raw(work: Work, path: Path) -> int:
    """확장 사진 zip(images, labels)을 넣는다. 파일 이름은 "출처-번호"다."""
    names = {f"{k.split('-')[0]}-{k.rsplit('_', 1)[1] if e['source'] == 'openimages' else k[5:-2]}": k
             for k, e in work.entries.items() if e["source"] in ("openimages", "lvis")}
    count = 0
    with zipfile.ZipFile(path) as z:
        for photo in (n for n in z.namelist() if n.startswith("images/")):
            key = names.get(Path(photo).stem)
            if key is None:
                raise ValueError(f"목록에 없는 사진입니다: {photo}")
            entry = work.entries[key]
            if entry["status"] in ("reviewed", "excluded"):
                continue
            store_image(z.read(photo), work.image(key), rotate=False)
            label = z.read(f"labels/{Path(photo).stem}.txt").decode()
            entry.update(status="labeled", reason="", flags=[],
                         boxes=parse_yolo(label, {i: i for i in range(len(CLASSES))}))
            count += 1
    return count


# ---------- 옮기기 ----------

PACK_BYTES = 9_000_000  # Drive 연결이 한 번에 받을 수 있는 크기(10MB)보다 작게


def pack(work: Work, source: str, limit: int = PACK_BYTES) -> list[Path]:
    """한 출처의 사진과 라벨을 작은 zip 여러 개로 나눠 담는다."""
    if not any(work.image(k).exists() for k in work.of(source)):
        raise ValueError(f"{source} 사진이 하나도 없습니다. 먼저 "
                         + ("roboflow로 zip을 넣으세요" if source == "desk" else "fetch로 받으세요"))
    for old in work.folder.glob(f"pack_{source}_*.zip"):
        old.unlink()
    parts, size = [[]], 0
    for key in work.of(source):
        photo = work.image(key).stat().st_size if work.image(key).exists() else 0
        if parts[-1] and size + photo > limit:
            parts.append([])
            size = 0
        parts[-1].append(key)
        size += photo
    paths = []
    for number, keys in enumerate(parts, 1):
        paths.append(work.folder / f"pack_{source}_{number}.zip")
        with zipfile.ZipFile(paths[-1], "w") as z:
            z.writestr("entries.json", json.dumps(
                {k: {n: v for n, v in work.entries[k].items() if n != "row"} for k in keys},
                ensure_ascii=False))
            for key in keys:
                if work.image(key).exists():
                    z.write(work.image(key), f"{key}.jpg")
    return paths


def unpack(work: Work, path: Path) -> int:
    with zipfile.ZipFile(path) as z:
        entries = json.loads(z.read("entries.json"))
        for key, entry in entries.items():
            if key not in work.entries:
                raise ValueError(f"목록에 없는 사진입니다: {key}")
            if work.entries[key]["status"] == "reviewed":
                continue
            work.entries[key].update(entry)
            if f"{key}.jpg" in z.namelist():
                work.image(key).write_bytes(z.read(f"{key}.jpg"))
    return len(entries)


# ---------- 자동 초안 ----------

def tidy(found: list[list]) -> list[list]:
    """found는 [종류, 확신, 왼쪽, 위, 오른쪽, 아래]. 겹치면 확신이 높은 것만 남긴다."""
    kept = []
    for box in sorted(found, key=lambda b: -b[1]):
        if all(overlap(box[2:], k[2:]) < 0.6 or LAPTOP in (box[0], k[0]) for k in kept):
            kept.append(box)
    return drop_laptop_keys([[b[0], *b[2:]] for b in kept])


def merge_draft(entry: dict, found: list[list]) -> None:
    """기존 라벨에 없는 것만 더하고, 목록과 다르면 검수할 때 보이게 표시한다."""
    new = [b for b in tidy(found) if all(overlap(b[1:], old[1:]) < 0.4 for old in entry["boxes"])]
    if new and entry["status"] == "labeled":
        entry["flags"].append(f"자동으로 더한 박스 {len(new)}개")
    entry["boxes"] = _round(entry["boxes"] + new)
    entry["status"] = "drafted"
    seen, listed = {b[0] for b in entry["boxes"]}, expected(entry["row"])
    for text, kinds in (("목록에 있지만 박스 없음", listed - seen), ("목록에 없는 품목", seen - listed)):
        if kinds:
            entry["flags"].append(f"{text}: {', '.join(CLASSES[k] for k in sorted(kinds))}")


def draft(work: Work, model: str, confidence: float) -> None:
    from ultralytics import YOLOE  # 학습용 환경에만 있다

    detector = YOLOE(model)
    names = list(PROMPTS)
    detector.set_classes(names, detector.get_text_pe(names))
    for key, entry in work.entries.items():
        if entry["status"] not in ("waiting", "labeled") or not work.image(key).exists():
            continue
        if entry["row"]["class"] == "background":
            entry.update(status="drafted", boxes=[])  # 빈 라벨. 물품이 보이면 검수에서 고친다
        result = detector.predict(str(work.image(key)), imgsz=960, conf=confidence, iou=0.6,
                                  verbose=False)[0]
        found = [[PROMPTS[names[int(c)]], float(s), *map(float, box)] for c, s, box in
                 zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxyn)]
        if entry["status"] == "drafted":
            seen = {CLASSES[b[0]] for b in tidy(found)}
            entry["flags"] = [f"배경인데 물품이 보일 수 있음: {', '.join(sorted(seen))}"] if seen else []
        else:
            merge_draft(entry, found)
    work.save()


# ---------- 검수 ----------

def write_review(work: Work, size: int = 60) -> list[Path]:
    template = Path(__file__).with_name("review_template.html").read_text("utf-8")
    ready = [k for k, e in work.entries.items()
             if e["status"] in ("drafted", "labeled") and work.image(k).exists()]
    # 확인할 것이 있는 사진을 앞에 둔다.
    ready.sort(key=lambda k: (work.entries[k]["source"], not work.entries[k]["flags"], k))
    pages = []
    for source in SOURCES:
        keys = [k for k in ready if work.entries[k]["source"] == source]
        for start in range(0, len(keys), size):
            items = []
            for key in keys[start:start + size]:
                entry = work.entries[key]
                with Image.open(work.image(key)) as image:
                    image.thumbnail((900, 900))  # Drive 연결의 업로드 한도(7MB)에 맞춘다
                    buffer = io.BytesIO()
                    image.save(buffer, "JPEG", quality=70)
                items.append({"key": key, "boxes": entry["boxes"], "flags": entry["flags"],
                              "title": f"{entry['row']['class']} · {entry['row']['notes']}",
                              "image": base64.b64encode(buffer.getvalue()).decode()})
            path = work.folder / f"review_{source}_{start // size + 1}.html"
            data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
            path.write_text(template.replace("__NAME__", path.stem).replace("__ITEMS__", data), "utf-8")
            pages.append(path)
    return pages


def drop_repeated(boxes: list, limit: float = 0.9) -> list:
    """같은 물품에 두 겹으로 그려진 박스는 하나만 남긴다."""
    kept = []
    for box in boxes:
        for other in kept:
            width = min(box[3], other[3]) - max(box[1], other[1])
            height = min(box[4], other[4]) - max(box[2], other[2])
            shared = max(width, 0) * max(height, 0)
            area = sum((b[3] - b[1]) * (b[4] - b[2]) for b in (box, other)) - shared
            if box[0] == other[0] and shared > limit * area:
                break
        else:
            kept.append(box)
    return kept


def apply_review(work: Work, path: Path) -> Counter:
    """검수 결과: {사진 이름: {"boxes": [...], "exclude": "이유 또는 빈 글"}}"""
    counts = Counter()
    for key, result in json.loads(path.read_text("utf-8")).items():
        if key not in work.entries:
            raise ValueError(f"목록에 없는 사진입니다: {key}")
        if result.get("exclude"):
            work.exclude(key, result["exclude"])
            counts["제외"] += 1
            continue
        for box in result["boxes"]:
            if box[0] not in range(len(CLASSES)) or len(box) != 5 or box[1] >= box[3] or box[2] >= box[4]:
                raise ValueError(f"{key}의 박스가 맞지 않습니다: {box}")
        work.entries[key].update(status="reviewed", reason="", boxes=_round(drop_repeated(result["boxes"])))
        counts["확인"] += 1
    return counts


# ---------- 결과 ----------

def finish(work: Work) -> dict[str, dict]:
    used = {k: e for k, e in work.entries.items() if e["status"] == "reviewed"}
    for name in ("images", "labels"):
        shutil.rmtree(work.folder / name, ignore_errors=True)
        (work.folder / name).mkdir()
    for key, entry in used.items():
        shutil.copy(work.image(key), work.folder / "images")
        (work.folder / "labels" / f"{key}.txt").write_text("".join(
            f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n"
            for c, x1, y1, x2, y2 in entry["boxes"]), "utf-8")
    with (work.folder / "excluded.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "source", "class", "reason", "page_url", "image_url", "notes"])
        for key, e in work.entries.items():
            if key not in used:
                row = e["row"]
                writer.writerow([key, e["source"], row["class"], e["reason"] or "검수하지 않음",
                                 row["page_url"], row["image_url"], row["notes"]])
    (work.folder / "ATTRIBUTION.md").write_text(attribution(used), "utf-8")
    return used


def attribution(used: dict[str, dict]) -> str:
    title = {"desk": "Roboflow Universe — Study desk items", "commons": "Wikimedia Commons",
             "lvis": "LVIS v1 / COCO 2017 (Flickr)", "openimages": "Open Images V7 (Flickr)"}
    lines = ["# 학습에 쓴 공개 사진의 출처", "",
             "모든 사진은 jpg로 바꾸고 긴 변을 1600픽셀 이하로 줄였으며 촬영 정보(EXIF)를 지웠다. "
             "CC BY-SA 사진을 고쳐 배포할 때는 같은 라이선스를 따른다. 빈칸은 확인하지 못한 것이다."]
    for source, name in title.items():
        items = {k: e["row"] for k, e in used.items() if e["source"] == source}
        if items:
            lines += ["", f"## {name} ({len(items)}장)", "",
                      "| 파일 | 원본 | 작성자 | 라이선스 |", "| --- | --- | --- | --- |"]
            lines += [f"| {k}.jpg | {r['page_url'] or r['image_url']} "
                      f"| {r['author'].replace('|', '/')} | {r['license']} |" for k, r in items.items()]
    return "\n".join(lines) + "\n"


def report(work: Work) -> str:
    lines = []
    for source in SOURCES:
        entries = work.of(source).values()
        done = [e for e in entries if e["status"] == "reviewed"]
        shown = Counter(c for e in done for c in {b[0] for b in e["boxes"]})
        lines.append(f"{source}: 전체 {len(entries)}, 확인 {len(done)} ("
                     + ", ".join(f"{n} {shown[i]}장" for i, n in enumerate(CLASSES))
                     + f", 물품 없음 {sum(not e['boxes'] for e in done)}장)"
                     f", 제외 {sum(e['status'] == 'excluded' for e in entries)}")
    reasons = Counter(e["reason"].split(":")[0] for e in work.entries.values() if e["status"] == "excluded")
    lines += [f"  제외 이유 - {reason}: {count}장" for reason, count in reasons.most_common()]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="공개 사진으로 학습 자료를 만든다")
    parser.add_argument("--csv", type=Path, nargs="+",
                        default=[Path("training/training_images.csv"),
                                 Path("training/training_images_coco.csv"),
                                 Path("training/training_images_ext_raw.csv")])
    parser.add_argument("--folder", type=Path, default=Path("dataset/public"))
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("fetch", help="사진을 받는다")
    command.add_argument("--pause", type=float, default=2.0, help="Commons 사진 사이의 간격(초)")
    command.add_argument("--contact", default="",
                         help="Wikimedia에 알릴 연락처(이메일이나 주소). Commons를 받을 때만 보낸다")
    command.add_argument("--only", choices=("lvis", "commons", "openimages"))
    commands.add_parser("roboflow", help="Study desk items zip을 넣는다").add_argument(
        "--zip", type=Path, required=True)
    commands.add_parser("lvis", help="LVIS v1 라벨을 넣는다").add_argument(
        "--json", type=Path, nargs="+", required=True)
    commands.add_parser("raw", help="확장 사진 zip을 넣는다").add_argument(
        "zips", type=Path, nargs="+")
    command = commands.add_parser("draft", help="라벨 초안을 만든다")
    command.add_argument("--model", default="yoloe-11l-seg.pt")
    command.add_argument("--confidence", type=float, default=0.3)
    commands.add_parser("review", help="검수용 화면을 만든다")
    commands.add_parser("apply", help="검수 결과를 넣는다").add_argument("result", type=Path, nargs="+")
    commands.add_parser("pack", help="사진과 라벨을 9MB 이하 zip으로 나눈다").add_argument(
        "--source", choices=SOURCES, required=True)
    commands.add_parser("unpack", help="pack으로 만든 zip을 넣는다").add_argument(
        "zips", type=Path, nargs="+")
    commands.add_parser("finish", help="검수한 사진으로 학습 자료를 만든다")
    commands.add_parser("report", help="사진 수를 보여준다")
    args = parser.parse_args()
    try:
        work = Work(args.folder, [row for path in args.csv for row in read_rows(path)])
        if args.command == "fetch":
            fetch(work, args.pause, args.only, args.contact)
        elif args.command == "roboflow":
            add_roboflow(work, args.zip)
        elif args.command == "lvis":
            add_lvis(work, args.json)
        elif args.command == "raw":
            for path in args.zips:
                print(path, add_raw(work, path))
        elif args.command == "draft":
            draft(work, args.model, args.confidence)
        elif args.command == "review":
            for page in write_review(work):
                print(page)
        elif args.command == "apply":
            for path in args.result:
                print(path, dict(apply_review(work, path)))
        elif args.command == "pack":
            for path in pack(work, args.source):
                print(path)
        elif args.command == "unpack":
            for path in args.zips:
                print(path, unpack(work, path))
        elif args.command == "finish":
            finish(work)
        work.save()
        print(report(work))
    except Busy as error:
        work.save()
        print(error, file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
