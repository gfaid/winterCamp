import io
import json
import urllib.error
import zipfile
from collections import Counter

import pytest
from PIL import Image

from shared_shelf.config import load_config
from tests.conftest import ROOT
from training import build_public as public
from training.prepare_dataset import prepare, read_labels, zip_parts

LABELS = read_labels(ROOT / "config.default.toml")


def make(folder, sessions, count=10, label="0 0.5 0.5 0.1 0.1\n"):
    for name in ("images", "labels"):
        (folder / name).mkdir(parents=True)
    for session in sessions:
        for i in range(count):
            (folder / "images" / f"{session}_{i:04d}.jpg").write_bytes(b"x")
            (folder / "labels" / f"{session}_{i:04d}.txt").write_text(label)
    return folder


@pytest.mark.parametrize("count", [3, 4, 10])
def test_회차를_쪼개지_않고_공개_데이터는_학습에만_쓴다(tmp_path, count):
    source = make(tmp_path / "in", [f"day{i}" for i in range(count)])
    extra = make(tmp_path / "web", ["web"])
    parts = prepare(source, tmp_path / "out", LABELS, extra)
    sessions = {p: {i.stem.rsplit("_", 1)[0] for i, _ in pairs} for p, pairs in parts.items()}
    assert all(parts.values()) and sum(map(len, parts.values())) == count * 10 + 10
    assert not sessions["train"] & sessions["val"] and not sessions["test"] & (
        sessions["train"] | sessions["val"])
    assert "web" in sessions["train"] and sessions["train"] != {"web"}
    assert len(list((tmp_path / "out/labels/train").iterdir())) == len(parts["train"])


def test_잘못된_데이터는_거부한다(tmp_path):
    with pytest.raises(ValueError, match="회차"):
        prepare(make(tmp_path / "a", ["day1", "day2"]), tmp_path / "out", LABELS)
    with pytest.raises(ValueError, match="클래스 번호"):
        prepare(make(tmp_path / "b", ["d1", "d2", "d3"], label="4 0.5 0.5 0.1 0.1"),
                tmp_path / "out", LABELS)
    source = make(tmp_path / "c", ["d1", "d2", "d3"])
    (source / "labels" / "d1_0000.txt").unlink()
    with pytest.raises(ValueError, match="라벨 파일이 없습니다"):
        prepare(source, tmp_path / "out", LABELS)


def test_노트북은_설정과_같은_크기로_내보낸다():
    book = json.loads((ROOT / "training" / "train_shape.ipynb").read_text("utf-8"))
    code = "\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code")
    assert f"IMGSZ = {load_config(ROOT / 'config.default.toml').shape.input_size}" in code


def test_공개_데이터만으로도_묶음을_쪼개지_않고_나눈다(tmp_path):
    source = tmp_path / "public"
    for name in ("images", "labels"):
        (source / name).mkdir(parents=True)
    for g in range(40):
        for i in range(30 if g == 0 else 1 + g % 4):
            stem = f"{'desk' if g % 2 else 'commons'}-{g}_{i}"
            (source / "images" / f"{stem}.jpg").write_bytes(b"x")
            (source / "labels" / f"{stem}.txt").write_text(
                "" if g % 5 == 4 else f"{g % 3} 0.5 0.5 0.1 0.1\n")
    parts = prepare(source, tmp_path / "out", ["a", "b", "c"], public=True)
    groups = {p: {i.stem.rsplit("_", 1)[0] for i, _ in pairs} for p, pairs in parts.items()}
    total = sum(map(len, parts.values()))
    assert total == len(list((source / "images").iterdir()))
    assert len(set.union(*groups.values())) == sum(map(len, groups.values()))  # 겹치는 묶음 없음
    assert "commons-0" in groups["train"]  # 가장 큰 묶음
    assert 0.6 < len(parts["train"]) / total < 0.8
    for pairs in parts.values():  # 세 곳 모두에 모든 품목과 빈 사진이 있다
        assert {label.read_text()[:1] for _, label in pairs} == {"0", "1", "2", ""}


def row(**values):
    return {"class": "mouse", "scene_type": "single", "page_url": "", "image_url": "", "license": "CC BY 4.0",
            "author": "", "width": "", "height": "", "notes": "", **values}


def desk(number, **values):
    return row(page_url=f"https://universe.roboflow.com/x/images/{number}",
               notes=f"보이는 품목: 마우스; Study desk items IMG_{number}", **values)


def photo(size=(40, 30)):
    data = io.BytesIO()
    Image.new("RGB", size, "white").save(data, "JPEG")
    return data.getvalue()


def test_배포한_목록을_읽고_확인_못함은_빈_값이_된다():
    rows = public.read_rows(ROOT / "training" / "training_images.csv")
    entries = public.build_entries(rows)
    assert len(entries) == 331
    assert Counter(e["source"] for e in entries.values()) == {"desk": 168, "commons": 124, "lvis": 39}
    assert not any("확인 못함" in v for r in rows for v in r.values())
    seen = Counter(k for r in rows for k in public.expected(r))
    assert seen == {0: 137, 1: 115, 2: 127}


def test_COCO_목록은_첫_목록과_겹치지_않고_허용한_라이선스만_있다():
    first, second = (public.read_rows(ROOT / "training" / f"training_images{name}.csv")
                     for name in ("", "_coco"))
    added = public.build_entries(second)
    assert len(public.build_entries(first + second)) == 331 + len(added)
    assert {e["source"] for e in added.values()} == {"lvis"}
    assert {r["license"] for r in second} == {"CC BY 2.0", "CC BY-SA 2.0"}


def test_LVIS_라벨은_여러_파일에서_찾고_없는_번호는_제외한다(tmp_path):
    names = [{"id": 1, "name": "calculator"}, {"id": 2, "name": "book"}]
    for part, number in (("val", 7), ("train", 8)):
        with zipfile.ZipFile(tmp_path / f"{part}.zip", "w") as z:
            z.writestr("lvis.json", json.dumps({
                "categories": names, "images": [{"id": number, "width": 100, "height": 200}],
                "annotations": [{"image_id": number, "category_id": c, "bbox": [10, 20, 30, 40]}
                                for c in (1, 2)]}))
    work = public.Work(tmp_path / "w", [row(notes=f"COCO id {n}") for n in (7, 8, 9)])
    public.add_lvis(work, [tmp_path / "val.zip", tmp_path / "train.zip"])
    a, b, c = work.entries.values()
    assert a["boxes"] == b["boxes"] == [[0, 0.1, 0.1, 0.4, 0.3]]
    assert c["status"] == "excluded"


def test_확장_목록은_앞의_목록과_겹치지_않고_원본_라벨을_넣을_수_있다(tmp_path):
    first, second, extra = (public.read_rows(ROOT / "training" / f"training_images{name}.csv")
                            for name in ("", "_coco", "_ext_raw"))
    assert len(public.build_entries(first + second + extra)) == len(first) + len(second) + len(extra)
    rows = [r for r in extra if public.origin(r) == "openimages"][:1] + [
        r for r in extra if public.origin(r) == "lvis"][:1]
    work = public.Work(tmp_path / "w", rows)
    names = [f"oi-{rows[0]['notes'].split('/ id ')[1].split(';')[0]}",
             f"lvis-{rows[1]['notes'].split('COCO id ')[1].split(';')[0]}"]
    with zipfile.ZipFile(tmp_path / "raw.zip", "w") as z:
        for name in names:
            z.writestr(f"images/{name}.jpg", photo())
            z.writestr(f"labels/{name}.txt", "2 0.5 0.5 0.2 0.4\n")
    assert public.add_raw(work, tmp_path / "raw.zip") == 2
    for key, entry in work.entries.items():
        assert entry["boxes"] == [[2, 0.4, 0.3, 0.6, 0.7]] and work.image(key).exists()


def test_번호가_가까운_책상_사진은_한_묶음이다():
    groups = public.desk_groups(["IMG_1", "IMG_9", "IMG_E12", "IMG_40"])
    assert groups["IMG_1"] == groups["IMG_9"] == groups["IMG_E12"] != groups["IMG_40"]


@pytest.mark.parametrize("names", ["names: ['Book', 'Calculator', 'Keyboard', 'Mouse']",
                                   "names:\n- Book\n- Calculator\n- Keyboard\n- Mouse\nnc: 4",
                                   "names:\n  0: Book\n  1: Calculator\n  2: Keyboard\n  3: Mouse"])
def test_roboflow에서_세_품목만_남기고_못_맞춘_사진은_제외한다(tmp_path, names):
    path = tmp_path / "desk.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data.yaml", names)
        z.writestr("train/images/IMG_1_jpg.rf.aa.jpg", photo())
        z.writestr("train/labels/IMG_1_jpg.rf.aa.txt",
                   "0 .5 .5 .2 .2\n3 .5 .5 .2 .4\n1 .1 .1 .3 .1 .3 .5 .1 .5\n")
        for part in ("aa", "bb"):
            z.writestr(f"train/images/IMG_2_jpg.rf.{part}.jpg", photo())
    work = public.Work(tmp_path / "w", [desk(1), desk(2), desk(30)])
    public.add_roboflow(work, path)
    first, second, third = work.entries.values()
    assert first["boxes"] == [[1, 0.4, 0.3, 0.6, 0.7], [0, 0.1, 0.1, 0.3, 0.5]]
    assert "2장" in second["reason"] and "없음" in third["reason"]


def test_노트북_자판은_빼고_따로_놓인_키보드는_남긴다():
    laptop, inside, outside = [3, 0, 0, .5, .5], [2, .1, .3, .4, .5], [2, .6, .6, .9, .8]
    assert public.drop_laptop_keys([laptop, inside, outside]) == [outside]


def test_검수한_사진만_쓰고_출처와_제외_목록을_남긴다(tmp_path):
    rows = [desk(1, author="A"), desk(2, author="B"), desk(3), desk(4, **{"class": "background"})]
    work = public.Work(tmp_path / "w", rows)
    keys = list(work.entries)
    for key in keys:
        work.image(key).write_bytes(photo())
        work.entries[key].update(status="drafted", boxes=[[1, .1, .1, .3, .3]])
    pages = public.write_review(work)
    assert len(pages) == 1 and all(k in pages[0].read_text("utf-8") for k in keys)
    result = tmp_path / "r.json"
    result.write_text(json.dumps({keys[0]: {"boxes": [[2, 0, 0, .5, 1]], "exclude": ""},
                                  keys[1]: {"boxes": [], "exclude": "개인정보: 얼굴"},
                                  keys[3]: {"boxes": [], "exclude": ""}}), "utf-8")
    public.apply_review(work, result)
    work.save()
    work = public.Work(tmp_path / "w", rows)  # 다시 열어도 검수 결과가 남는다
    assert set(public.finish(work)) == {keys[0], keys[3]}
    labels = tmp_path / "w" / "labels"
    assert (labels / f"{keys[0]}.txt").read_text() == "2 0.250000 0.500000 0.500000 1.000000\n"
    assert (labels / f"{keys[3]}.txt").read_text() == ""
    excluded = (tmp_path / "w" / "excluded.csv").read_text("utf-8-sig")
    assert "개인정보: 얼굴" in excluded and "검수하지 않음" in excluded
    assert keys[0] in (tmp_path / "w" / "ATTRIBUTION.md").read_text("utf-8")


def test_받지_못한_사진은_이유와_함께_제외한다(tmp_path, monkeypatch):
    def fail(url, contact):
        raise OSError("404")
    monkeypatch.setattr(public, "download", fail)
    work = public.Work(tmp_path, [row(page_url="https://commons.wikimedia.org/wiki/File:A.jpg")])
    public.fetch(work, pause=0, contact="https://example.org/me")
    assert next(iter(work.entries.values()))["reason"].startswith("다운로드 실패")


def test_tif는_jpg로_바꾸고_크게_찍힌_사진은_줄인다(tmp_path):
    data = io.BytesIO()
    Image.new("L", (4000, 2000)).save(data, "TIFF")
    public.store_image(data.getvalue(), tmp_path / "a.jpg", rotate=True)
    with Image.open(tmp_path / "a.jpg") as image:
        assert (image.format, image.size) == ("JPEG", (1600, 800))


def test_요청이_제한되면_정해_준_시간만_쉬고_또_막히면_멈춘다(monkeypatch):
    slept, calls = [], []

    def limited(request, timeout):
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 429, "", {"Retry-After": "600"}, io.BytesIO(b"slow down"))
    monkeypatch.setattr(public.urllib.request, "urlopen", limited)
    monkeypatch.setattr(public.time, "sleep", slept.append)
    with pytest.raises(public.Busy, match="이어서"):
        public.download("https://example.org/a.jpg")
    assert slept == [600] and len(calls) == 2


def test_로봇_정책으로_거절되면_기다리지_않고_바로_알린다(monkeypatch):
    seen = []

    def refused(request, timeout):
        seen.append(request.get_header("User-agent"))
        raise urllib.error.HTTPError(request.full_url, 429, "", {"Retry-After": "600"},
                                     io.BytesIO(b"does not comply with our robot policy"))
    monkeypatch.setattr(public.urllib.request, "urlopen", refused)
    monkeypatch.setattr(public.time, "sleep", lambda s: pytest.fail("기다리면 안 된다"))
    with pytest.raises(public.Busy, match="연락처"):
        public.download("https://example.org/a.jpg", contact="https://example.org/me")
    assert seen == [f"{public.AGENT} (https://example.org/me) {public.LIBRARY}"]


def test_Commons는_연락처가_있어야_받는다(tmp_path):
    work = public.Work(tmp_path, [row(page_url="https://commons.wikimedia.org/wiki/File:A.jpg")])
    for contact in ("", "내 이름", "a b@c.d", "+82 10-0000-0000"):
        with pytest.raises(ValueError, match="--contact"):
            public.fetch(work, pause=0, contact=contact)
    assert next(iter(work.entries.values()))["status"] == "waiting"


def test_큰_Commons_사진은_축소본을_먼저_받는다():
    base = "https://upload.wikimedia.org/wikipedia/commons"
    assert public.thumbnail(f"{base}/a/ab/B.jpg", "4000") == [
        f"{base}/thumb/a/ab/B.jpg/1280px-B.jpg", f"{base}/a/ab/B.jpg"]
    assert public.thumbnail(f"{base}/a/ab/B.tif", "4000")[0].endswith("/lossy-page1-1280px-B.tif.jpg")
    assert public.thumbnail(f"{base}/a/ab/B.jpg", "800") == [f"{base}/a/ab/B.jpg"]


def test_나눠_담은_사진과_라벨을_다른_곳에서_이어_쓴다(tmp_path):
    rows = [desk(n) for n in range(1, 6)]
    here, there = public.Work(tmp_path / "a", rows), public.Work(tmp_path / "b", rows)
    with pytest.raises(ValueError, match="하나도 없습니다"):
        public.pack(here, "desk")
    for key in list(here.entries)[:4]:
        here.image(key).write_bytes(photo())
        here.entries[key].update(status="labeled", boxes=[[1, .1, .1, .3, .3]])
    here.exclude(list(here.entries)[4], "라벨을 못 맞춤: 없음")
    paths = public.pack(here, "desk", limit=len(photo()) * 2)
    assert len(paths) == 2 and sum(public.unpack(there, p) for p in paths) == 5
    assert there.entries == here.entries
    assert sum(there.image(k).exists() for k in there.entries) == 4


def test_Drive에_올릴_조각을_합치면_모든_사진과_라벨이_있다(tmp_path):
    folder = tmp_path / "yolo"
    for part, size in (("train", 2000), ("val", 100)):
        for kind in ("images", "labels"):
            (folder / kind / part).mkdir(parents=True)
        Image.effect_noise((size, size), 50).convert("RGB").save(folder / "images" / part / f"{part}.jpg")
        (folder / "labels" / part / f"{part}.txt").write_text("0 .5 .5 .2 .2\n")
    (folder / "data.yaml").write_text("names: []\n")
    (tmp_path / "yolo_1of9.zip").write_text("예전 조각")
    paths = zip_parts(folder, limit=10_000)
    assert [p.name for p in paths] == [f"yolo_{i + 1}of{len(paths)}.zip" for i in range(len(paths))]
    assert len(paths) > 1 and sorted(tmp_path.glob("*.zip")) == sorted(paths)
    for path in paths:
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp_path / "out")
    names = {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()}
    assert {p.relative_to(tmp_path / "out") for p in (tmp_path / "out").rglob("*") if p.is_file()} == names
    with Image.open(tmp_path / "out" / "images" / "train" / "train.jpg") as image:
        assert image.size == (960, 960)


def test_사진을_늘려도_지난번_사진의_자리는_바뀌지_않는다(tmp_path):
    make(tmp_path / "old", [f"desk-{i}" for i in range(20)], count=2)
    before = prepare(tmp_path / "old", tmp_path / "first", ["calculator"], public=True)
    make(tmp_path / "new", [f"desk-{i}" for i in range(20)] + [f"oi-{i}" for i in range(40)], count=2)
    after = prepare(tmp_path / "new", tmp_path / "second", ["calculator"], public=True, keep=tmp_path / "first")
    for part, items in before.items():
        assert {image.name for image, _ in items} <= {image.name for image, _ in after[part]}
        assert any(image.name.startswith("oi-") for image, _ in after[part])
    with pytest.raises(ValueError, match="지난번 결과가 없는"):
        prepare(tmp_path / "new", tmp_path / "third", ["calculator"], public=True, keep=tmp_path / "없음")


def test_두_겹으로_그려진_박스는_하나만_남긴다():
    box, near = [0, 0.1, 0.1, 0.5, 0.5], [0, 0.1, 0.1, 0.501, 0.5]
    other, apart = [1, 0.1, 0.1, 0.5, 0.5], [0, 0.3, 0.1, 0.7, 0.5]
    assert public.drop_repeated([box, near, other, apart]) == [box, other, apart]
