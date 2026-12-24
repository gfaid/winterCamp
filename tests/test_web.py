"""테스트 화면: 올린 사진과 영상의 분석, 저장, 웹 요청.

탐지 결과는 가짜다. 통과해도 학습한 모델의 성능을 뜻하지 않는다.
"""

import json
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from shared_shelf.config import load_config
from shared_shelf.shape import Detection
from shared_shelf.web.analysis import Analyzer, Options, score, summarize, with_counts
from shared_shelf.web.runs import export
from shared_shelf.web.server import create_server
from tests.conftest import ROOT

KEYBOARD = "키보드"
BOX = (100.0, 200.0, 300.0, 280.0)


class BrightDetector:
    """화면이 밝을 때만 키보드 하나를 찾는다."""

    def __init__(self, shape=None):
        pass

    def detect(self, image, region):
        return [Detection("keyboard", 0.9, BOX)] if image.mean() > 100 else []


@pytest.fixture
def web_config():
    return load_config(ROOT / "config.default.toml", "test", "shape")


def options(config, **changes):
    values = dict(model="shelf.onnx", confidence=0.5, seconds=config.timing.rent_seconds,
                  basis="auto", rate=4.0)
    return Options(**{**values, **changes})


def play(analyzer, parts, step=0.25):
    """(밝기, 초)의 목록을 영상처럼 차례로 보여준다."""
    records, now = [], 0.0
    for bright, seconds in parts:
        image = np.full((480, 640, 3), 200 if bright else 20, np.uint8)
        for _ in range(round(seconds / step)):
            records.append(analyzer.step(image, now))
            now += step
    return records


def events(records, initial=False):
    return [(e["type"], e["name"], e["time"]) for r in records for e in r["events"]
            if e["initial"] == initial]


def test_마커_없는_영상은_수량만으로_대여와_반납을_판정한다(web_config):
    hold = web_config.timing.rent_seconds
    analyzer = Analyzer(web_config, BrightDetector(), options(web_config), judging=True)
    records = play(analyzer, [(True, hold + 2), (False, hold + 2), (True, hold + 2)])

    assert analyzer.basis == "frame"
    assert events(records) == [("최초 확인", KEYBOARD, 0.0), ("대여", KEYBOARD, hold + 2),
                               ("반납", KEYBOARD, 2 * hold + 4)]
    assert all(r["usable"] and r["items"] == [] or r["items"][0]["position"] is None
               for r in records)
    assert analyzer.stock()[KEYBOARD] == {"미확인": 0, "보관": 1, "대여": 3}


def test_한_번도_보이지_않은_물품의_대여는_따로_표시한다(web_config):
    analyzer = Analyzer(web_config, BrightDetector(), options(web_config), judging=True)
    records = play(analyzer, [(True, web_config.timing.rent_seconds + 1)])

    total = sum(len(k.marker_ids) for k in web_config.kinds)
    assert len(events(records, initial=True)) == total - 1
    assert {e[0] for e in events(records, initial=True)} == {"대여"}


def test_판정_중인_물품의_경과_시간을_보여준다(web_config):
    analyzer = Analyzer(web_config, BrightDetector(), options(web_config, seconds=8.0), judging=True)
    records = play(analyzer, [(True, 10), (False, 3)])

    [waiting] = [p for p in records[-1]["pending"] if p["name"] == KEYBOARD]
    assert (waiting["type"], waiting["needed"]) == ("대여", 8.0)
    assert 2 < waiting["elapsed"] < 3.1


def test_선반_마커가_보이면_층과_칸을_붙인다(web_config, shelf_image):
    class Corner:
        def detect(self, image, region):
            self.region = region
            height, width = image.shape[:2]
            # 화면 한가운데와 선반 밖(왼쪽 위 구석)
            return [Detection("keyboard", 0.8, (width / 2 - 20, height / 2 - 20, width / 2 + 20, height / 2 + 20)),
                    Detection("mouse", 0.7, (0.0, height - 12.0, 10.0, height - 2.0))]

    detector = Corner()
    analyzer = Analyzer(web_config, detector, options(web_config), judging=True)
    record = analyzer.step(shelf_image, 0.0)

    assert analyzer.basis == "shelf" and record["usable"] and "region" in record
    inside = [i for i in record["items"] if i["name"] == KEYBOARD][0]
    floor, slot = inside["position"]
    assert 1 <= floor <= web_config.shelf.floors and 1 <= slot <= web_config.shelf.slots
    assert record["counts"] == {KEYBOARD: 1} or "마우스" in record["counts"]


def test_선반_기준에서_마커가_가려진_프레임은_판정에_쓰지_않는다(web_config, shelf_image):
    analyzer = Analyzer(web_config, BrightDetector(), options(web_config, basis="shelf"), judging=True)
    hidden = np.full_like(shelf_image, 200)
    records = [analyzer.step(hidden, t * 0.5) for t in range(40)]

    assert not any(r["usable"] for r in records)
    assert len(records[0]["missing_corners"]) == 4
    assert events(records) == [] and events(records, initial=True) == []  # 모두 대여로 기록되지 않는다


def test_보유_수량보다_많이_보이면_초과로_표시한다(web_config):
    class Many:
        def detect(self, image, region):
            return [Detection("keyboard", 0.9, (10.0 + 40 * i, 10.0, 40.0 + 40 * i, 40.0)) for i in range(6)]

    record = Analyzer(web_config, Many(), options(web_config), judging=True).step(
        np.zeros((480, 640, 3), np.uint8), 0.0)
    assert [i["state"] for i in record["items"]].count("extra") == 2


def test_종류별_총_수량을_이번_분석에만_바꾼다(web_config):
    changed = with_counts(web_config, {"keyboard": 1, "mouse": 7})
    counts = {k.name: len(k.marker_ids) for k in changed.kinds}
    assert (counts[KEYBOARD], counts["마우스"], counts["전자계산기"]) == (1, 7, 4)
    assert len(set(changed.item_ids)) == len(changed.item_ids)  # 번호가 겹치지 않는다
    assert {len(k.marker_ids) for k in web_config.kinds} == {4}  # 원래 설정은 그대로다

    analyzer = Analyzer(changed, BrightDetector(), options(web_config), judging=True)
    records = play(analyzer, [(True, web_config.timing.rent_seconds + 1)])
    assert analyzer.stock()[KEYBOARD] == {"미확인": 0, "보관": 1, "대여": 0}
    assert len(events(records, initial=True)) == 7 + 4 + 4  # 마우스 7, 전자계산기 4, 책받침 4


def test_요약은_수량이_일정한_정도를_센다():
    records = [{"usable": True, "counts": {"키보드": n}, "items": [
        {"name": "키보드", "score": 0.8, "state": "seen"}] * n} for n in (2, 2, 2, 1)]
    records.append({"usable": False, "counts": {}, "items": []})
    kind = summarize(records, ["키보드"])["kinds"]["키보드"]
    assert (kind["usual"], kind["steady"], kind["least"], kind["most"]) == (2, 0.75, 1, 2)


def test_실제_수량을_주면_프레임_기준_정확도를_계산한다():
    records = [{"usable": True, "counts": c} for c in (
        {"키보드": 2, "마우스": 1}, {"키보드": 2}, {"키보드": 1, "마우스": 1}, {"키보드": 3, "마우스": 1})]
    records.append({"usable": False, "counts": {}})  # 판정에 쓰지 않은 프레임은 세지 않는다

    result = score(records, {"키보드": 2, "마우스": 1})
    assert (result["frames"], result["all"]) == (4, 0.25)
    assert result["kinds"]["키보드"] == {"expected": 2, "match": 0.5, "missed": 0.25, "extra": 0.25}
    assert result["kinds"]["마우스"]["match"] == 0.75
    assert score(records, {}) is None and score(records[-1:], {"키보드": 1}) is None


# ---------- 웹 요청 ----------

@pytest.fixture
def site(web_config, tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "shelf.onnx").write_bytes(b"fake")
    shape = web_config.shape.__class__(**{**vars(web_config.shape), "model": tmp_path / "models" / "shelf.onnx"})
    config = web_config.__class__(**{**vars(web_config), "shape": shape})
    server = create_server(config, tmp_path / "uploads", port=0, limit_mb=5, make_detector=BrightDetector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", tmp_path / "uploads"
    server.shutdown()
    server.server_close()


def call(url, data=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10) as response:
            body = response.read()
            json_body = response.headers["Content-Type"].startswith("application/json")
            return response.status, json.loads(body) if json_body else body
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def finished(base, run_id):
    for _ in range(200):
        state = call(f"{base}/api/runs/{run_id}")[1]
        if state["status"] in ("done", "failed"):
            return state
        time.sleep(0.05)
    raise AssertionError("분석이 끝나지 않았습니다")


def picture(bright=True):
    return cv2.imencode(".png", np.full((240, 320, 3), 200 if bright else 20, np.uint8))[1].tobytes()


def test_사진을_올리면_원본과_결과가_폴더에_남는다(site):
    base, uploads = site
    status, made = call(f"{base}/api/runs?name=desk.png&confidence=0.4", picture())
    assert status == 201
    state = finished(base, made["id"])

    assert state["status"] == "done" and state["latest"]["counts"] == {KEYBOARD: 1}
    assert "stock" not in state["latest"]  # 사진 한 장으로는 대여와 반납을 판정하지 않는다
    folder = uploads / made["id"]
    assert (folder / "source.png").read_bytes() == picture()
    saved = json.loads((folder / "run.json").read_text("utf-8"))
    assert saved["options"]["confidence"] == 0.4 and len(saved["model"]["sha256"]) == 64
    assert len((folder / "frames.jsonl").read_text("utf-8").splitlines()) == 1
    assert call(f"{base}/api/runs/{made['id']}/image/0")[1][:2] == b"\xff\xd8"
    assert call(f"{base}/")[1].startswith(b"<!doctype html>")


def test_영상을_올리면_프레임마다_기록하고_판정한다(site, tmp_path):
    base, uploads = site
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 4, (320, 240))
    for bright in [True] * 28 + [False] * 28:
        writer.write(np.full((240, 320, 3), 200 if bright else 20, np.uint8))
    writer.release()

    made = call(f"{base}/api/runs?name=clip.avi&rate=4&seconds=5&count_keyboard=2", path.read_bytes())[1]
    state = finished(base, made["id"])
    assert state["options"]["counts"]["keyboard"] == 2
    assert [k["count"] for k in state["kinds"] if k["name"] == KEYBOARD] == [2]
    assert state["stock"][KEYBOARD] == {"미확인": 0, "보관": 0, "대여": 2}

    assert state["status"] == "done" and state["frames"] == 56
    assert [(e["type"], e["time"]) for e in state["events"] if not e["initial"]] == [
        ("최초 확인", 0.0), ("대여", 7.0)]
    assert len(call(f"{base}/api/runs/{made['id']}?since=50")[1]["series"]) == 6
    assert call(f"{base}/api/runs/{made['id']}/frames/30")[1]["counts"] == {}
    assert call(f"{base}/api/runs")[1][0]["events"] == 2

    drafts = tmp_path / "drafts"
    assert export(uploads, drafts, ["calculator", "mouse", "keyboard"], every=2.0) == 7
    first = sorted((drafts / "labels").iterdir())[0]
    assert first.name == f"up-{made['id']}_00000.txt"
    numbers = first.read_text("utf-8").split()
    assert numbers[0] == "2" and [round(float(v), 3) for v in numbers[1:]] == [0.625, 0.917, 0.625, 0.167]
    assert len(list((drafts / "images").iterdir())) == 7


def test_테스터의_의견을_결과와_함께_저장한다(site):
    base, uploads = site
    run_id = call(f"{base}/api/runs?name=a.png", picture())[1]["id"]
    finished(base, run_id)
    body = json.dumps({"verdict": "일부 틀림", "expected": {KEYBOARD: 2, "없는 종류": 1}, "memo": "어두움"})

    assert call(f"{base}/api/runs/{run_id}/feedback", body.encode())[0] == 200
    saved = json.loads((uploads / run_id / "run.json").read_text("utf-8"))["feedback"]
    assert (saved["verdict"], saved["expected"], saved["memo"]) == ("일부 틀림", {KEYBOARD: 2}, "어두움")
    assert saved["accuracy"]["all"] == 0.0
    assert saved["accuracy"]["kinds"][KEYBOARD] == {"expected": 2, "match": 0.0, "missed": 1.0, "extra": 0.0}
    only_count = json.dumps({"expected": {KEYBOARD: 1}}).encode()  # 수량만 적어도 저장된다
    assert call(f"{base}/api/runs/{run_id}/feedback", only_count)[1]["accuracy"]["all"] == 1.0
    assert call(f"{base}/api/runs/{run_id}/feedback", b"{}")[0] == 400
    assert call(f"{base}/api/runs/{run_id}/feedback", b'{"verdict": "?"}')[0] == 400


@pytest.mark.parametrize("query", ["name=a.exe", "name=a.png&confidence=2", "name=a.png&model=../x.onnx",
                                   "name=a.png&basis=other", "name=a.png&rate=abc",
                                   "name=a.png&count_keyboard=0", "name=a.png&count_mouse=101"])
def test_받을_수_없는_파일과_값은_거절하고_남기지_않는다(site, query):
    base, uploads = site
    status, body = call(f"{base}/api/runs?{query}", picture())
    assert status == 400 and body["error"]
    assert list(uploads.iterdir()) == []


def test_너무_큰_파일과_없는_주소는_거절한다(site):
    base, uploads = site
    assert call(f"{base}/api/runs?name=a.png", b"0" * 5_000_001)[0] == 400
    assert call(f"{base}/api/runs/20260101-000000-abcdef")[0] == 404
    assert call(f"{base}/api/runs/../../config.toml")[0] == 404
    assert list(uploads.iterdir()) == []


def test_저장하지_않을_때는_최근_것만_두고_지운다(web_config, tmp_path, monkeypatch):
    from shared_shelf.web import server as web_server
    monkeypatch.setattr(web_server, "TEMPORARY_RUNS", 2)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "shelf.onnx").write_bytes(b"fake")
    shape = web_config.shape.__class__(**{**vars(web_config.shape), "model": tmp_path / "models" / "shelf.onnx"})
    config = web_config.__class__(**{**vars(web_config), "shape": shape})
    server = create_server(config, tmp_path / "temporary", port=0, make_detector=BrightDetector, saving=False)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert call(f"{base}/api/info")[1]["saving"] is False
        made = []
        for _ in range(4):
            made.append(call(f"{base}/api/runs?name=a.png", picture())[1]["id"])
            finished(base, made[-1])
            time.sleep(1.05)  # 올린 번호는 초 단위다
        assert [r["id"] for r in call(f"{base}/api/runs")[1]] == made[:0:-1][:3]
        assert sorted(p.name for p in (tmp_path / "temporary").iterdir()) == made[1:]
        assert call(f"{base}/api/runs/{made[0]}")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_읽을_수_없는_파일은_실패로_남긴다(site):
    base, _ = site
    run_id = call(f"{base}/api/runs?name=broken.png", b"not a picture")[1]["id"]
    state = finished(base, run_id)
    assert state["status"] == "failed" and state["error"]
