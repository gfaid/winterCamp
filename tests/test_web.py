"""테스트 화면: 브라우저에서 도는 계산(engine.js)이 Python과 같은 답을 내는지, 서버가 파일을 내주는지.

화면은 인식과 판정을 브라우저 안에서 한다. 같은 규칙이 Python과 JavaScript에 하나씩 있으므로,
무작위로 만든 상황을 둘 다에 넣어 결과를 비교한다. node가 없으면 그 비교는 건너뛴다.
탐지 결과는 가짜다. 통과해도 학습한 모델의 성능을 뜻하지 않는다.
"""

import json
import random
import shutil
import subprocess
import threading
import urllib.request
from dataclasses import replace

import numpy as np
import pytest

from shared_shelf.assign import KindAssigner
from shared_shelf.config import load_config
from shared_shelf.judge import Judge
from shared_shelf.recognition import ShelfReader
from shared_shelf.shape import OnnxDetector, Sighting, shelf_region
from shared_shelf.web.server import SETTINGS, WEB, bundled_models, create_server, settings
from tests.conftest import ROOT

NODE = shutil.which("node")
CORNERS = [[310.0, 205.0], [1490.0, 180.0], [280.0, 930.0], [1530.0, 960.0]]  # 화면에 비스듬히 놓인 선반


@pytest.fixture(params=["test", "operation"])
def config(request):
    return load_config(ROOT / "config.default.toml", request.param, "shape")


def _scenario(config, seed: int) -> dict:
    """물품이 들고 나고 옮겨지는 무작위 상황. 판정할 수 없는 프레임과 긴 공백도 섞는다."""
    pick = random.Random(seed)
    kinds = [(k.name, list(k.marker_ids)) for k in config.kinds]
    floors, slots = config.shelf.floors, config.shelf.slots
    on_shelf = {name: [(pick.randint(1, floors), pick.randint(1, slots)) for _ in ids[:pick.randint(0, len(ids))]]
                for name, ids in kinds}
    frames, time = [], 0.0
    for _ in range(pick.randint(60, 160)):
        time += pick.choice([0.2, 0.2, 0.5, 0.5, 1.0, 1.0, 3.0])
        for name, ids in kinds:
            places, act = on_shelf[name], pick.random()
            if act < 0.03 and places:
                places.pop(pick.randrange(len(places)))
            elif act < 0.06 and len(places) <= len(ids):  # 보유 수량보다 하나 많아질 수도 있다
                places.append((pick.randint(1, floors), pick.randint(1, slots)))
            elif act < 0.08 and places:
                places[pick.randrange(len(places))] = (pick.randint(1, floors), pick.randint(1, slots))
        if pick.random() < 0.08:
            frames.append({"time": time, "sightings": None})
            continue
        seen = [[name, list(place)] for name, places in on_shelf.items() for place in places
                if pick.random() > 0.05]  # 가끔 놓친다
        pick.shuffle(seen)
        frames.append({"time": time, "sightings": seen})
    return {"timing": vars(config.timing), "kinds": kinds, "frames": frames}


def _judge_in_python(config, scenario: dict) -> list[dict]:
    kinds = dict(scenario["kinds"])
    judge = Judge(config.timing, [m for ids in kinds.values() for m in ids])
    assigner, result = KindAssigner(kinds), []
    for frame in scenario["frames"]:
        positions, extra = None, []
        if frame["sightings"] is not None:
            seen = [Sighting(kind, tuple(place)) for kind, place in frame["sightings"]]
            matched, extra = assigner.assign(seen, judge.tracks())
            positions = {m: seen[i].position for m, i in matched.items()}
        events = judge.update(frame["time"], positions)
        assigner.record(events)
        result.append({
            "events": [[e.type.value, e.marker_id, e.at, e.position and list(e.position), e.estimated]
                       for e in events],
            "extra": extra,
            "tracks": [[m, t.status.value, t.position and list(t.position), t.waiting]
                       for m, t in judge.tracks().items()],
            "pending": [[m, kind.value, elapsed, needed]
                        for m, (kind, elapsed, needed) in judge.pending().items()],
        })
    return result


def _in_javascript(task: dict) -> dict:
    task = {"scenarios": [], "shelves": [], "outputs": []} | task
    done = subprocess.run([NODE, str(ROOT / "tests" / "web_engine.mjs")], input=json.dumps(task),
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _close(a, b, error: float = 1e-6) -> bool:
    """오차 범위 안에서 같은지. 두 언어의 실수 계산은 끝자리가 다를 수 있다."""
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) < error
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_close(x, y, error) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], error) for k in a)
    return a == b


needs_node = pytest.mark.skipif(not NODE, reason="node가 없어 JavaScript 쪽을 실행할 수 없다")


@needs_node
def test_판정과_번호_배정이_Python과_같다(config):
    scenarios = [_scenario(config, seed) for seed in range(40)]
    expected = [_judge_in_python(config, s) for s in scenarios]
    assert sum(len(f["events"]) for frames in expected for f in frames) > 200  # 사건이 충분히 일어난 상황이다
    got = _in_javascript({"scenarios": scenarios})["scenarios"]
    for seed, (mine, theirs) in enumerate(zip(expected, got)):
        for number, (a, b) in enumerate(zip(mine, theirs, strict=True)):
            assert _close(a, b), f"{seed}번 상황의 {number}번째 프레임이 다르다"


@needs_node
def test_층과_칸과_선반_영역이_Python과_같다(config):
    reader, pick = ShelfReader(config), random.Random(7)
    found = {c: np.float32([p] * 4) for c, p in zip(config.markers.corners, CORNERS)}
    to_shelf = reader.to_shelf(found)
    points = [[pick.uniform(100, 1800), pick.uniform(-50, 1100)] for _ in range(400)]
    places = []
    for x, y in points:
        place = reader.place(np.float32([[x, y]] * 4), to_shelf)
        places.append(place and list(place))
    assert {None, 1, config.shelf.floors} <= {p and p[0] for p in places}  # 선반 밖과 맨 위·아래층이 모두 있다
    got = _in_javascript({"shelves": [{
        "shelf": vars(config.shelf), "corners": CORNERS, "points": points, "size": [1920, 1080]}]})["shelves"][0]
    assert got["places"] == places
    assert got["region"] == list(shelf_region(to_shelf, (1080, 1920, 3)))


@needs_node
def test_모델_출력_해석이_Python과_같다(config):
    pick, labels, size = np.random.default_rng(3), config.shape.labels, config.shape.input_size
    count = 300
    output = np.zeros((1, 4 + len(labels), count), np.float32)
    output[0, :2] = pick.uniform(100, size - 100, (2, count))  # 상자 중심
    output[0, 2:4] = pick.uniform(40, 300, (2, count))  # 너비와 높이
    output[0, 4:] = pick.uniform(0, 1, (len(labels), count)) ** 3  # 대부분 낮은 점수
    region = (200, 100, 1700, 1000)

    class Net:  # 정해 둔 출력을 그대로 돌려주는 가짜 모델
        def setInput(self, blob): pass
        def forward(self): return output

    image = np.zeros((1080, 1920, 3), np.uint8)
    expected = [[d.label, d.score, list(d.box)] for d in OnnxDetector(config.shape, Net()).detect(image, region)]
    assert len(expected) > 5
    got = _in_javascript({"outputs": [{
        "data": output.ravel().tolist(), "dims": list(output.shape), "labels": list(labels),
        "confidence": config.shape.confidence, "overlap": config.shape.overlap,
        "region": list(region), "size": size}]})["decoded"][0]
    order = lambda found: sorted(found, key=lambda d: -d[1])
    # Python은 32비트 실수로 계산해 화소의 1/100쯤 다를 수 있다.
    assert _close(order(expected), order(got), 0.01)


def test_올려_둔_설정이_config와_같다():
    """config.toml을 고치면 python -m shared_shelf web-settings로 다시 만들어야 한다."""
    config = load_config(ROOT / "config.toml", None, "shape")
    saved = json.loads(SETTINGS.read_text("utf-8"))
    assert saved == settings(config, bundled_models())
    assert saved["model"] in saved["models"]  # GitHub Pages에서 내려받을 모델이 들어 있다


def test_설정에_판정_시간과_종류가_그대로_들어간다(config):
    made = settings(config, ["shelf.onnx"])
    assert made["timing"]["rent_seconds"] == config.timing.rent_seconds
    assert made["timing"]["return_seconds"] == config.timing.return_seconds
    assert [k["name"] for k in made["kinds"]] == [k.name for k in config.kinds]
    assert [len(k["marker_ids"]) for k in made["kinds"]] == [len(k.marker_ids) for k in config.kinds]
    assert made["corners"] == list(config.markers.corners)


def test_화면에_필요한_파일이_모두_있다():
    page = (WEB / "index.html").read_text("utf-8")
    for name in ("engine.js", "runs.js", "settings.json", "vendor/ort.wasm.min.mjs",
                 "vendor/ort-wasm-simd-threaded.mjs", "vendor/ort-wasm-simd-threaded.wasm",
                 "vendor/aruco-cv.js", "vendor/aruco.js", "vendor/aruco_4x4_1000.js"):
        assert (WEB / name).is_file(), name
    assert "/api/" not in page  # 서버에 요청하지 않는다


@pytest.fixture
def server(tmp_path):
    base = load_config(ROOT / "config.default.toml", "test", "shape")
    config = replace(base, shape=replace(base.shape, model=tmp_path / "shelf.onnx"))
    made = create_server(config, port=0)
    threading.Thread(target=made.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{made.server_address[1]}", config, tmp_path
    made.shutdown()
    made.server_close()


def _get(url: str):
    with urllib.request.urlopen(url, timeout=10) as response:
        return response.headers, response.read()


def test_서버가_화면과_내_설정을_내준다(server):
    base, config, folder = server
    headers, body = _get(base + "/")
    assert "공유 선반 인식 테스트" in body.decode()
    assert headers["Cross-Origin-Opener-Policy"] == "same-origin"  # 모델을 여러 스레드로 돌리는 조건
    assert headers["Cross-Origin-Embedder-Policy"] == "require-corp"
    assert _get(base + "/engine.js")[0]["Content-Type"].startswith("text/javascript")
    assert _get(base + "/vendor/ort.wasm.min.mjs")[0]["Content-Type"].startswith("text/javascript")
    (folder / "mine.onnx").write_bytes(b"x")
    made = json.loads(_get(base + "/settings.json")[1])
    assert made["timing"]["rent_seconds"] == config.timing.rent_seconds  # 올려 둔 파일이 아니라 지금 설정이다
    assert "mine.onnx" in made["models"] and set(bundled_models()) <= set(made["models"])


def test_서버는_models_폴더의_모델을_먼저_내준다(server):
    base, _, folder = server
    (folder / "shelf.onnx").write_bytes(b"my model")
    assert _get(base + "/model/shelf.onnx")[1] == b"my model"
    (folder / "shelf.onnx").unlink()
    assert _get(base + "/model/shelf.onnx")[1] == (WEB / "model" / "shelf.onnx").read_bytes()
