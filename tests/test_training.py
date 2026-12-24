import json

import pytest

from shared_shelf.config import load_config
from tests.conftest import ROOT
from training.prepare_dataset import prepare, read_labels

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
