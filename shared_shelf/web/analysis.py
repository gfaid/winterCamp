"""테스트 화면의 분석: 올린 사진과 영상을 프레임마다 인식하고 판정한다.

인식과 판정은 실제 프로그램과 같은 코드(shape, assign, judge)를 쓴다. 다른 점은 둘이다.
- 시각은 영상 속 시간(초)이다. 처리 속도와 상관없이 같은 영상은 같은 결과가 나온다.
- 선반 모서리 마커가 없는 영상은 화면 전체에서 물품을 찾고, 위치 없이 수량만 판정한다.
"""

from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from ..assign import KindAssigner
from ..config import Config
from ..judge import EventType, Judge, Status
from ..recognition import ShelfReader
from ..shape import Detector, Sighting, shelf_region

BASES = ("auto", "shelf", "frame")  # 자동, 선반 모서리 마커 기준, 화면 전체
_NO_PLACE = (1, 1)  # 화면 전체 기준에서는 모든 물품을 같은 자리로 보고 수량만 센다


@dataclass(frozen=True)
class Options:
    model: str  # models 폴더의 파일 이름
    confidence: float
    seconds: float  # 대여와 반납의 판정 기준 시간
    basis: str  # BASES 중 하나
    rate: float  # 영상에서 1초에 분석할 프레임 수
    counts: dict[str, int] = field(default_factory=dict)  # label → 총 수량. 없는 종류는 설정을 따른다


def with_counts(config: Config, counts: dict[str, int]) -> Config:
    """종류별 총 수량을 바꾼 설정. 이번 분석에만 쓰고 config.toml은 그대로 둔다."""
    kinds = []
    for kind in config.kinds:
        count = counts.get(kind.label, len(kind.marker_ids))
        # 설정을 읽을 때와 같은 방법으로 수량을 세는 번호를 채운다.
        first = 1000 + 100 * config.shape.labels.index(kind.label)
        ids = kind.marker_ids[:count]
        kinds.append(replace(kind, marker_ids=ids + tuple(range(first, first + count - len(ids)))))
    return replace(config, kinds=tuple(kinds))


class Analyzer:
    """프레임을 차례로 받아 화면에 보여줄 기록을 만든다."""

    def __init__(self, config: Config, detector: Detector, options: Options, judging: bool):
        self._reader = ShelfReader(config)
        self._detector = detector
        self._names = {k.label: k.name for k in config.kinds}
        self._kind_of = {m: k.name for k in config.kinds for m in k.marker_ids}
        self._judging = judging  # 사진 한 장은 시간이 없으므로 판정하지 않는다
        timing = replace(config.timing, rent_seconds=options.seconds, return_seconds=options.seconds)
        self._judge = Judge(timing, config.item_ids)
        self._assigner = KindAssigner({k.name: k.marker_ids for k in config.kinds})
        self.basis = None if options.basis == "auto" else options.basis

    def step(self, image: np.ndarray, time: float) -> dict:
        height, width = image.shape[:2]
        found = self._reader.read_markers(image)
        missing = self._reader.missing_corners(found)
        if self.basis is None:
            # 첫 프레임에 모서리 마커가 모두 보이면 선반 기준으로 정한다.
            self.basis = "frame" if missing else "shelf"
        to_shelf, region = None, (0, 0, width, height)
        usable = not (self.basis == "shelf" and missing)
        if self.basis == "shelf" and usable:
            to_shelf = self._reader.to_shelf(found)
            region = shelf_region(to_shelf, image.shape)

        items, sightings, places = [], [], []
        for found_item in sorted(self._detector.detect(image, region), key=lambda d: d.box):
            name = self._names.get(found_item.label)
            position = None
            if usable and name:
                position = (self._reader.place(found_item.outline, to_shelf)
                            if to_shelf is not None else _NO_PLACE)
            if position:
                sightings.append(Sighting(name, position))
                places.append(len(items))
            x0, y0, x1, y1 = found_item.box
            items.append({
                "label": found_item.label, "name": name or found_item.label,
                "score": round(found_item.score, 3),
                "box": [round(min(max(v, 0.0), 1.0), 5)
                        for v in (x0 / width, y0 / height, x1 / width, y1 / height)],
                "position": list(position) if position and to_shelf is not None else None,
                "state": "seen" if position else "outside",
            })

        events = []
        if self._judging:
            positions = None
            if usable:
                matched, extra = self._assigner.assign(sightings, self._judge.tracks())
                positions = {m: sightings[i].position for m, i in matched.items()}
                for index in extra:  # 설정의 보유 수량보다 많이 보인 물품은 판정에 쓰지 않는다
                    items[places[index]]["state"] = "extra"
            unknown = {m for m, t in self._judge.tracks().items() if t.status is Status.UNKNOWN}
            new = self._judge.update(time, positions)
            self._assigner.record(new)
            events = [{
                "type": e.type.value, "name": self._kind_of[e.marker_id], "time": round(e.at, 3),
                "decided": round(time, 3), "estimated": e.estimated,
                # 한 번도 확인하지 못한 물품을 대여 중으로 본 것. 영상 속에서 일어난 대여가 아니다.
                "initial": e.type is EventType.RENTED and e.marker_id in unknown,
                "position": list(e.position) if e.position and to_shelf is not None else None,
            } for e in new]

        record = {
            "time": round(time, 3), "usable": usable, "basis": self.basis,
            "missing_corners": list(missing) if self.basis == "shelf" else [],
            "items": items,
            "counts": dict(Counter(i["name"] for i in items if i["state"] != "outside")),
            "events": events,
        }
        if to_shelf is not None:
            record["region"] = [region[0] / width, region[1] / height,
                                region[2] / width, region[3] / height]
        if self._judging:
            record["stock"] = self.stock()
            record["pending"] = [
                {"name": self._kind_of[m], "type": kind.value,
                 "elapsed": round(elapsed, 2), "needed": needed}
                for m, (kind, elapsed, needed) in sorted(self._judge.pending().items())
            ]
        return record

    def stock(self) -> dict[str, dict[str, int]]:
        """종류마다 보관, 대여, 미확인 수량."""
        result = {name: {s.value: 0 for s in Status} for name in self._names.values()}
        for marker_id, track in self._judge.tracks().items():
            result[self._kind_of[marker_id]][track.status.value] += 1
        return result


def summarize(records: list[dict], names: list[str]) -> dict:
    """인식이 얼마나 안정적인지 종류마다 정리한다. 정답과 비교한 정확도가 아니다."""
    usable = [r for r in records if r["usable"]]
    kinds = {}
    for name in names:
        counts = Counter(r["counts"].get(name, 0) for r in usable)
        scores = [i["score"] for r in usable for i in r["items"]
                  if i["name"] == name and i["state"] != "outside"]
        usual, frames = counts.most_common(1)[0] if counts else (0, 0)
        kinds[name] = {
            "usual": usual,  # 가장 자주 나온 수량
            "steady": round(frames / len(usable), 3) if usable else None,  # 그 수량이 나온 프레임의 비율
            "least": min(counts, default=0), "most": max(counts, default=0),
            "score": round(sum(scores) / len(scores), 3) if scores else None,
        }
    return {"frames": len(records), "usable": len(usable), "kinds": kinds}


def score(records: list[dict], expected: dict[str, int]) -> dict | None:
    """테스터가 적은 실제 수량과 프레임마다 센 수량을 비교한다.

    영상 내내 수량이 같다고 보므로, 물품을 넣고 빼는 영상에서는 낮게 나온다.
    올린 파일 하나에서의 값이고, 실제 선반의 정확도(N1-01)가 아니다.
    """
    usable = [r for r in records if r["usable"]]
    if not usable or not expected:
        return None
    kinds = {}
    for name, count in expected.items():
        found = [r["counts"].get(name, 0) for r in usable]
        kinds[name] = {
            "expected": count,
            "match": round(sum(n == count for n in found) / len(found), 3),  # 수량이 같은 프레임의 비율
            "missed": round(sum(max(count - n, 0) for n in found) / len(found), 2),  # 프레임당 놓친 개수
            "extra": round(sum(max(n - count, 0) for n in found) / len(found), 2),  # 프레임당 더 센 개수
        }
    whole = sum(all(r["counts"].get(n, 0) == c for n, c in expected.items()) for r in usable)
    return {"frames": len(usable), "all": round(whole / len(usable), 3), "kinds": kinds}
