"""N1-01 인식 정확도를 프레임 기준으로 잰다.

정확도 = 기대한 마커가 모두 지정 층에서 읽힌 프레임 수 / 전체 프레임 수.
하나라도 놓치거나 모서리 기준 마커가 안 보이면 그 프레임은 실패다.
형태 방식은 개체를 모르므로 종류와 층별 개수가 기대와 정확히 같은지 본다.
"""

from collections import Counter
from collections.abc import Mapping

from .config import Config
from .recognition import Recognition
from .shape import ShapeRecognition


class FrameAccuracy:
    def __init__(self, expected_floors: Mapping[int, int]):
        self._expected = dict(expected_floors)
        self.frames = 0
        self.correct = 0
        self.no_corners = 0
        self.failures: Counter = Counter()  # 물품 마커별 실패 프레임 수

    def add(self, result: Recognition) -> None:
        self.frames += 1
        if result.positions is None:
            self.no_corners += 1
            return
        failed = self._failed(result)
        self.failures.update(failed)
        self.correct += not failed

    def _failed(self, result) -> list:
        return [
            m for m, floor in self._expected.items()
            if m not in result.positions or result.positions[m][0] != floor
        ]

    @property
    def ratio(self) -> float:
        return self.correct / self.frames if self.frames else 0.0


class KindAccuracy(FrameAccuracy):
    def __init__(self, config: Config):
        super().__init__({})
        self._counts = Counter({(k.name, k.floor): len(k.marker_ids) for k in config.kinds})

    def _failed(self, result: ShapeRecognition) -> list[str]:
        seen = Counter((s.kind, s.position[0]) for s in result.positions)
        wrong = (seen - self._counts) + (self._counts - seen)  # 더 보인 것과 놓친 것
        return sorted({kind for kind, _ in wrong})


def create_accuracy(config: Config) -> FrameAccuracy:
    return KindAccuracy(config) if config.method == "shape" else FrameAccuracy(config.home_floors)
