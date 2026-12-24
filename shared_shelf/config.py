"""설정 파일을 읽고 값이 서로 맞는지 확인한다."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


METHODS = ("shape", "marker")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Timing:
    rent_seconds: float
    return_seconds: float
    move_confirm_seconds: float
    return_miss_tolerance_seconds: float
    max_frame_gap_seconds: float


@dataclass(frozen=True)
class Shelf:
    floors: int
    slots: int
    edge_tolerance: float


@dataclass(frozen=True)
class Markers:
    dictionary: str
    top_left: int
    top_right: int
    bottom_left: int
    bottom_right: int
    corner_size_mm: float

    @property
    def corners(self) -> tuple[int, int, int, int]:
        """왼쪽 위, 오른쪽 위, 왼쪽 아래, 오른쪽 아래 순서."""
        return self.top_left, self.top_right, self.bottom_left, self.bottom_right


@dataclass(frozen=True)
class Shape:
    """형태 인식 모델."""

    model: Path
    labels: tuple[str, ...]
    input_size: int
    confidence: float
    overlap: float


@dataclass(frozen=True)
class Kind:
    name: str
    label: str
    floor: int
    marker_ids: tuple[int, ...]  # 형태 방식에서는 수량을 세는 번호
    marker_size_mm: float = 40
    slots: tuple[int, ...] | None = None  # 지정 칸. None이면 층 전체


@dataclass(frozen=True)
class Camera:
    index: int
    width: int
    height: int
    frames_per_second: float
    reconnect_seconds: float


@dataclass(frozen=True)
class Config:
    method: str  # METHODS 중 하나
    profile: str
    timing: Timing
    shelf: Shelf
    markers: Markers
    shape: Shape
    kinds: tuple[Kind, ...]
    camera: Camera
    database: Path
    log: Path
    accuracy_target: float
    simulator_image: Path
    simulator_database: Path
    simulator_video: Path

    @property
    def item_ids(self) -> tuple[int, ...]:
        return tuple(m for k in self.kinds for m in k.marker_ids)

    @property
    def home_floors(self) -> dict[int, int]:
        return {m: k.floor for k in self.kinds for m in k.marker_ids}

    def home_slots(self, kind: Kind) -> tuple[int, ...]:
        return kind.slots or tuple(range(1, self.shelf.slots + 1))

    @property
    def designated(self) -> dict[tuple[int, int], Kind]:
        """(층, 칸) → 지정 종류. 지정하지 않은 칸은 없다."""
        return {(k.floor, s): k for k in self.kinds for s in self.home_slots(k)}

    def floor_name(self, floor: int) -> str:
        return ", ".join(k.name for k in self.kinds if k.floor == floor) or "지정 없음"


def load_config(path: str | Path = "config.toml", profile: str | None = None,
                method: str | None = None) -> Config:
    path = Path(path).resolve()
    with path.open("rb") as f:
        raw = tomllib.load(f)
    try:
        config = _build(path, raw, profile, method)
    except (KeyError, TypeError) as error:
        raise ConfigError(f"빠졌거나 모르는 설정이 있습니다: {error}") from error
    _validate(config)
    return config


def _build(path: Path, raw: dict, profile: str | None, method: str | None) -> Config:
    timing = dict(raw["timing"])
    profiles = timing.pop("profiles")
    profile = profile or timing["profile"]
    timing.pop("profile")
    if profile not in profiles:
        raise ConfigError(f"기준 시간 묶음 '{profile}'이 설정에 없습니다: {sorted(profiles)}")
    method = method or raw["recognition"]["method"]
    if method not in METHODS:
        raise ConfigError(f"인식 방식 '{method}'을 모릅니다: {list(METHODS)}")
    shape = raw["shape"]
    return Config(
        method=method,
        profile=profile,
        timing=Timing(**timing, **profiles[profile]),
        shelf=Shelf(**raw["shelf"]),
        markers=Markers(**raw["markers"]),
        shape=Shape(**{**shape, "model": path.parent / shape["model"],
                       "labels": tuple(shape["labels"])}),
        kinds=tuple(_kind(k, method, shape["labels"]) for k in raw["kinds"] if method in _methods(k)),
        camera=Camera(**raw["camera"]),
        database=path.parent / raw["storage"][f"{method}_database"],
        log=path.parent / raw["storage"]["log"],
        accuracy_target=raw["accuracy"]["target"],
        simulator_image=path.parent / raw["simulator"]["image"],
        simulator_database=path.parent / raw["simulator"]["database"],
        simulator_video=path.parent / raw["simulator"]["video"],
    )


def _methods(raw: dict) -> list[str]:
    """이 종류를 관리하는 인식 방식. 적지 않으면 모든 방식이다."""
    methods = raw.get("methods", list(METHODS))
    if not isinstance(methods, list) or not methods or not set(methods) <= set(METHODS):
        raise ConfigError(f"{raw['name']}의 methods는 {list(METHODS)} 중에서 골라야 합니다")
    return methods


def _kind(raw: dict, method: str, labels: list[str]) -> Kind:
    raw = {"label": raw["name"], **raw}
    raw.pop("methods", None)
    ids = list(raw.pop("marker_ids", []))
    count = raw.pop("count", len(ids))
    if not isinstance(count, int) or not 1 <= count <= 100:
        raise ConfigError(f"{raw['name']}의 count는 1~100이어야 합니다")
    if method == "marker" and len(ids) != count:
        raise ConfigError(f"{raw['name']}: 마커 방식에서는 marker_ids가 count와 같은 {count}개여야 합니다")
    if method == "shape":
        if raw["label"] not in labels:
            raise ConfigError(f"[shape] labels에 없는 label입니다: {raw['label']}")
        # 모자란 번호는 마커와 겹치지 않는 값으로 채운다. 다시 시작해도 같은 번호가 나온다.
        first = 1000 + 100 * labels.index(raw["label"])
        ids = ids[:count] + list(range(first, first + count - len(ids)))
    if "slots" in raw:
        raw["slots"] = tuple(raw["slots"])
    return Kind(**raw, marker_ids=tuple(ids))


def _validate(config: Config) -> None:
    shelf, timing = config.shelf, config.timing
    if shelf.floors < 1 or shelf.slots < 1:
        raise ConfigError("선반의 층과 칸은 1 이상이어야 합니다")
    if min(timing.rent_seconds, timing.return_seconds, timing.max_frame_gap_seconds) <= 0:
        raise ConfigError("기준 시간은 0보다 커야 합니다")
    if min(timing.move_confirm_seconds, timing.return_miss_tolerance_seconds) < 0:
        raise ConfigError("이동 확정 시간과 놓침 허용 시간은 0 이상이어야 합니다")
    if config.camera.frames_per_second <= 0:
        raise ConfigError("초당 프레임 수는 0보다 커야 합니다")
    ids = config.item_ids + config.markers.corners
    if len(set(ids)) != len(ids):
        raise ConfigError("마커 ID가 중복됩니다")
    if len({k.name for k in config.kinds}) != len(config.kinds):
        raise ConfigError("물품 종류 이름이 중복됩니다")
    if not config.kinds:
        raise ConfigError("물품 종류가 하나 이상 있어야 합니다")
    taken: dict[tuple[int, int], str] = {}
    for kind in config.kinds:
        if not 1 <= kind.floor <= shelf.floors:
            raise ConfigError(f"{kind.name}의 층은 1~{shelf.floors}이어야 합니다")
        if kind.slots is not None and (
            not kind.slots or not set(kind.slots) <= set(range(1, shelf.slots + 1))
        ):
            raise ConfigError(f"{kind.name}의 slots는 1~{shelf.slots} 중에서 골라야 합니다")
        for slot in config.home_slots(kind):
            other = taken.setdefault((kind.floor, slot), kind.name)
            if other != kind.name:
                raise ConfigError(f"{kind.floor}층 {slot}번 칸이 {other}과(와) {kind.name}에 함께 지정됐습니다. "
                                  "한 층에 여러 종류를 두려면 slots로 나누세요")
    if config.method == "shape":
        if len({k.label for k in config.kinds}) != len(config.kinds):
            raise ConfigError("물품 종류의 label이 중복됩니다")
        if config.shape.input_size < 32 or config.shape.input_size % 32:
            raise ConfigError("input_size는 32의 배수여야 합니다")
        if not (0 < config.shape.confidence < 1 and 0 < config.shape.overlap < 1):
            raise ConfigError("confidence와 overlap은 0과 1 사이여야 합니다")
