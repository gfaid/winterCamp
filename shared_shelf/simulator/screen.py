"""카메라 화면과 DB 상태를 한 장으로 그린다. 조작 창과 영상이 함께 쓴다."""

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..judge import EventType
from .session import Session

SIZE = (1600, 900)
VIEW = (1200, 675)
SCALE = VIEW[0] / 1920

BACK, PANEL, CARD, LINE = (24, 27, 33), (32, 36, 44), (43, 48, 58), (70, 77, 91)
TEXT, QUIET = (236, 239, 244), (158, 167, 182)
GREEN, BLUE, ORANGE, RED = (92, 200, 138), (96, 165, 250), (245, 166, 78), (240, 105, 105)
COLORS = {
    EventType.RENTED: BLUE, EventType.RETURNED: GREEN,
    EventType.MOVED: ORANGE, EventType.REGISTERED: QUIET,
}


def _load(bold: bool, size: int):
    names = ("malgunbd.ttf", "AppleSDGothicNeo.ttc", "NanumGothicBold.ttf", "NotoSansCJK-Bold.ttc") \
        if bold else ("malgun.ttf", "AppleSDGothicNeo.ttc", "NanumGothic.ttf", "NotoSansCJK-Regular.ttc")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("한글 글꼴을 찾을 수 없습니다(맑은 고딕, 나눔고딕 등)")


@dataclass
class Overlay:
    """시연 영상에만 나오는 설명."""

    title: str = ""
    caption: str = ""
    checks: list[tuple[str, bool | None]] = field(default_factory=list)  # None: 진행 전
    current: int = -1


@dataclass(frozen=True)
class Button:
    key: str
    label: str
    box: tuple[int, int, int, int]


def buttons() -> list[Button]:
    labels = [
        ("1", "손으로 가리기"), ("2", "모서리 마커 가리기"), ("3", "카메라 끊기"),
        ("4", "시스템 끄기/켜기"), ("5", "모두 제자리로"),
    ]
    return [
        Button(key, label, (1220, 330 + i * 52, 1580, 330 + i * 52 + 42))
        for i, (key, label) in enumerate(labels)
    ]


class Screen:
    def __init__(self, session: Session):
        self.session = session
        self.names = {m: k.name for k in session.config.kinds for m in k.marker_ids}
        self._fonts: dict = {}
        self._panel_key = None
        self._panel: Image.Image | None = None

    def draw(self, overlay: Overlay | None = None) -> np.ndarray:
        """OpenCV가 쓰는 BGR 화면을 돌려준다."""
        canvas = self._panels(overlay).copy()
        canvas.paste(self._view(overlay), (0, 0))
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

    # 카메라 화면 ----------------------------------------------------------

    def _view(self, overlay) -> Image.Image:
        session = self.session
        scene = session.scene
        if scene.connected:
            small = cv2.resize(scene.picture(), VIEW, interpolation=cv2.INTER_AREA)
            image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        else:
            image = Image.new("RGB", VIEW, (12, 13, 16))
        draw = ImageDraw.Draw(image)
        if session.powered and scene.connected:
            self._marks(draw)
        if not session.powered:
            self._banner(draw, "시스템 꺼짐", RED)
        elif not scene.connected:
            self._banner(draw, "카메라 연결 끊김: 판정 멈춤", RED)
        elif session.result.positions is None:
            self._banner(draw, "모서리 기준 마커가 안 보임: 판정 멈춤", ORANGE)
        by_kind = session.config.method == "shape"
        draw.rounded_rectangle((12, 12, 232 if by_kind else 142, 38), 6, fill=BACK)
        self._text(draw, (22, 25), "가상 카메라 · 모의 형태 탐지" if by_kind else "가상 카메라", 14, TEXT, anchor="lm")
        if overlay and overlay.title:
            self._explain(draw, overlay)
        return image

    def _explain(self, draw, overlay) -> None:
        """선반을 가리지 않도록 왼쪽 벽에 설명을 쓴다."""
        left, top, width = 12, 60, 366
        title = self._wrap(draw, overlay.title, 20, True, width - 32)
        caption = self._wrap(draw, overlay.caption, 16, False, width - 32)
        height = 28 + len(title) * 30 + len(caption) * 26
        draw.rounded_rectangle((left, top, left + width, top + height), 8, fill=BACK, outline=LINE)
        y = top + 28
        for text in title:
            self._text(draw, (left + 16, y), text, 20, TEXT, True, "lm")
            y += 30
        for text in caption:
            self._text(draw, (left + 16, y), text, 16, QUIET, anchor="lm")
            y += 26

    def _wrap(self, draw, text, size, bold, width) -> list[str]:
        lines = [""]
        for word in text.split():
            longer = f"{lines[-1]} {word}".strip()
            if lines[-1] and draw.textlength(longer, font=self._font(bold, size)) > width:
                lines.append(word)
            else:
                lines[-1] = longer
        return lines

    def _marks(self, draw) -> None:
        session = self.session
        pending = session.pending()
        outlines, by_kind = session.outlines(), session.config.method == "shape"
        for marker_id, outline in outlines.items():
            points = [tuple(p) for p in (outline * SCALE).tolist()]
            if marker_id not in self.names:
                color = QUIET
            elif session.snapshot.items[marker_id]["status"] == "예외":
                color = ORANGE
            elif by_kind or marker_id in (session.result.positions or {}):
                color = GREEN
            else:
                color = BLUE
            draw.polygon(points, outline=color, width=2)
        for marker_id, (kind, elapsed, needed) in pending.items():
            if kind is EventType.RENTED:
                item = session.snapshot.items[marker_id]
                if item["floor"] is None:
                    continue
                x, y = session.scene.slot_centers[item["floor"], item["seen_slot"]]
            elif by_kind and marker_id in outlines:  # 번호는 배정한 것이라 가상 물품의 번호와 다를 수 있다
                x, y = outlines[marker_id].mean(axis=0)
            else:
                x, y = session.scene.marker_of(marker_id)
            self._timer(draw, x * SCALE, y * SCALE - 30, marker_id, kind, elapsed, needed)

    def _timer(self, draw, x, y, marker_id, kind, elapsed, needed) -> None:
        color = COLORS[kind]
        # 칸 사이가 89픽셀이므로 나란히 있어도 겹치지 않는 폭으로 그린다.
        small = kind is EventType.REGISTERED
        w, h = (30, 9) if small else (43, 20)
        draw.rounded_rectangle((x - w, y - h, x + w, y + h), 5, fill=BACK, outline=color)
        if not small:
            text = f"#{marker_id} {kind.value} {min(elapsed, needed):.1f}초"
            self._text(draw, (x, y - 6), text, 12, TEXT, True, "mm")
        left, right = x - w + 6, x + w - 6
        bar = y if small else y + 11
        draw.rectangle((left, bar - 3, right, bar + 3), fill=LINE)
        done = left + (right - left) * min(elapsed / needed, 1)
        if done > left:
            draw.rectangle((left, bar - 3, done, bar + 3), fill=color)

    def _banner(self, draw, text, color) -> None:
        x = VIEW[0] / 2
        draw.rounded_rectangle((x - 250, 16, x + 250, 60), 8, fill=BACK, outline=color, width=2)
        self._text(draw, (x, 38), text, 19, color, True, "mm")

    # DB 상태 --------------------------------------------------------------

    def _panels(self, overlay) -> Image.Image:
        session = self.session
        checks = tuple(overlay.checks) if overlay else None
        key = (
            id(session.snapshot), len(session.events), session.events[-1] if session.events else None,
            checks, overlay.current if overlay else None, session.powered, session.scene.connected,
            session.scene.hand is None, session.scene.corner_covered,
        )
        if key != self._panel_key:
            image = Image.new("RGB", SIZE, BACK)
            draw = ImageDraw.Draw(image)
            draw.rectangle((VIEW[0], 0, SIZE[0], VIEW[1]), fill=PANEL)
            draw.line((VIEW[0], 0, VIEW[0], VIEW[1]), fill=LINE)
            draw.line((0, VIEW[1], SIZE[0], VIEW[1]), fill=LINE)
            self._inventory(draw)
            self._checks(draw, overlay) if overlay else self._controls(draw)
            self._arrays(draw)
            self._events(draw)
            self._panel, self._panel_key = image, key
        return self._panel

    def _inventory(self, draw) -> None:
        timing = self.session.config.timing
        self._text(draw, (1220, 28), "DB 재고", 20, TEXT, True, "lm")
        self._text(draw, (1580, 28), f"기준 시간 {timing.rent_seconds:g}초", 14, QUIET, anchor="rm")
        columns = (1410, 1465, 1520, 1575)
        for x, name in zip(columns, ("전체", "보관", "대여", "예외")):
            self._text(draw, (x, 62), name, 14, QUIET, anchor="rm")
        for i, row in enumerate(self.session.snapshot.inventory):
            y = 94 + i * 40
            draw.rounded_rectangle((1212, y - 17, 1588, y + 17), 6, fill=CARD)
            self._text(draw, (1224, y), row["kind"], 16, TEXT, anchor="lm")
            values = (row["total"], row["stored"], row["rented"], row["misplaced"])
            for x, value, color in zip(columns, values, (QUIET, GREEN, BLUE, ORANGE)):
                self._text(draw, (x - 6, y), str(value), 17, color if value else QUIET, bool(value), "rm")

    def _controls(self, draw) -> None:
        session = self.session
        scene = session.scene
        self._text(draw, (1220, 268), "조작", 20, TEXT, True, "lm")
        self._text(draw, (1220, 298), "물품을 끌어 옮기세요. 선반 밖에 두면 대여", 14, QUIET, anchor="lm")
        active = {"1": scene.hand is not None, "2": scene.corner_covered,
                  "3": not scene.connected, "4": not session.powered}
        for button in buttons():
            on = active.get(button.key, False)
            draw.rounded_rectangle(button.box, 7, fill=RED if on else CARD, outline=LINE)
            left, top, _, bottom = button.box
            color = BACK if on else TEXT
            self._text(draw, (left + 16, (top + bottom) / 2), f"{button.key}   {button.label}", 16, color,
                       on, "lm")
        self._text(draw, (1220, 610), "숫자 키로도 됩니다. 창을 닫으면 끝납니다.", 13, QUIET, anchor="lm")

    def _checks(self, draw, overlay) -> None:
        self._text(draw, (1220, 268), "검증 시나리오", 20, TEXT, True, "lm")
        done = sum(ok is True for _, ok in overlay.checks)
        self._text(draw, (1580, 268), f"통과 {done}/{len(overlay.checks)}", 15,
                   GREEN if done else QUIET, True, "rm")
        for i, (name, ok) in enumerate(overlay.checks):
            y = 304 + i * 35
            if i == overlay.current:
                draw.rounded_rectangle((1212, y - 15, 1588, y + 15), 6, fill=CARD, outline=LINE)
            state, color = {True: ("통과", GREEN), False: ("실패", RED), None: (
                "진행 중" if i == overlay.current else "대기", ORANGE if i == overlay.current else QUIET)}[ok]
            self._text(draw, (1222, y), f"{i + 1}. {name}", 14, TEXT if ok is not None or
                       i == overlay.current else QUIET, anchor="lm")
            self._text(draw, (1580, y), state, 14, color, True, "rm")

    def _arrays(self, draw) -> None:
        snapshot, config = self.session.snapshot, self.session.config
        self._text(draw, (20, 694), "DB 배열과 연결 리스트", 16, TEXT, True, "lm")
        self._text(draw, (850, 694), "왼쪽 숫자: 노드 번호  ·  → 숫자: DB의 next_id  ·  !: 예외 물품", 12, QUIET,
                   anchor="rm")
        for row, floor in enumerate(range(config.shelf.floors, 0, -1)):
            y = 725 + row * 35
            self._text(draw, (20, y), f"[{floor}] {floor}층 {config.floor_name(floor)}", 14, QUIET, anchor="lm")
            for i, node in enumerate(snapshot.floors.get(floor, [])):
                x = 170 + i * 176
                if node["is_exception"]:
                    text, color = f"! {self._name(node['exception_marker_id'])}", ORANGE
                elif node["marker_id"] is None:
                    text, color = "빈 노드", LINE
                else:
                    text, color = self._name(node["marker_id"]), GREEN
                self._node(draw, x, y, 154, text, color, node)
        last = config.shelf.floors + 1
        y = 725 + config.shelf.floors * 35
        self._text(draw, (20, y), f"[{last}] 예외 배열 {len(snapshot.exceptions)}개", 14, ORANGE, True, "lm")
        if not snapshot.exceptions:
            self._text(draw, (170, y), "비어 있음", 14, QUIET, anchor="lm")
        for i, node in enumerate(snapshot.exceptions[:3]):
            extra = " 초과" if node["is_overflow"] else ""
            text = f"{self._name(node['marker_id'])} · {node['floor']}층에 있음{extra}"
            self._node(draw, 170 + i * 236, y, 214, text, ORANGE, node)

    def _node(self, draw, x, y, width, text, color, node) -> None:
        """노드 번호와 next_id는 DB에 저장된 값을 그대로 쓴다. 빈 노드에도 표시한다."""
        following = node["next_id"]
        draw.rounded_rectangle((x, y - 13, x + width, y + 13), 5, fill=CARD, outline=color)
        self._text(draw, (x + 7, y), str(node["id"]), 12, QUIET, True, "lm")
        self._text(draw, (x + width / 2 - 3, y), text, 12, QUIET if color == LINE else TEXT, anchor="mm")
        self._text(draw, (x + width - 6, y), "끝" if following is None else f"→{following}", 12,
                   QUIET if following is None else BLUE, True, "rm")
        if following is not None:
            end = x + width + 21
            draw.line((x + width, y, end - 5, y), fill=QUIET, width=2)
            draw.polygon([(end, y), (end - 7, y - 4), (end - 7, y + 4)], fill=QUIET)

    def _events(self, draw) -> None:
        self._text(draw, (900, 694), "판정 기록", 16, TEXT, True, "lm")
        draw.line((880, 684, 880, 890), fill=LINE)
        lines = []
        registered = 0
        for now, text, event in self.session.events:
            if event and event.type is EventType.REGISTERED:
                registered += 1
                if registered > 1 and lines and lines[-1][3] == "register":
                    lines[-1] = (lines[-1][0], f"물품 {registered}개 최초 확인", QUIET, "register")
                    continue
                lines.append((now, "물품 1개 최초 확인", QUIET, "register"))
            elif event:
                registered = 0
                place = " → {}층 {}번 칸".format(*event.position) if event.position else ""
                at = time.strftime("%H:%M:%S", time.localtime(event.at))
                guess = "(추정)" if event.estimated else ""
                lines.append((now, f"{text}  {self._name(event.marker_id)}{place}  · 기록 시각 {at}{guess}",
                              COLORS[event.type], "event"))
            else:
                registered = 0
                lines.append((now, text, QUIET, "note"))
        for i, (now, text, color, _) in enumerate(lines[-6:]):
            y = 724 + i * 29
            self._text(draw, (900, y), time.strftime("%H:%M:%S", time.localtime(now)), 13, QUIET, anchor="lm")
            draw.ellipse((972, y - 4, 980, y + 4), fill=color)
            self._text(draw, (992, y), text, 14, TEXT, anchor="lm")

    def _name(self, marker_id: int) -> str:
        return f"{self.names[marker_id]}#{marker_id}"

    def _text(self, draw, at, text, size, color, bold=False, anchor="la") -> None:
        draw.text(at, text, font=self._font(bold, size), fill=color, anchor=anchor)

    def _font(self, bold, size):
        if (bold, size) not in self._fonts:
            self._fonts[bold, size] = _load(bold, size)
        return self._fonts[bold, size]
