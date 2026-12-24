"""마우스로 물품을 옮기는 조작 창."""

import time
from pathlib import Path

import cv2

from ..config import Config
from .screen import SCALE, SIZE, VIEW, Screen, buttons
from .session import Session
from .video import Video

TITLE = "shared-shelf simulator"
FPS = 20


class Controller:
    """창과 상관없는 조작 처리. 좌표는 화면(1600x900) 기준이다."""

    def __init__(self, session: Session, clock=time.time):
        self.session, self._clock = session, clock
        self._held: tuple[int, float, float] | None = None

    def press(self, x: int, y: int) -> None:
        for button in buttons():
            left, top, right, bottom = button.box
            if left <= x <= right and top <= y <= bottom:
                return self.key(button.key)
        scene = self.session.scene
        if x < VIEW[0] and y < VIEW[1] and scene.hand is None:
            marker_id = scene.at(x / SCALE, y / SCALE)
            if marker_id is not None:
                mx, my = scene.marker_of(marker_id)
                self._held = marker_id, mx - x / SCALE, my - y / SCALE
                scene.raise_item(marker_id)

    def drag(self, x: int, y: int) -> None:
        scene = self.session.scene
        if scene.hand is not None and x < VIEW[0] and y < VIEW[1]:
            scene.hand = (x / SCALE, y / SCALE)
        if self._held:
            marker_id, dx, dy = self._held
            scene.move_marker_to(marker_id, x / SCALE + dx, y / SCALE + dy)

    def release(self) -> None:
        self._held = None

    def key(self, key: str) -> None:
        session, scene, now = self.session, self.session.scene, self._clock()
        if key == "1":
            scene.hand = (960.0, 485.0) if scene.hand is None else None
        elif key == "2":
            scene.corner_covered = not scene.corner_covered
            session.note(now, "모서리 마커 " + ("가림" if scene.corner_covered else "가림 해제"))
        elif key == "3":
            scene.connected = not scene.connected
            session.note(now, "카메라 " + ("연결" if scene.connected else "끊김"))
        elif key == "4":
            session.power_off(now) if session.powered else session.power_on(now)
        elif key == "5":
            scene.reset()
            session.note(now, "모든 물품을 제자리로 옮김")


def open_window(config: Config, video_path: Path | None = None) -> None:
    session = Session(config, config.simulator_database)
    screen, controller = Screen(session), Controller(session)
    video = Video(video_path, FPS, SIZE) if video_path else None

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            controller.press(x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            controller.drag(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            controller.release()

    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TITLE, *SIZE)
    cv2.setMouseCallback(TITLE, on_mouse)
    session.power_on(time.time())
    started, written, judged = time.monotonic(), 0, 0.0
    try:
        while True:
            now = time.monotonic()
            if now - judged >= 1 / config.camera.frames_per_second:
                session.step(time.time())
                judged = now
            frame = screen.draw()
            cv2.imshow(TITLE, frame)
            if video:  # 그리는 속도와 상관없이 실제 시간에 맞춰 저장한다
                while written < (now - started) * FPS:
                    video.write(frame)
                    written += 1
            pressed = cv2.waitKey(15) & 0xFF
            if pressed in (ord("q"), 27) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                return
            if chr(pressed) in "12345":
                controller.key(chr(pressed))
    finally:
        session.power_off(time.time())
        if video:
            video.close()
        cv2.destroyAllWindows()
