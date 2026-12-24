import cv2
import numpy as np
import pytest

from shared_shelf.recognition import Recognizer

CENTERS = {40: (648, 310), 41: (1271, 310), 42: (658, 982), 43: (1261, 982), 12: (741, 271)}


def hide(image, marker_id):
    x, y = CENTERS[marker_id]
    image = image.copy()
    image[y - 25:y + 25, x - 25:x + 25] = 128
    return image


def test_가상_이미지의_마커_20개와_층_칸이_정답과_같다(test_config, shelf_image, expected_positions):
    result = Recognizer(test_config).recognize(shelf_image)
    assert set(result.outlines) == set(range(16)) | {40, 41, 42, 43}
    assert result.positions == expected_positions


@pytest.mark.parametrize("corner", [40, 41, 42, 43])
def test_모서리_마커가_하나라도_없으면_판정할_수_없다(test_config, shelf_image, corner):
    result = Recognizer(test_config).recognize(hide(shelf_image, corner))
    assert result.positions is None
    assert result.missing_corners == (corner,)


def test_물품_마커가_가려지면_그_물품만_빠진다(test_config, shelf_image, expected_positions):
    result = Recognizer(test_config).recognize(hide(shelf_image, 12))
    del expected_positions[12]
    assert result.positions == expected_positions


def test_카메라가_조금_움직여도_칸이_같다(test_config, shelf_image, expected_positions):
    h, w = shelf_image.shape[:2]
    source = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    target = np.float32([[60, 30], [w - 20, 0], [20, h - 10], [w - 50, h - 40]])
    moved = cv2.warpPerspective(shelf_image, cv2.getPerspectiveTransform(source, target), (w, h))
    assert Recognizer(test_config).recognize(moved).positions == expected_positions


def test_빈_화면은_판정할_수_없다(test_config):
    assert Recognizer(test_config).recognize(np.zeros((480, 640, 3), np.uint8)).positions is None


@pytest.mark.parametrize("u,v,expected", [
    (0.1, -0.6, (4, 1)), (0.9, -0.01, (4, 4)), (0.3, 0.1, (3, 2)),
    (0.6, 0.5, (2, 3)), (0.6, 0.9, (1, 3)), (1.01, 1.01, (1, 4)),
    (-0.2, 0.5, None), (1.2, 0.5, None), (0.5, 1.2, None),
])
def test_선반_좌표를_층과_칸으로_바꾼다(test_config, u, v, expected):
    assert Recognizer(test_config).locate(u, v) == expected
