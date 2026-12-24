"""라벨을 붙인 사진을 촬영 회차 단위로 학습·검증·시험으로 나눈다.

    python training/prepare_dataset.py --source dataset/labeled --output dataset/yolo

source에는 images/와 labels/(YOLO 형식 .txt)가 있고 파일 이름은 "회차_번호.jpg"다.
클래스 번호는 config.toml의 [shape] labels 순서(0부터)다.
이어진 사진이 학습과 시험에 함께 들어가면 정확도가 부풀려지므로 회차를 쪼개지 않는다.
--extra로 넣는 공개 데이터는 학습에만 쓴다. 검증과 시험은 실제 선반 사진으로만 한다.
"""

import argparse
import random
import shutil
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

IMAGES = {".jpg", ".jpeg", ".png"}


def read_labels(config: Path) -> list[str]:
    return tomllib.loads(config.read_text("utf-8"))["shape"]["labels"]


def find_pairs(source: Path, classes: int) -> list[tuple[Path, Path]]:
    pairs = []
    for image in sorted((source / "images").iterdir()):
        if image.suffix.lower() not in IMAGES:
            continue
        label = source / "labels" / f"{image.stem}.txt"
        if not label.exists():
            # 빈 선반은 빈 .txt를 둔다. 라벨을 빠뜨린 사진과 구분하기 위해서다.
            raise ValueError(f"라벨 파일이 없습니다: {label}")
        check_label(label, classes)
        pairs.append((image, label))
    if not pairs:
        raise ValueError(f"사진이 없습니다: {source / 'images'}")
    return pairs


def check_label(path: Path, classes: int) -> list[int]:
    found = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            first, *box = line.split()
            index, box = int(first), [float(v) for v in box]
        except ValueError:
            raise ValueError(f"{path}:{number} 숫자가 아닌 값이 있습니다") from None
        if not 0 <= index < classes or len(box) != 4 or not all(0 <= v <= 1 for v in box):
            raise ValueError(f"{path}:{number} 클래스 번호나 좌표가 맞지 않습니다: {line}")
        found.append(index)
    return found


def split_sessions(pairs, seed: int = 0) -> dict[str, list]:
    """회차를 섞어 시험 약 10%, 검증 약 20%를 채우고 나머지를 학습에 쓴다."""
    sessions = defaultdict(list)
    for image, label in pairs:
        sessions[image.stem.rsplit("_", 1)[0]].append((image, label))
    if len(sessions) < 3:
        raise ValueError(f"촬영 회차가 {len(sessions)}개뿐입니다. 학습·검증·시험에 나누려면 3개 이상 필요합니다")
    names = sorted(sessions)
    random.Random(seed).shuffle(names)
    result = {"test": [], "val": [], "train": []}
    for i, name in enumerate(names):
        remaining = len(names) - i
        if not result["test"] or (len(result["test"]) < 0.1 * len(pairs) and remaining > 2):
            part = "test"
        elif not result["val"] or (len(result["val"]) < 0.2 * len(pairs) and remaining > 1):
            part = "val"
        else:
            part = "train"
        result[part] += sessions[name]
    return result


def prepare(source: Path, output: Path, labels: list[str], extra: Path | None = None, seed: int = 0) -> dict[str, list]:
    if output.exists():
        raise ValueError(f"이미 있는 폴더입니다. 지우거나 다른 이름을 쓰세요: {output}")
    parts = split_sessions(find_pairs(source, len(labels)), seed)
    if extra:
        parts["train"] += find_pairs(extra, len(labels))
    for part, pairs in parts.items():
        names = Counter(image.stem for image, _ in pairs)
        repeated = [name for name, count in names.items() if count > 1]
        if repeated:
            raise ValueError(f"파일 이름이 겹칩니다: {repeated[:5]}")
        for folder in ("images", "labels"):
            (output / folder / part).mkdir(parents=True)
        for image, label in pairs:
            shutil.copy(image, output / "images" / part)
            shutil.copy(label, output / "labels" / part)
    lines = ["train: images/train", "val: images/val", "test: images/test", "names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(labels)]
    (output / "data.yaml").write_text("\n".join(lines) + "\n", "utf-8")
    return parts


def main() -> int:
    parser = argparse.ArgumentParser(description="학습 데이터를 회차 단위로 나눈다")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--extra", type=Path, help="학습에만 더할 공개 데이터(같은 폴더 구조)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        labels = read_labels(args.config)
        parts = prepare(args.source, args.output, labels, args.extra, args.seed)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    for part in ("train", "val", "test"):
        counts = Counter(c for _, label in parts[part] for c in check_label(label, len(labels)))
        print(f"{part}: 사진 {len(parts[part])}장, "
              + ", ".join(f"{name} {counts[i]}" for i, name in enumerate(labels)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
