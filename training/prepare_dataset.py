"""라벨을 붙인 사진을 촬영 회차 단위로 학습·검증·시험으로 나눈다.

    python training/prepare_dataset.py --source dataset/labeled --output dataset/yolo

source에는 images/와 labels/(YOLO 형식 .txt)가 있고 파일 이름은 "회차_번호.jpg"다.
클래스 번호는 config.toml의 [shape] labels 순서(0부터)다.
이어진 사진이 학습과 시험에 함께 들어가면 정확도가 부풀려지므로 회차를 쪼개지 않는다.
--extra로 넣는 공개 데이터는 학습에만 쓴다. 검증과 시험은 실제 선반 사진으로만 한다.

직접 찍은 사진이 아직 없으면 공개 데이터만으로 나눠 임시 모델을 만든다.

    python training/prepare_dataset.py --public dataset/public --output dataset/yolo

사진을 늘려 다시 학습할 때는 --keep에 지난번 결과 폴더를 넣는다. 지난번 사진의 자리(학습·검증·시험)를
그대로 두어야 이전 모델과 새 모델을 같은 시험 사진으로 비교할 수 있다.

이때도 이름이 같은 묶음("묶음_번호.jpg")은 쪼개지 않는다. 시험 점수는 실제 선반의 정확도가 아니다.
"""

import argparse
import io
import random
import shutil
import sys
import zipfile
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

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


def read_parts(folder: Path) -> dict[str, str]:
    """지난번 결과 폴더에서 묶음마다 들어간 자리를 읽는다."""
    found = {path.stem.rsplit("_", 1)[0]: path.parent.name for path in folder.glob("labels/*/*.txt")}
    if not found:
        raise ValueError(f"지난번 결과가 없는 폴더입니다: {folder}")
    return found


def split_public(pairs, classes: int, seed: int = 0, keep: dict[str, str] | None = None) -> dict[str, list]:
    """묶음을 지키면서 품목과 출처의 비율이 학습 70%, 검증 20%, 시험 10%에 가깝게 나눈다."""
    groups, features = defaultdict(list), defaultdict(Counter)
    for image, label in pairs:
        name = image.stem.rsplit("_", 1)[0]
        groups[name].append((image, label))
        found = set(check_label(label, classes)) or {"물품 없음"}
        features[name].update(["사진", f"출처 {name.split('-')[0]}", *found])
    if len(groups) < 3:
        raise ValueError(f"사진 묶음이 {len(groups)}개뿐입니다. 학습·검증·시험에 나누려면 3개 이상 필요합니다")
    total = sum(features.values(), Counter())
    share = {"train": 0.7, "val": 0.2, "test": 0.1}
    filled = {part: Counter() for part in share}
    result = {"test": [], "val": [], "train": []}
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    keep = keep or {}
    # 지난번에 자리가 정해진 묶음을 먼저 넣고, 나머지는 큰 묶음부터 자리를 정한다.
    for name in sorted(names, key=lambda n: (n not in keep, -len(groups[n]))):
        def cost(part):
            """이 묶음을 part에 넣었을 때 목표 비율에서 벗어나는 정도의 변화."""
            return sum(((filled[part][f] + n) / total[f] - share[part]) ** 2 / share[part]
                       - (filled[part][f] / total[f] - share[part]) ** 2 / share[part]
                       for f, n in features[name].items())
        part = keep.get(name) or min(share, key=cost)
        result[part] += groups[name]
        filled[part].update(features[name])
    empty = [part for part, items in result.items() if not items]
    if empty:
        raise ValueError(f"사진 묶음이 너무 적어 {', '.join(empty)}에 넣을 사진이 없습니다")
    return result


def prepare(source: Path, output: Path, labels: list[str], extra: Path | None = None, seed: int = 0,
            public: bool = False, keep: Path | None = None) -> dict[str, list]:
    """public이면 source는 공개 데이터뿐이고, 검증과 시험에도 그 데이터를 쓴다."""
    if output.exists():
        raise ValueError(f"이미 있는 폴더입니다. 지우거나 다른 이름을 쓰세요: {output}")
    pairs = find_pairs(source, len(labels))
    if public:
        parts = split_public(pairs, len(labels), seed, read_parts(keep) if keep else None)
    else:
        parts = split_sessions(pairs, seed)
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


def zip_parts(folder: Path, limit: int = 6_000_000, side: int = 960) -> list[Path]:
    """Drive에 올릴 yolo_1of3.zip 꼴의 파일로 나눈다. 사진은 학습 크기로 줄이고 원본은 그대로 둔다."""
    files = {"data.yaml": (folder / "data.yaml").read_bytes()}
    for path in sorted(folder.glob("labels/*/*.txt")):
        files[path.relative_to(folder).as_posix()] = path.read_bytes()
    for path in sorted(folder.glob("images/*/*")):
        with Image.open(path) as image:
            image.thumbnail((side, side))
            data = io.BytesIO()
            image.convert("RGB").save(data, "JPEG", quality=92)
        files[path.relative_to(folder).with_suffix(".jpg").as_posix()] = data.getvalue()
    parts, size = [{}], 0
    for name, data in files.items():
        if parts[-1] and size + len(data) > limit:
            parts.append({})
            size = 0
        parts[-1][name] = data
        size += len(data)
    for old in folder.parent.glob(f"{folder.name}_*of*.zip"):
        old.unlink()
    paths = []
    for number, part in enumerate(parts, 1):
        paths.append(folder.parent / f"{folder.name}_{number}of{len(parts)}.zip")
        with zipfile.ZipFile(paths[-1], "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in part.items():
                z.writestr(name, data)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="학습 데이터를 회차 단위로 나눈다")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="직접 찍어 라벨을 붙인 사진")
    source.add_argument("--public", type=Path, help="공개 데이터만으로 나눈다(임시 모델용)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--extra", type=Path, help="학습에만 더할 공개 데이터(같은 폴더 구조)")
    parser.add_argument("--keep", type=Path, help="사진의 자리를 그대로 둘 지난번 결과 폴더(--public과 함께)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--zip", action="store_true", help="Drive에 올릴 압축 파일도 만든다")
    args = parser.parse_args()
    if args.public and args.extra:
        parser.error("--extra는 --source와 함께 씁니다")
    if args.keep and not args.public:
        parser.error("--keep은 --public과 함께 씁니다")
    try:
        labels = read_labels(args.config)
        parts = prepare(args.source or args.public, args.output, labels, args.extra, args.seed,
                        public=bool(args.public), keep=args.keep)
        zips = zip_parts(args.output) if args.zip else []
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    for part in ("train", "val", "test"):
        counts = Counter(c for _, label in parts[part] for c in check_label(label, len(labels)))
        print(f"{part}: 사진 {len(parts[part])}장, "
              + ", ".join(f"{name} {counts[i]}" for i, name in enumerate(labels)))
    for path in zips:
        print(path)
    if args.public:
        print("공개 사진만으로 나눴습니다. 시험 점수를 실제 선반의 정확도(N1-01)로 쓰지 마세요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
