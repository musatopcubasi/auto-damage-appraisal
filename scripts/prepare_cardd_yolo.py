"""Convert CarDD_COCO annotations to Ultralytics YOLO segmentation format."""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
COCO_ROOT = PROJECT_ROOT / "CarDD_release" / "CarDD_COCO"
OUT_ROOT = PROJECT_ROOT / "datasets" / "cardd_yolo"

SPLITS = {
    "train": ("train2017", "instances_train2017.json"),
    "val": ("val2017", "instances_val2017.json"),
    "test": ("test2017", "instances_test2017.json"),
}


def link_or_copy(src: Path, dst: Path) -> None:
    """Create a hardlink to save disk space, falling back to file copy."""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_split(split_name: str, img_folder: str, ann_file: str) -> dict[int, str]:
    ann_path = COCO_ROOT / "annotations" / ann_file
    src_img_dir = COCO_ROOT / img_folder
    dst_img_dir = OUT_ROOT / "images" / split_name
    dst_lbl_dir = OUT_ROOT / "labels" / split_name

    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    # Map COCO category IDs (1..6) to contiguous 0-based YOLO class IDs (0..5).
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    cat_id_to_yolo = {c["id"]: idx for idx, c in enumerate(categories)}
    yolo_names = {idx: c["name"] for idx, c in enumerate(categories)}

    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    num_images = 0
    num_polygons = 0

    for img_info in coco["images"]:
        img_id = img_info["id"]
        file_name = img_info["file_name"]
        width = float(img_info["width"])
        height = float(img_info["height"])

        src_img = src_img_dir / file_name
        if not src_img.exists():
            raise FileNotFoundError(f"Missing image: {src_img}")

        dst_img = dst_img_dir / file_name
        link_or_copy(src_img, dst_img)

        lines: list[str] = []
        for ann in anns_by_image.get(img_id, []):
            cls_id = cat_id_to_yolo[ann["category_id"]]
            for poly in ann.get("segmentation", []):
                if len(poly) < 6 or len(poly) % 2 != 0:
                    continue
                coords: list[str] = []
                for i in range(0, len(poly), 2):
                    x = min(max(poly[i] / width, 0.0), 1.0)
                    y = min(max(poly[i + 1] / height, 0.0), 1.0)
                    coords.append(f"{x:.6f}")
                    coords.append(f"{y:.6f}")
                lines.append(f"{cls_id} " + " ".join(coords))
                num_polygons += 1

        lbl_path = dst_lbl_dir / f"{Path(file_name).stem}.txt"
        lbl_path.write_text("\n".join(lines), encoding="utf-8")
        num_images += 1

    print(f"[{split_name}] images: {num_images}, polygons: {num_polygons}")
    return yolo_names


def write_yaml(yolo_names: dict[int, str]) -> Path:
    yaml_path = OUT_ROOT / "cardd.yaml"
    posix_root = OUT_ROOT.as_posix()
    lines = [
        f"path: {posix_root}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for idx, name in sorted(yolo_names.items()):
        lines.append(f"  {idx}: {name}")
    lines.append("")
    yaml_path.write_text("\n".join(lines), encoding="utf-8")
    return yaml_path


def main() -> None:
    yolo_names: dict[int, str] = {}
    for split_name, (img_folder, ann_file) in SPLITS.items():
        yolo_names = convert_split(split_name, img_folder, ann_file)
    yaml_path = write_yaml(yolo_names)
    print(f"Dataset YAML written to: {yaml_path}")


if __name__ == "__main__":
    main()
