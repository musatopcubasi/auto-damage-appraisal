"""Train YOLO11m-seg on the CarDD vehicle damage segmentation dataset."""

from __future__ import annotations

from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_ROOT / "datasets" / "cardd_yolo" / "cardd.yaml"
RUNS_DIR = PROJECT_ROOT / "runs" / "damage_seg"


def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"{DATA_YAML} not found. Run scripts/prepare_cardd_yolo.py first."
        )

    model = YOLO("yolo11m-seg.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=100,
        patience=20,
        imgsz=800,
        batch=8,
        device=0,
        workers=4,
        copy_paste=0.1,
        close_mosaic=10,
        mask_ratio=2,
        overlap_mask=True,
        amp=True,
        project=str(RUNS_DIR),
        name="yolo11m_seg_800",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
