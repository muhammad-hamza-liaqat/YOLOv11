from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.models.schemas import ZoneConfig


@dataclass
class Settings:
    model_path: str = "yolo11n.pt"
    tracker: str = "botsort.yaml"
    confidence: float = 0.5
    iou: float = 0.45
    device: str = ""
    product_class_ids: list[int] = field(default_factory=lambda: [0])
    detect_mode: str = "yolo"  # yolo | color
    miss_tolerance_frames: int = 30
    packing_confirm_frames: int = 10
    zones_config_path: str = "config/zones.json"
    alerts_log_path: str = "alerts.log"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            model_path=os.getenv("MODEL_PATH", "yolo11n.pt"),
            tracker=os.getenv("TRACKER", "botsort.yaml"),
            confidence=float(os.getenv("CONFIDENCE", "0.5")),
            iou=float(os.getenv("IOU", "0.45")),
            device=os.getenv("DEVICE", ""),
            product_class_ids=[
                int(x.strip())
                for x in os.getenv("PRODUCT_CLASS_IDS", "0").split(",")
                if x.strip()
            ],
            detect_mode=os.getenv("DETECT_MODE", "yolo"),
            miss_tolerance_frames=int(os.getenv("MISS_TOLERANCE_FRAMES", "30")),
            packing_confirm_frames=int(os.getenv("PACKING_CONFIRM_FRAMES", "10")),
            zones_config_path=os.getenv("ZONES_CONFIG_PATH", "config/zones.json"),
            alerts_log_path=os.getenv("ALERTS_LOG_PATH", "alerts.log"),
            api_host=os.getenv("API_HOST", "0.0.0.0"),
            api_port=int(os.getenv("API_PORT", "8000")),
        )


def load_zones(path: str | Path) -> list[ZoneConfig]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Zone config not found at {config_path}. "
            "Copy config/zones.example.json to config/zones.json and adjust coordinates."
        )

    with config_path.open(encoding="utf-8") as f:
        raw: list[dict[str, Any]] = json.load(f)

    return [ZoneConfig.model_validate(item) for item in raw]
