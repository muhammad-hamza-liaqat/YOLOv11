from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EventType(str, Enum):
    PRODUCT_DETECTED = "product_detected"
    PRODUCT_COUNTED = "product_counted"
    PRODUCT_PACKED = "product_packed"
    PRODUCT_MISSING = "product_missing"
    HEARTBEAT = "heartbeat"


class DetectionEvent(BaseModel):
    """Structured event sent from the local edge PC to Rudder cloud."""

    event_id: str
    event_type: EventType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    line_id: str
    camera_id: str
    machine_id: str

    track_id: int | None = None
    product_status: str | None = None
    zone: str | None = None
    message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    snapshot_path: str | None = None

    def to_api_payload(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "line_id": self.line_id,
            "camera_id": self.camera_id,
            "machine_id": self.machine_id,
            "track_id": self.track_id,
            "product_status": self.product_status,
            "zone": self.zone,
            "message": self.message,
            "metadata": self.metadata,
            "snapshot_path": self.snapshot_path,
        }


class CameraConfig(BaseModel):
    camera_id: str
    machine_id: str
    source: str
    zones_config: str
    enabled: bool = True


class LineConfig(BaseModel):
    line_id: str
    line_name: str
    cameras: list[CameraConfig]
