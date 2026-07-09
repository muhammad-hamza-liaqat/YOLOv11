from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ZoneType(str, Enum):
    ENTRY = "entry"
    CONVEYOR = "conveyor"
    PACKING = "packing"


class ProductStatus(str, Enum):
    DETECTED = "detected"
    ON_CONVEYOR = "on_conveyor"
    AT_PACKING = "at_packing"
    PACKED = "packed"
    MISSING = "missing"


class ZoneConfig(BaseModel):
    name: str
    type: ZoneType
    polygon: list[list[int]] = Field(
        ...,
        description="Polygon vertices as [[x, y], ...] in image coordinates.",
    )


class ProductState(BaseModel):
    track_id: int
    status: ProductStatus = ProductStatus.DETECTED
    first_seen_at: datetime
    last_seen_at: datetime
    frames_seen: int = 1
    frames_missing: int = 0
    frames_in_packing: int = 0
    last_zone: str | None = None
    last_position: tuple[float, float] | None = None
    packed_at: datetime | None = None
    missing_at: datetime | None = None

    def to_summary(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "status": self.status.value,
            "first_seen_at": self.first_seen_at.isoformat(),
            "last_seen_at": self.last_seen_at.isoformat(),
            "frames_seen": self.frames_seen,
            "last_zone": self.last_zone,
            "packed_at": self.packed_at.isoformat() if self.packed_at else None,
            "missing_at": self.missing_at.isoformat() if self.missing_at else None,
        }


class Alert(BaseModel):
    alert_id: str
    track_id: int
    alert_type: str
    message: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "track_id": self.track_id,
            "alert_type": self.alert_type,
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }
