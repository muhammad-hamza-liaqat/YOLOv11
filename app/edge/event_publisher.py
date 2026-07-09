from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from app.integrations.rudder_client import RudderClient
from app.models.events import DetectionEvent, EventType
from app.models.schemas import ProductState, ProductStatus


class EventPublisher:
    """Converts local detection/alert results into Rudder cloud events."""

    def __init__(
        self,
        *,
        line_id: str,
        camera_id: str,
        machine_id: str,
        rudder_client: RudderClient | None = None,
        snapshot_dir: str = "output/snapshots",
        save_snapshots: bool = True,
    ) -> None:
        self.line_id = line_id
        self.camera_id = camera_id
        self.machine_id = machine_id
        self.rudder_client = rudder_client
        self.save_snapshots = save_snapshots
        self.snapshot_dir = Path(snapshot_dir) / camera_id
        if save_snapshots:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)

    def publish_product_change(
        self,
        product: ProductState,
        frame: np.ndarray | None = None,
    ) -> DetectionEvent | None:
        if product.status == ProductStatus.MISSING:
            event_type = EventType.PRODUCT_MISSING
            message = f"Product #{product.track_id} disappeared before packing"
        elif product.status == ProductStatus.PACKED:
            event_type = EventType.PRODUCT_PACKED
            message = f"Product #{product.track_id} confirmed packed"
        elif product.status == ProductStatus.DETECTED:
            event_type = EventType.PRODUCT_DETECTED
            message = f"Product #{product.track_id} detected"
        else:
            return None

        snapshot_path = None
        if frame is not None and self.save_snapshots and event_type in {
            EventType.PRODUCT_MISSING,
            EventType.PRODUCT_PACKED,
        }:
            snapshot_path = self._save_snapshot(frame, product.track_id, event_type.value)

        event = DetectionEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            timestamp=datetime.now(timezone.utc),
            line_id=self.line_id,
            camera_id=self.camera_id,
            machine_id=self.machine_id,
            track_id=product.track_id,
            product_status=product.status.value,
            zone=product.last_zone,
            message=message,
            metadata=product.to_summary(),
            snapshot_path=snapshot_path,
        )

        if self.rudder_client:
            self.rudder_client.send_event(event)
        return event

    def publish_heartbeat(self, *, active_tracks: int, summary: dict[str, int]) -> DetectionEvent:
        event = DetectionEvent(
            event_id=str(uuid.uuid4()),
            event_type=EventType.HEARTBEAT,
            timestamp=datetime.now(timezone.utc),
            line_id=self.line_id,
            camera_id=self.camera_id,
            machine_id=self.machine_id,
            metadata={"active_tracks": active_tracks, "summary": summary},
        )
        if self.rudder_client:
            self.rudder_client.send_event(event)
        return event

    def _save_snapshot(self, frame: np.ndarray, track_id: int, event_type: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.snapshot_dir / f"{event_type}_track{track_id}_{ts}.jpg"
        cv2.imwrite(str(path), frame)
        return str(path.resolve())
