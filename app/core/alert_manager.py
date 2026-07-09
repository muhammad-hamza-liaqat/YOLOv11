from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.models.schemas import Alert, ProductState


class AlertManager:
    """Stores alerts in memory, logs to disk, and broadcasts to websocket subscribers."""

    def __init__(self, log_path: str = "alerts.log") -> None:
        self.log_path = Path(log_path)
        self.alerts: list[Alert] = []
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []

    def create_missing_alert(self, product: ProductState) -> Alert:
        alert = Alert(
            alert_id=str(uuid4_safe()),
            track_id=product.track_id,
            alert_type="product_missing",
            message=(
                f"Product #{product.track_id} disappeared before packing "
                f"(last zone: {product.last_zone or 'unknown'})."
            ),
            metadata={
                "last_position": product.last_position,
                "last_zone": product.last_zone,
                "frames_seen": product.frames_seen,
            },
        )
        self._store(alert)
        return alert

    def create_packed_alert(self, product: ProductState) -> Alert:
        alert = Alert(
            alert_id=str(uuid4_safe()),
            track_id=product.track_id,
            alert_type="product_packed",
            message=f"Product #{product.track_id} confirmed packed.",
            metadata=product.to_summary(),
        )
        self._store(alert)
        return alert

    def _store(self, alert: Alert) -> None:
        self.alerts.append(alert)
        payload = alert.to_dict()
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
        for queue in list(self._subscribers):
            queue.put_nowait(payload)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        return [alert.to_dict() for alert in self.alerts[-limit:]]


def uuid4_safe() -> str:
    import uuid

    return str(uuid.uuid4())
