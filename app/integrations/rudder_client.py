from __future__ import annotations

import json
import logging
from pathlib import Path

import requests

from app.models.events import DetectionEvent

logger = logging.getLogger(__name__)


class RudderClient:
    """Pushes detection events from the local edge PC to the Rudder cloud API."""

    def __init__(
        self,
        api_url: str,
        api_key: str = "",
        *,
        timeout: float = 10.0,
        fallback_log: str = "events_queue.log",
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.fallback_log = Path(fallback_log)

    def send_event(self, event: DetectionEvent) -> bool:
        payload = event.to_api_payload()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            response = requests.post(
                f"{self.api_url}/api/v1/detection-events",
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            logger.info("Sent %s for camera %s", event.event_type.value, event.camera_id)
            return True
        except requests.RequestException as exc:
            logger.warning("Failed to send event to Rudder: %s", exc)
            self._queue_locally(payload)
            return False

    def _queue_locally(self, payload: dict) -> None:
        with self.fallback_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
