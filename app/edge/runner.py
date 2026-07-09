from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import replace
from pathlib import Path

from app.config import Settings
from app.edge.event_publisher import EventPublisher
from app.integrations.rudder_client import RudderClient
from app.models.events import CameraConfig, LineConfig
from app.pipeline.conveyor_monitor import ConveyorMonitor

logger = logging.getLogger(__name__)


def load_line_config(path: str | Path) -> LineConfig:
    with Path(path).open(encoding="utf-8") as f:
        return LineConfig.model_validate(json.load(f))


class EdgeCameraWorker:
    """Runs detection on one camera stream and publishes events to Rudder."""

    def __init__(
        self,
        camera: CameraConfig,
        line: LineConfig,
        base_settings: Settings,
        rudder_client: RudderClient | None,
    ) -> None:
        self.camera = camera
        self.line = line
        cam_settings = replace(
            base_settings,
            zones_config_path=camera.zones_config,
        )
        self.monitor = ConveyorMonitor(cam_settings)
        self.publisher = EventPublisher(
            line_id=line.line_id,
            camera_id=camera.camera_id,
            machine_id=camera.machine_id,
            rudder_client=rudder_client,
        )
        self._stop = threading.Event()

    def run(self, *, display: bool = False) -> None:
        import cv2

        cap = cv2.VideoCapture(self.camera.source)
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera {self.camera.camera_id}: {self.camera.source}"
            )

        logger.info(
            "Started edge worker line=%s camera=%s machine=%s",
            self.line.line_id,
            self.camera.camera_id,
            self.camera.machine_id,
        )

        heartbeat_interval = 30.0
        last_heartbeat = 0.0

        try:
            while cap.isOpened() and not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    logger.warning("Stream ended for %s, reconnecting...", self.camera.camera_id)
                    cap.release()
                    time.sleep(2)
                    cap = cv2.VideoCapture(self.camera.source)
                    continue

                result = self.monitor.process_frame(frame)

                for alert in result.alerts:
                    track_id = alert.get("track_id")
                    if track_id is None:
                        continue
                    product = self.monitor.lifecycle.products.get(track_id)
                    if product:
                        self.publisher.publish_product_change(product, frame)

                now = time.time()
                if now - last_heartbeat >= heartbeat_interval:
                    self.publisher.publish_heartbeat(
                        active_tracks=result.active_tracks,
                        summary=result.summary,
                    )
                    last_heartbeat = now

                if display:
                    cv2.imshow(f"{self.line.line_id} / {self.camera.camera_id}", result.annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if display:
                cv2.destroyAllWindows()

    def stop(self) -> None:
        self._stop.set()


class EdgeRunner:
    """Manages all cameras for a production line (e.g. R1 with two wrapping machines)."""

    def __init__(
        self,
        line_config_path: str,
        settings: Settings | None = None,
        *,
        rudder_api_url: str = "",
        rudder_api_key: str = "",
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.line = load_line_config(line_config_path)
        self.rudder_client = (
            RudderClient(rudder_api_url, rudder_api_key) if rudder_api_url else None
        )
        self.workers = [
            EdgeCameraWorker(cam, self.line, self.settings, self.rudder_client)
            for cam in self.line.cameras
            if cam.enabled
        ]

    def run(self, *, display: bool = False) -> None:
        if len(self.workers) == 1:
            self.workers[0].run(display=display)
            return

        threads: list[threading.Thread] = []
        for worker in self.workers:
            t = threading.Thread(
                target=worker.run,
                kwargs={"display": display},
                daemon=True,
                name=f"edge-{worker.camera.camera_id}",
            )
            threads.append(t)
            t.start()

        logger.info(
            "Running %d cameras for line %s. Press Ctrl+C to stop.",
            len(threads),
            self.line.line_id,
        )
        try:
            while any(t.is_alive() for t in threads):
                time.sleep(1)
        except KeyboardInterrupt:
            for worker in self.workers:
                worker.stop()
