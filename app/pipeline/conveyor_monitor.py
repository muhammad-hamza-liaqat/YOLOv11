from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

from app.config import Settings, load_zones
from app.core.alert_manager import AlertManager
from app.core.product_tracker import ProductLifecycleTracker
from app.core.zones import ZoneManager
from app.models.schemas import ProductStatus


@dataclass
class FrameResult:
    frame_index: int
    annotated_frame: np.ndarray
    active_tracks: int
    summary: dict[str, int]
    alerts: list[dict[str, Any]]


class ConveyorMonitor:
    """Detects products, tracks IDs, and enforces pack-or-alert lifecycle rules."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        zones = load_zones(self.settings.zones_config_path)
        self.zone_manager = ZoneManager(zones)
        self.lifecycle = ProductLifecycleTracker(self.zone_manager, self.settings)
        self.alerts = AlertManager(self.settings.alerts_log_path)
        self.model = YOLO(self.settings.model_path)
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        self.frame_index = 0

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        self.frame_index += 1
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.settings.tracker,
            conf=self.settings.confidence,
            iou=self.settings.iou,
            device=self.settings.device or None,
            verbose=False,
        )[0]

        detections = sv.Detections.from_ultralytics(results)
        if len(detections) > 0:
            class_mask = np.isin(
                detections.class_id,
                np.array(self.settings.product_class_ids),
            )
            detections = detections[class_mask]

        if detections.tracker_id is None:
            detections.tracker_id = np.array([], dtype=int)

        visible_tracks: list[tuple[int, float, float]] = []
        for tracker_id, bbox in zip(detections.tracker_id, detections.xyxy):
            x1, y1, x2, y2 = bbox
            cx = float((x1 + x2) / 2)
            cy = float((y1 + y2) / 2)
            visible_tracks.append((int(tracker_id), cx, cy))

        changed = self.lifecycle.update_visible_tracks(self.frame_index, visible_tracks)
        new_alerts: list[dict[str, Any]] = []
        for product in changed:
            if product.status == ProductStatus.MISSING:
                alert = self.alerts.create_missing_alert(product)
                new_alerts.append(alert.to_dict())
            elif product.status == ProductStatus.PACKED:
                alert = self.alerts.create_packed_alert(product)
                new_alerts.append(alert.to_dict())

        annotated = self._annotate(frame, detections)
        return FrameResult(
            frame_index=self.frame_index,
            annotated_frame=annotated,
            active_tracks=len(visible_tracks),
            summary=self.lifecycle.summary(),
            alerts=new_alerts,
        )

    def _annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        annotated = self.zone_manager.annotate(frame)

        if len(detections) == 0:
            return annotated

        labels: list[str] = []
        for tracker_id in detections.tracker_id:
            product = self.lifecycle.products.get(int(tracker_id))
            status = product.status.value if product else "unknown"
            labels.append(f"#{int(tracker_id)} {status}")

        annotated = self.box_annotator.annotate(annotated, detections)
        annotated = self.label_annotator.annotate(annotated, detections, labels=labels)
        return annotated

    def run_video(
        self,
        source: str | int,
        *,
        display: bool = True,
        output_path: str | None = None,
    ) -> None:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")

        writer: cv2.VideoWriter | None = None
        if output_path:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break

                result = self.process_frame(frame)
                if writer is not None:
                    writer.write(result.annotated_frame)

                if display:
                    cv2.imshow("Conveyor Monitor", result.annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()
