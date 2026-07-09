from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

from app.config import Settings, load_zones
from app.core.alert_manager import AlertManager
from app.core.product_tracker import ProductLifecycleTracker
from app.core.zones import ZoneManager
from app.detection.color_detector import ColorProductDetector
from app.models.schemas import ProductStatus


@dataclass
class FrameResult:
    frame_index: int
    annotated_frame: np.ndarray
    active_tracks: int
    summary: dict[str, int]
    alerts: list[dict[str, Any]]


@dataclass
class VideoRunResult:
    output_path: str | None
    summary: dict[str, int]
    alerts: list[dict[str, Any]]
    frames_processed: int


def default_video_output_path() -> str:
    return f"output/vid_{datetime.now():%H%M%S}.avi"


class ConveyorMonitor:
    """Detects products, tracks IDs, and enforces pack-or-alert lifecycle rules."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        zones = load_zones(self.settings.zones_config_path)
        self.zone_manager = ZoneManager(zones)
        self.lifecycle = ProductLifecycleTracker(self.zone_manager, self.settings)
        self.alerts = AlertManager(self.settings.alerts_log_path)
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        self.frame_index = 0
        self._banner_messages: list[tuple[str, tuple[int, int, int]]] = []

        if self.settings.detect_mode == "color":
            self.color_detector = ColorProductDetector()
            self.model = None
        else:
            self.color_detector = None
            self.model = YOLO(self.settings.model_path)

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        self.frame_index += 1
        detections = self._detect(frame)
        visible_tracks = self._tracks_from_detections(detections)

        changed = self.lifecycle.update_visible_tracks(self.frame_index, visible_tracks)
        new_alerts: list[dict[str, Any]] = []
        for product in changed:
            if product.status == ProductStatus.MISSING:
                alert = self.alerts.create_missing_alert(product)
                payload = alert.to_dict()
                new_alerts.append(payload)
                self._remember_alert(payload)
            elif product.status == ProductStatus.PACKED:
                alert = self.alerts.create_packed_alert(product)
                payload = alert.to_dict()
                new_alerts.append(payload)
                self._remember_alert(payload)

        annotated = self._annotate(frame, detections)
        return FrameResult(
            frame_index=self.frame_index,
            annotated_frame=annotated,
            active_tracks=len(visible_tracks),
            summary=self.lifecycle.summary(),
            alerts=new_alerts,
        )

    def _detect(self, frame: np.ndarray) -> sv.Detections:
        if self.settings.detect_mode == "color":
            assert self.color_detector is not None
            return self.color_detector.detect(frame)

        assert self.model is not None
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
        return detections

    def _tracks_from_detections(self, detections: sv.Detections) -> list[tuple[int, float, float]]:
        if len(detections) == 0 or detections.tracker_id is None:
            return []

        visible_tracks: list[tuple[int, float, float]] = []
        for tracker_id, bbox in zip(detections.tracker_id, detections.xyxy):
            x1, y1, x2, y2 = bbox
            cx = float((x1 + x2) / 2)
            cy = float((y1 + y2) / 2)
            visible_tracks.append((int(tracker_id), cx, cy))
        return visible_tracks

    def _remember_alert(self, alert: dict[str, Any]) -> None:
        color = (60, 60, 255) if alert["alert_type"] == "product_missing" else (60, 200, 100)
        self._banner_messages.append((alert["message"], color))
        self._banner_messages = self._banner_messages[-4:]

    def _annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        annotated = self.zone_manager.annotate(frame)

        mode = f"mode: {self.settings.detect_mode}"
        cv2.putText(
            annotated,
            mode,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )

        banner_y = 60
        for message, color in self._banner_messages:
            cv2.rectangle(annotated, (15, banner_y - 22), (annotated.shape[1] - 15, banner_y + 8), color, -1)
            cv2.putText(
                annotated,
                message[:90],
                (25, banner_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )
            banner_y += 36

        if len(detections) == 0 or detections.tracker_id is None:
            return annotated

        labels: list[str] = []
        for tracker_id in detections.tracker_id:
            product = self.lifecycle.products.get(int(tracker_id))
            status = product.status.value if product else "unknown"
            labels.append(f"#{int(tracker_id)} {status}")

        annotated = self.box_annotator.annotate(annotated, detections)
        annotated = self.label_annotator.annotate(annotated, detections, labels=labels)
        return annotated

    def _create_video_writer(self, output_path: str, frame_size: tuple[int, int], fps: float) -> cv2.VideoWriter:
        path = Path(output_path)
        if path.suffix.lower() == ".mp4":
            candidates = ("avc1", "mp4v")
        else:
            candidates = ("MJPG", "XVID")

        for codec in candidates:
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*codec),
                fps,
                frame_size,
            )
            if writer.isOpened():
                return writer
            writer.release()

        raise RuntimeError(f"Unable to create video writer for {output_path}")

    def run_video(
        self,
        source: str | int,
        *,
        display: bool = True,
        output_path: str | None = None,
    ) -> VideoRunResult:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")

        if output_path is None:
            output_path = default_video_output_path()

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        frame_size = (width, height)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        writer = self._create_video_writer(output_path, frame_size, fps)

        all_alerts: list[dict[str, Any]] = []
        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break

                result = self.process_frame(frame)
                writer.write(result.annotated_frame)
                all_alerts.extend(result.alerts)

                for alert in result.alerts:
                    print(f"[ALERT] {alert['alert_type']}: {alert['message']}")

                if display:
                    cv2.imshow("Conveyor Monitor", result.annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            writer.release()
            if display:
                cv2.destroyAllWindows()

        summary = self.lifecycle.summary()
        saved = Path(output_path)
        if saved.exists() and saved.stat().st_size > 0:
            print(f"\nSaved video: {saved.resolve()}")
        print(f"Summary: {summary}")
        print(f"Total alerts: {len(all_alerts)}")

        return VideoRunResult(
            output_path=output_path,
            summary=summary,
            alerts=all_alerts,
            frames_processed=self.frame_index,
        )
