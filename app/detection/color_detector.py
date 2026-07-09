from __future__ import annotations

import cv2
import numpy as np
import supervision as sv


class ColorProductDetector:
    """Detects yellow packages on the conveyor using HSV color segmentation."""

    def __init__(
        self,
        *,
        hsv_lower: tuple[int, int, int] = (15, 80, 80),
        hsv_upper: tuple[int, int, int] = (35, 255, 255),
        min_area: int = 200,
        max_area: int = 50000,
    ) -> None:
        self.hsv_lower = np.array(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.array(hsv_upper, dtype=np.uint8)
        self.min_area = min_area
        self.max_area = max_area
        self.tracker = sv.ByteTrack()

    def detect(self, frame: np.ndarray) -> sv.Detections:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[list[float]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append([float(x), float(y), float(x + w), float(y + h)])

        if not boxes:
            empty = sv.Detections.empty()
            return self.tracker.update_with_detections(empty)

        xyxy = np.array(boxes, dtype=np.float32)
        detections = sv.Detections(
            xyxy=xyxy,
            confidence=np.ones(len(boxes), dtype=np.float32),
            class_id=np.zeros(len(boxes), dtype=int),
        )
        return self.tracker.update_with_detections(detections)
