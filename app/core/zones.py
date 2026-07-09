from __future__ import annotations

import numpy as np
import supervision as sv

from app.models.schemas import ZoneConfig, ZoneType


class ZoneManager:
    """Maps polygon zones to supervision triggers for point-in-zone checks."""

    def __init__(self, zones: list[ZoneConfig]) -> None:
        self.zones = zones
        self._by_name: dict[str, ZoneConfig] = {zone.name: zone for zone in zones}
        self._triggers: dict[str, sv.PolygonZone] = {}
        for zone in zones:
            polygon = np.array(zone.polygon, dtype=np.int32)
            self._triggers[zone.name] = sv.PolygonZone(polygon=polygon)

    def get_zone_names_for_point(self, x: float, y: float) -> list[str]:
        point = np.array([[x, y]], dtype=np.float32)
        matched: list[str] = []
        for name, trigger in self._triggers.items():
            if trigger.trigger(point).any():
                matched.append(name)
        return matched

    def get_zone_type(self, zone_name: str) -> ZoneType | None:
        zone = self._by_name.get(zone_name)
        return zone.type if zone else None

    def primary_zone(self, zone_names: list[str]) -> str | None:
        if not zone_names:
            return None

        priority = {
            ZoneType.PACKING: 0,
            ZoneType.ENTRY: 1,
            ZoneType.CONVEYOR: 2,
        }
        ranked = sorted(
            zone_names,
            key=lambda name: priority.get(self.get_zone_type(name) or ZoneType.CONVEYOR, 99),
        )
        return ranked[0]

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        annotated = frame.copy()
        for zone in self.zones:
            polygon = np.array(zone.polygon, dtype=np.int32)
            color = {
                ZoneType.ENTRY: (0, 200, 255),
                ZoneType.CONVEYOR: (0, 255, 0),
                ZoneType.PACKING: (255, 140, 0),
            }[zone.type]
            cv2 = __import__("cv2")
            cv2.polylines(annotated, [polygon], isClosed=True, color=color, thickness=2)
            anchor = polygon[0]
            cv2.putText(
                annotated,
                f"{zone.name} ({zone.type.value})",
                (int(anchor[0]), max(20, int(anchor[1]) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        return annotated
