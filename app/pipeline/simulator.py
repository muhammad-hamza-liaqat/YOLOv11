from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import Settings, load_zones
from app.core.alert_manager import AlertManager
from app.core.product_tracker import ProductLifecycleTracker
from app.core.zones import ZoneManager
from app.models.schemas import ProductStatus


@dataclass
class SimulatedTrack:
    track_id: int
    label: str
    color: tuple[int, int, int]
    positions_by_frame: dict[int, tuple[float, float]]


def build_demo_scenario() -> list[SimulatedTrack]:
    """Three products: one packed, one removed early, one packed later."""
    y = 375.0
    return [
        SimulatedTrack(
            track_id=1,
            label="packed",
            color=(80, 200, 120),
            positions_by_frame={frame: (float(x), y) for frame, x in enumerate(range(120, 1120, 12), start=1)},
        ),
        SimulatedTrack(
            track_id=2,
            label="removed",
            color=(80, 80, 255),
            positions_by_frame={frame: (float(x), y) for frame, x in enumerate(range(140, 620, 14), start=25)},
        ),
        SimulatedTrack(
            track_id=3,
            label="packed",
            color=(255, 180, 80),
            positions_by_frame={frame: (float(x), y) for frame, x in enumerate(range(120, 1120, 12), start=110)},
        ),
    ]


class ConveyorSimulator:
    """Visual demo that exercises zone logic and alerts without a camera or YOLO."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        # Shorter tolerance keeps the demo snappy.
        self.settings.miss_tolerance_frames = min(self.settings.miss_tolerance_frames, 15)

        zones = load_zones(self.settings.zones_config_path)
        self.zone_manager = ZoneManager(zones)
        self.lifecycle = ProductLifecycleTracker(self.zone_manager, self.settings)
        self.alerts = AlertManager(self.settings.alerts_log_path)
        self.frame_size = (1280, 720)
        self.tracks = build_demo_scenario()
        self.total_frames = max(
            max(track.positions_by_frame.keys(), default=0) + 20 for track in self.tracks
        )

    def tracks_at_frame(self, frame_index: int) -> list[tuple[int, float, float]]:
        visible: list[tuple[int, float, float]] = []
        for track in self.tracks:
            position = track.positions_by_frame.get(frame_index)
            if position is not None:
                visible.append((track.track_id, position[0], position[1]))
        return visible

    def render_frame(self, frame_index: int) -> np.ndarray:
        frame = np.full((self.frame_size[1], self.frame_size[0], 3), 40, dtype=np.uint8)
        frame = self.zone_manager.annotate(frame)

        cv2 = cv2_module()
        cv2.rectangle(frame, (0, 330), (self.frame_size[0], 420), (70, 70, 70), -1)
        cv2.putText(
            frame,
            "SIMULATION MODE - no camera required",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Frame {frame_index}/{self.total_frames}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        for track in self.tracks:
            position = track.positions_by_frame.get(frame_index)
            if position is None:
                continue

            x, y = int(position[0]), int(position[1])
            product = self.lifecycle.products.get(track.track_id)
            status = product.status.value if product else "new"
            cv2.circle(frame, (x, y), 22, track.color, -1)
            cv2.circle(frame, (x, y), 22, (255, 255, 255), 2)
            cv2.putText(
                frame,
                f"#{track.track_id} {status}",
                (x - 55, y - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                track.color,
                2,
                cv2.LINE_AA,
            )

        summary = self.lifecycle.summary()
        lines = [
            f"detected={summary['detected']} on_conveyor={summary['on_conveyor']}",
            f"at_packing={summary['at_packing']} packed={summary['packed']} missing={summary['missing']}",
        ]
        for idx, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (20, self.frame_size[1] - 50 + idx * 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (230, 230, 230),
                2,
                cv2.LINE_AA,
            )
        return frame

    def process_frame(self, frame_index: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
        visible_tracks = self.tracks_at_frame(frame_index)
        changed = self.lifecycle.update_visible_tracks(frame_index, visible_tracks)

        new_alerts: list[dict[str, Any]] = []
        for product in changed:
            if product.status == ProductStatus.MISSING:
                alert = self.alerts.create_missing_alert(product)
                new_alerts.append(alert.to_dict())
            elif product.status == ProductStatus.PACKED:
                alert = self.alerts.create_packed_alert(product)
                new_alerts.append(alert.to_dict())

        return self.render_frame(frame_index), new_alerts

    def run(
        self,
        *,
        display: bool = True,
        output_path: str | None = "output/simulation.mp4",
    ) -> dict[str, Any]:
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        writer: cv2.VideoWriter | None = None
        all_alerts: list[dict[str, Any]] = []

        print("Starting simulation...")
        print("Scenario:")
        print("  - Product #1: travels to packing and is packed")
        print("  - Product #2: removed from conveyor before packing (missing alert)")
        print("  - Product #3: travels to packing and is packed")
        print()

        try:
            for frame_index in range(1, self.total_frames + 1):
                frame, alerts = self.process_frame(frame_index)
                all_alerts.extend(alerts)

                for alert in alerts:
                    print(f"[ALERT] {alert['alert_type']}: {alert['message']}")

                if writer is None and output_path:
                    fourcc = cv2_module().VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        output_path,
                        fourcc,
                        10.0,
                        self.frame_size,
                    )

                if writer is not None:
                    writer.write(frame)

                if display:
                    cv2_module().imshow("Conveyor Simulation", frame)
                    if cv2_module().waitKey(80) & 0xFF == ord("q"):
                        break
        finally:
            if writer is not None:
                writer.release()
            if display:
                cv2_module().destroyAllWindows()

        summary = self.lifecycle.summary()
        print()
        print("Simulation finished.")
        print(f"Summary: {summary}")
        if output_path:
            print(f"Saved video: {output_path}")
        print(f"Alerts log: {self.settings.alerts_log_path}")
        print(f"Total alerts: {len(all_alerts)}")

        return {
            "summary": summary,
            "alerts": all_alerts,
            "output_path": output_path,
        }


def cv2_module():
    import cv2

    return cv2
