from __future__ import annotations

import uuid
from datetime import datetime, timezone

from app.config import Settings
from app.core.zones import ZoneManager
from app.models.schemas import ProductState, ProductStatus, ZoneType


class ProductLifecycleTracker:
    """Tracks each product ID through detect -> conveyor -> packing -> packed/missing."""

    def __init__(self, zone_manager: ZoneManager, settings: Settings) -> None:
        self.zone_manager = zone_manager
        self.settings = settings
        self.products: dict[int, ProductState] = {}

    def update_visible_tracks(
        self,
        frame_index: int,
        tracks: list[tuple[int, float, float]],
    ) -> list[ProductState]:
        now = datetime.now(timezone.utc)
        seen_ids: set[int] = set()

        for track_id, x, y in tracks:
            seen_ids.add(track_id)
            zone_names = self.zone_manager.get_zone_names_for_point(x, y)
            primary_zone = self.zone_manager.primary_zone(zone_names)
            zone_type = (
                self.zone_manager.get_zone_type(primary_zone) if primary_zone else None
            )

            if track_id not in self.products:
                self.products[track_id] = ProductState(
                    track_id=track_id,
                    status=ProductStatus.DETECTED,
                    first_seen_at=now,
                    last_seen_at=now,
                    last_zone=primary_zone,
                    last_position=(x, y),
                )

            product = self.products[track_id]
            product.last_seen_at = now
            product.frames_seen += 1
            product.frames_missing = 0
            product.last_position = (x, y)
            product.last_zone = primary_zone

            if zone_type == ZoneType.PACKING:
                product.status = ProductStatus.AT_PACKING
                product.frames_in_packing += 1
            elif zone_type in {ZoneType.ENTRY, ZoneType.CONVEYOR}:
                if product.status not in {ProductStatus.AT_PACKING, ProductStatus.PACKED}:
                    product.status = ProductStatus.ON_CONVEYOR
            elif product.status == ProductStatus.DETECTED:
                product.status = ProductStatus.ON_CONVEYOR

        return self._update_missing_tracks(now, seen_ids)

    def _update_missing_tracks(
        self,
        now: datetime,
        seen_ids: set[int],
    ) -> list[ProductState]:
        changed: list[ProductState] = []

        for track_id, product in self.products.items():
            if track_id in seen_ids:
                continue
            if product.status in {ProductStatus.PACKED, ProductStatus.MISSING}:
                continue

            product.frames_missing += 1

            if product.status == ProductStatus.AT_PACKING:
                # Product left the frame while in the packing zone — treat as packed.
                if product.frames_in_packing >= 1:
                    product.status = ProductStatus.PACKED
                    product.packed_at = now
                    changed.append(product)
                continue

            if product.frames_missing < self.settings.miss_tolerance_frames:
                continue

            product.status = ProductStatus.MISSING
            product.missing_at = now
            changed.append(product)

        return changed

    def summary(self) -> dict[str, int]:
        counts = {status.value: 0 for status in ProductStatus}
        for product in self.products.values():
            counts[product.status.value] += 1
        return counts

    def active_products(self) -> list[ProductState]:
        terminal = {ProductStatus.PACKED, ProductStatus.MISSING}
        return [p for p in self.products.values() if p.status not in terminal]
