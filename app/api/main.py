from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from app.config import Settings
from app.models.events import DetectionEvent
from app.pipeline.conveyor_monitor import ConveyorMonitor

settings = Settings.from_env()
monitor: ConveyorMonitor | None = None
received_events: list[dict] = []


@asynccontextmanager
async def lifespan(_: FastAPI):
    global monitor
    monitor = ConveyorMonitor(settings)
    yield


app = FastAPI(
    title="Conveyor Product Monitor",
    description="Track conveyor products and alert when items disappear before packing.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/status")
def status() -> dict[str, Any]:
    assert monitor is not None
    return {
        "frame_index": monitor.frame_index,
        "summary": monitor.lifecycle.summary(),
        "active_products": [
            product.to_summary() for product in monitor.lifecycle.active_products()
        ],
    }


@app.get("/alerts")
def alerts(limit: int = 50) -> JSONResponse:
    assert monitor is not None
    return JSONResponse(monitor.alerts.recent(limit=limit))


@app.post("/api/v1/detection-events")
def receive_detection_event(event: DetectionEvent) -> dict[str, str]:
    """Rudder cloud endpoint stub — receives events from on-site edge PCs."""
    received_events.append(event.to_api_payload())
    if len(received_events) > 1000:
        received_events.pop(0)
    return {"status": "accepted", "event_id": event.event_id}


@app.get("/api/v1/detection-events")
def list_detection_events(limit: int = 50) -> JSONResponse:
    """Inspect events received from edge PCs (dev/testing)."""
    return JSONResponse(received_events[-limit:])


@app.websocket("/ws/alerts")
async def alerts_ws(websocket: WebSocket) -> None:
    assert monitor is not None
    await websocket.accept()
    queue = monitor.alerts.subscribe()
    try:
        while True:
            alert = await queue.get()
            await websocket.send_json(alert)
    except WebSocketDisconnect:
        monitor.alerts.unsubscribe(queue)
    except asyncio.CancelledError:
        monitor.alerts.unsubscribe(queue)
        raise
