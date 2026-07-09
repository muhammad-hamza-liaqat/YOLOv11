#!/usr/bin/env python3
from __future__ import annotations

import argparse

import uvicorn

from app.config import Settings
from app.pipeline.simulator import ConveyorSimulator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor conveyor products with YOLOv11 detection and tracking.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    video_parser = subparsers.add_parser("video", help="Process a video file or camera feed.")
    video_parser.add_argument(
        "source",
        help="Video path, RTSP URL, or camera index (e.g. 0).",
    )
    video_parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV preview window.",
    )
    video_parser.add_argument(
        "--output",
        help="Optional annotated output video path.",
    )

    api_parser = subparsers.add_parser("api", help="Run the FastAPI status/alert service.")
    api_parser.add_argument("--host", default=None)
    api_parser.add_argument("--port", type=int, default=None)

    sim_parser = subparsers.add_parser(
        "simulate",
        help="Run a built-in demo without a camera (recommended for first test).",
    )
    sim_parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV preview window.",
    )
    sim_parser.add_argument(
        "--output",
        default="output/simulation.mp4",
        help="Annotated output video path (default: output/simulation.mp4).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_env()

    if args.command == "video":
        from app.pipeline.conveyor_monitor import ConveyorMonitor

        source: str | int = args.source
        if source.isdigit():
            source = int(source)
        monitor = ConveyorMonitor(settings)
        monitor.run_video(
            source,
            display=not args.no_display,
            output_path=args.output,
        )
        return

    if args.command == "api":
        uvicorn.run(
            "app.api.main:app",
            host=args.host or settings.api_host,
            port=args.port or settings.api_port,
            reload=False,
        )
        return

    if args.command == "simulate":
        simulator = ConveyorSimulator(settings)
        simulator.run(
            display=not args.no_display,
            output_path=args.output,
        )
        return


if __name__ == "__main__":
    main()
