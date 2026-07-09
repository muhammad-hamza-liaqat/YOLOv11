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
        default=None,
        help="Annotated output video path (default: output/vid_HHMMSS.avi).",
    )
    video_parser.add_argument(
        "--zones",
        default=None,
        help="Zone config JSON path (default: config/zones.json).",
    )
    video_parser.add_argument(
        "--detect-mode",
        choices=["yolo", "color"],
        default=None,
        help="Detection mode: yolo (default) or color (yellow packages).",
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a video file with auto settings (e.g. samples/video1.mp4).",
    )
    eval_parser.add_argument("source", help="Video file path.")
    eval_parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV preview window.",
    )
    eval_parser.add_argument(
        "--output",
        default=None,
        help="Annotated output video path (default: output/vid_HHMMSS.avi).",
    )
    eval_parser.add_argument(
        "--zones",
        default="config/video1_zones.json",
        help="Zone config JSON path.",
    )
    eval_parser.add_argument(
        "--detect-mode",
        choices=["yolo", "color"],
        default="color",
        help="Detection mode (default: color for factory yellow packages).",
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
        default=None,
        help="Annotated output video path (default: output/sim_HHMMSS.avi, unique per run).",
    )

    edge_parser = subparsers.add_parser(
        "edge",
        help="Run on-site edge detection for a production line (R1 pilot).",
    )
    edge_parser.add_argument(
        "--config",
        default="config/sites/r1_pilot.json",
        help="Line/camera site config JSON.",
    )
    edge_parser.add_argument(
        "--rudder-url",
        default=None,
        help="Rudder cloud API base URL (e.g. https://api.rudder.example.com).",
    )
    edge_parser.add_argument(
        "--rudder-key",
        default=None,
        help="Rudder API bearer token.",
    )
    edge_parser.add_argument(
        "--display",
        action="store_true",
        help="Show live preview windows.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_env()

    if args.command == "video":
        from app.pipeline.conveyor_monitor import ConveyorMonitor

        if args.zones:
            settings.zones_config_path = args.zones
        if args.detect_mode:
            settings.detect_mode = args.detect_mode

        source: str | int = args.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        monitor = ConveyorMonitor(settings)
        monitor.run_video(
            source,
            display=not args.no_display,
            output_path=args.output,
        )
        return

    if args.command == "evaluate":
        from app.pipeline.conveyor_monitor import ConveyorMonitor

        settings.zones_config_path = args.zones
        settings.detect_mode = args.detect_mode
        settings.miss_tolerance_frames = 90  # ~1.5s at 60fps for this footage

        monitor = ConveyorMonitor(settings)
        monitor.run_video(
            args.source,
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

    if args.command == "edge":
        import os

        from app.edge.runner import EdgeRunner

        rudder_url = args.rudder_url or os.getenv("RUDDER_API_URL", "")
        rudder_key = args.rudder_key or os.getenv("RUDDER_API_KEY", "")
        runner = EdgeRunner(
            args.config,
            settings,
            rudder_api_url=rudder_url,
            rudder_api_key=rudder_key,
        )
        runner.run(display=args.display)
        return


if __name__ == "__main__":
    main()
