"""Entry point for the PRISM desktop webcam prototype."""

from __future__ import annotations

import argparse
import logging
import sys

from prism.app import AppOptions, PrismApp


def parse_args(argv: list[str] | None = None) -> AppOptions:
    parser = argparse.ArgumentParser(
        prog="prism",
        description="PRISM — Real-time hand-gesture virtual frame & visual effects webcam prototype.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0).")
    parser.add_argument("--width", type=int, default=1280, help="Requested capture/window width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Requested capture/window height (default: 720).")
    parser.add_argument("--cpu", action="store_true", help="Force OpenCV CPU fallback renderer instead of ModernGL.")
    parser.add_argument("--demo", action="store_true", help="Use an explicit synthetic demo feed instead of webcam.")
    parser.add_argument("--yolo", action="store_true", help="Enable optional YOLO object detection on startup.")
    parser.add_argument("--max-frames", type=int, default=0, help="Exit cleanly after N rendered frames (for smoke tests).")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="[%(levelname)s] %(name)s: %(message)s",
    )
    return AppOptions(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        force_cpu=args.cpu,
        demo_mode=args.demo,
        enable_yolo=args.yolo,
        max_frames=args.max_frames,
    )


def main(argv: list[str] | None = None) -> int:
    options = parse_args(argv)
    app = PrismApp(options=options)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
