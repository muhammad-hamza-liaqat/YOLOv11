from __future__ import annotations

import os


def build_rtsp_url(
    *,
    host: str,
    username: str | None = None,
    password: str | None = None,
    channel: int = 0,
    stream: str = "main",
) -> str:
    """Build a Reolink RTSP URL for on-site camera streams.

    Reolink format:
      rtsp://user:pass@IP:554/h264Preview_{channel}_{stream}.mp4

    stream: "main" (high res) or "sub" (lower bandwidth)
    channel: 0-based channel index
    """
    user = username or os.getenv("REOLINK_USER", "admin")
    pwd = password or os.getenv("REOLINK_PASSWORD", "")
    suffix = "01" if stream == "main" else "02"
    channel_num = channel + 1
    auth = f"{user}:{pwd}@" if pwd else f"{user}@"
    return f"rtsp://{auth}{host}:554/h264Preview_{channel_num}_{suffix}"
