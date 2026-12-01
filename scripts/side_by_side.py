#!/usr/bin/env python
"""Put spread_run --video recordings next to each other, cropped around the garment.

    python scripts/side_by_side.py out.mp4 a.mp4 b.mp4 c.mp4

Each panel keeps the top banner (strategy, time, flatness, latest step) above
the middle of the scene. A panel that finishes early freezes on its last frame.
Needs ffmpeg with libx264 (H.264 plays in any browser or phone).
"""
from __future__ import annotations

import subprocess
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    out, videos = sys.argv[1], sys.argv[2:]
    w, h = 640, 520  # panel width (fits the banner text) and scene height, cropped around the middle of the 960x720 frame
    parts = []
    for i in range(len(videos)):
        parts.append(f"[{i}:v]split[a{i}][b{i}];[a{i}]crop={w}:64:0:0[t{i}];[b{i}]crop={w}:{h}:{(960 - w) // 2}:{(720 - h) // 2 + 20}[s{i}];"
                     f"[t{i}][s{i}]vstack,tpad=stop_mode=clone:stop_duration=3600[p{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[p{i}]" for i in range(len(videos))) + f"hstack=inputs={len(videos)}:shortest=0[v]"
    # stop when the longest input (plus its held frames) ends, not after the padding
    longest = max(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v],
                                       capture_output=True, text=True).stdout or 0) for v in videos)
    cmd = ["ffmpeg", "-v", "error", "-y"] + sum((["-i", v] for v in videos), []) + [
        "-filter_complex", graph, "-map", "[v]", "-t", f"{longest:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
        "-movflags", "+faststart", out]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
