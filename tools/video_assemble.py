"""Cut the waits out of the app recording and join all segments into docs/assets/video/phoskintime-app.{webm,mp4}.
Maintainer tool (needs ffmpeg); see tools/record_app_video.cjs for the whole recipe.

    python3 tools/video_assemble.py <work folder>
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "video"
ORDER = ("intro", "app", "outro")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def main():
    work = Path(sys.argv[1]).resolve()
    marks = json.loads((work / "marks.json").read_text())
    inputs, filters, parts = [], [], []
    for name in ORDER:
        i = len(inputs)
        inputs.append(work / f"seg-{name}.webm")
        base = "settb=AVTB,fps=25,scale=1280:720,format=yuv420p,setsar=1"
        if name != "app":
            filters.append(f"[{i}:v]{base}[s{len(parts)}]")
            parts.append(f"[s{len(parts)}]")
            continue
        keep, start = [], marks["start"]
        for a, b in marks["cuts"]:
            keep.append((start, a))
            start = b
        keep.append((start, None))
        filters.append(f"[{i}:v]{base},split={len(keep)}" + "".join(f"[r{k}]" for k in range(len(keep))))
        for k, (a, b) in enumerate(keep):
            end = f":end={b}" if b is not None else ""
            filters.append(f"[r{k}]trim=start={a}{end},setpts=PTS-STARTPTS[s{len(parts)}]")
            parts.append(f"[s{len(parts)}]")
    filters.append("".join(parts) + f"concat=n={len(parts)}:v=1[v]")
    webm, mp4 = OUT / "phoskintime-app.webm", OUT / "phoskintime-app.mp4"
    master = work / "master.mkv"
    ffmpeg(*sum((["-i", p] for p in inputs), []), "-filter_complex", ";".join(filters), "-map", "[v]",
           "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-an", master)
    ffmpeg("-i", master, "-c:v", "libvpx-vp9", "-crf", "40", "-b:v", "0", "-row-mt", "1", "-g", "250", "-an", webm)
    ffmpeg("-i", master, "-c:v", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-an", mp4)
    for f in (webm, mp4):
        d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                           capture_output=True, text=True, check=True).stdout.strip()
        print(f.name, f"{float(d):.1f} s", f"{f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
