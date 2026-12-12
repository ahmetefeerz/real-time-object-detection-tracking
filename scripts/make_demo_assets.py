"""Turn a run directory into small, committable demo assets under docs/assets/.

    python scripts/make_demo_assets.py outputs/demo
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=str(ROOT / "docs" / "assets"))
    ap.add_argument("--gif-start", type=int, default=240)
    ap.add_argument("--gif-frames", type=int, default=60)
    ap.add_argument("--gif-width", type=int, default=720)
    ap.add_argument("--stills", default="90,300,520")
    a = ap.parse_args()
    run, out = Path(a.run_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    video = run / "annotated.mp4"
    if not video.exists():
        print(f"missing {video}", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    for idx in (int(x) for x in a.stills.split(",")):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok:
            cv2.imwrite(str(out / f"demo_frame_{idx:04d}.jpg"), cv2.resize(f, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 85])

    cap.set(cv2.CAP_PROP_POS_FRAMES, a.gif_start)
    frames = []
    for i in range(a.gif_frames):
        ok, f = cap.read()
        if not ok:
            break
        if i % 2:  # yarı kare hızı: GIF boyutu küçük kalsın
            continue
        h = int(f.shape[0] * a.gif_width / f.shape[1])
        frames.append(Image.fromarray(cv2.cvtColor(cv2.resize(f, (a.gif_width, h)), cv2.COLOR_BGR2RGB)))
    cap.release()
    if frames:
        pal = [fr.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for fr in frames]
        pal[0].save(out / "demo.gif", save_all=True, append_images=pal[1:], duration=int(2000 / fps), loop=0,
                    optimize=True)

    for name in ("fps_timeline.png", "latency_breakdown.png", "track_timeline.png"):
        if (run / name).exists():
            shutil.copy(run / name, out / name)
    shutil.copy(run / "report.json", out.parent / "demo_report.json")
    print("assets:", sorted(p.name for p in out.iterdir()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
