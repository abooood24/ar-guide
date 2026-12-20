"""Run the AR exhibit guide on a video (or webcam with --input 0).

    python ar_guide.py --input samples/tour.mp4 --calib calib.json --output results/tour_ar.mp4
"""
import argparse
import json
import cv2
import numpy as np

from src.calibration import load
from src.ar import make_detector, estimate_poses, PoseSmoother, draw_overlay


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="video path or camera index")
    ap.add_argument("--calib", default="calib.json")
    ap.add_argument("--exhibits", default="exhibits.json")
    ap.add_argument("--output", help="annotated output video")
    ap.add_argument("--snapshot", help="N:path - save frame N")
    ap.add_argument("--show", action="store_true", help="open a window (desktop only)")
    args = ap.parse_args()
    K, dist, _ = load(args.calib)
    cfg = json.load(open(args.exhibits))
    det = make_detector(cfg["dictionary"])
    size = cfg["marker_size_mm"]
    cap = cv2.VideoCapture(int(args.input) if args.input.isdigit() else args.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    smooth, writer, n, seen, reproj = PoseSmoother(), None, 0, {}, []
    snap = args.snapshot.split(":", 1) if args.snapshot else None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        poses = smooth(estimate_poses(frame, det, K, dist, size))
        for i, p in poses.items():
            ex = cfg["exhibits"].get(str(i))
            if ex is None:
                continue
            frame = draw_overlay(frame, p, K, dist, size, ex)
            seen[i] = seen.get(i, 0) + 1
            reproj.append(p["reproj_px"])
        if args.output:
            if writer is None:
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
            writer.write(frame)
        if snap and n == int(snap[0]):
            cv2.imwrite(snap[1], frame)
        if args.show:
            cv2.imshow("AR guide", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
    if writer:
        writer.release()
    print(f"{n} frames; exhibits recognised: " +
          ", ".join(f"{cfg['exhibits'][str(i)]['title']} ({c} frames)" for i, c in sorted(seen.items())))
    if reproj:
        print(f"mean marker reprojection error {np.mean(reproj):.2f} px")


if __name__ == "__main__":
    main()
