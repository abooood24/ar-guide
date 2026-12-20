"""Pose accuracy of the marker tracker against the simulator's true camera poses."""
import json
import numpy as np
import cv2
from src.calibration import load
from src.ar import make_detector, estimate_poses

K, dist, _ = load("calib.json")
gt = json.load(open("samples/tour_gt.json"))
det = make_detector()
cap = cv2.VideoCapture("samples/tour.mp4")
t_err, r_err, detected, visible = [], [], 0, 0
for k, g in enumerate(gt["frames"]):
    ok, frame = cap.read()
    if not ok:
        break
    Rw, _ = cv2.Rodrigues(np.array(g["rvec"]))
    tw = np.array(g["tvec"]).reshape(3, 1)
    poses = estimate_poses(frame, det, K, dist, 80)
    for mid, (cx, cy) in gt["markers_mm"].items():
        # true marker pose in camera frame: marker axes x right, y up (wall y is down), z towards camera
        Rm = np.diag([1.0, -1.0, -1.0])
        R_true = Rw @ Rm
        t_true = Rw @ np.array([[cx], [cy], [0.0]]) + tw
        p_img = (K @ t_true).ravel()
        if t_true[2, 0] <= 0 or not (0 < p_img[0] / p_img[2] < 1280 and 0 < p_img[1] / p_img[2] < 720):
            continue
        visible += 1
        if int(mid) not in poses:
            continue
        detected += 1
        p = poses[int(mid)]
        t_err.append(np.linalg.norm(p["tvec"] - t_true))
        R_est, _ = cv2.Rodrigues(p["rvec"])
        cosang = (np.trace(R_est.T @ R_true) - 1) / 2
        r_err.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
print(f"markers detected in {detected}/{visible} frames where they were in view")
print(f"translation error: median {np.median(t_err):.1f} mm at 0.6-0.9 m distance; rotation error: median {np.median(r_err):.2f} deg")
