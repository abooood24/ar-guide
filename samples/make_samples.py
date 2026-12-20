"""Render (1) chessboard calibration shots and (2) a hand-held 'tour' video past a wall with
three printed exhibit markers, from a known camera. True camera poses are saved for evaluation.
"""
import json
from pathlib import Path
import numpy as np
import cv2

OUT = Path(__file__).parent
rng = np.random.default_rng(12)
W, H = 1280, 720
K = np.array([[950.0, 0, 640], [0, 950.0, 360], [0, 0, 1]])
DIST = np.array([-0.08, 0.03, 0, 0, 0])
MM_PX = 0.5


def render(plane, rvec, tvec, bg=(60, 60, 60)):
    R, _ = cv2.Rodrigues(rvec)
    Hp = K @ np.c_[R[:, :2], tvec] @ np.diag([MM_PX, MM_PX, 1.0])
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    und = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2), K, DIST, P=K).reshape(-1, 2)
    uh = np.c_[und, np.ones(len(und))] @ np.linalg.inv(Hp).T
    mx = (uh[:, 0] / uh[:, 2]).reshape(H, W).astype(np.float32)
    my = (uh[:, 1] / uh[:, 2]).reshape(H, W).astype(np.float32)
    return cv2.remap(plane, mx, my, cv2.INTER_LINEAR, borderValue=bg)


def look_at(cam_pos, target, up=(0, 1, 0)):
    """Rotation/translation of a camera at cam_pos looking at target (world -> camera)."""
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return cv2.Rodrigues(R)[0], (-R @ cam_pos).reshape(3, 1)


def wall(markers):
    """Gallery wall in mm (x right, y down in image coords), with markers centred at given mm."""
    Wmm, Hmm = 2400, 1000
    img = np.full((int(Hmm / MM_PX), int(Wmm / MM_PX), 3), (205, 215, 222), np.uint8)
    tex = cv2.resize(rng.normal(0, 5, (img.shape[0] // 10, img.shape[1] // 10, 3)), img.shape[1::-1])
    img = np.clip(img + tex, 0, 255).astype(np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for mid, (cx, cy) in markers.items():
        s = int(80 / MM_PX)
        q = int(12 / MM_PX)
        m = cv2.aruco.generateImageMarker(d, mid, s)
        x0, y0 = int(cx / MM_PX) - s // 2, int(cy / MM_PX) - s // 2
        img[y0 - q:y0 + s + q, x0 - q:x0 + s + q] = 255
        img[y0:y0 + s, x0:x0 + s] = m[..., None]
        cv2.rectangle(img, (x0 - q - 60, y0 - q - 120), (x0 + s + q + 60, y0 - q - 20), (60, 90, 120), -1)  # a 'painting'
    return img


if __name__ == "__main__":
    (OUT / "calib").mkdir(exist_ok=True)
    sq = int(25 / MM_PX)
    board = np.full((9 * sq, 12 * sq, 3), 255, np.uint8)
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                board[int((r + 1) * sq):int((r + 2) * sq), int((c + 1) * sq):int((c + 2) * sq)] = 0
    bc = np.array([6 * 25, 4.5 * 25, 0.0])
    for i in range(12):
        pos = bc + np.array([rng.uniform(-150, 150), rng.uniform(-120, 120), -rng.uniform(380, 520)])
        rv, tv = look_at(pos, bc + np.r_[rng.uniform(-30, 30, 2), 0])
        cv2.imwrite(str(OUT / "calib" / f"chess_{i:02d}.jpg"), render(board, rv, tv), [cv2.IMWRITE_JPEG_QUALITY, 93])

    markers = {3: (400, 520), 11: (1200, 520), 25: (2000, 520)}
    plane = wall(markers)
    N, fps = 120, 20
    vw = cv2.VideoWriter(str(OUT / "tour.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    gt = []
    for k in range(N):
        u = k / (N - 1)
        x = 250 + u * 1900
        pos = np.array([x + 40 * np.sin(6 * u), 520 + 30 * np.sin(9 * u), -rng.uniform(0, 8) - 750 + 150 * np.sin(3 * u)])
        target = np.array([x + 250, 520, 0])
        rv, tv = look_at(pos, target)
        f = render(plane, rv, tv)
        vw.write(np.clip(f + rng.normal(0, 3, f.shape), 0, 255).astype(np.uint8))
        gt.append({"rvec": rv.ravel().tolist(), "tvec": tv.ravel().tolist()})
    vw.release()
    json.dump({"markers_mm": {str(k): v for k, v in markers.items()}, "frames": gt}, open(OUT / "tour_gt.json", "w"))
    print("wrote 12 calibration shots, tour.mp4 and tour_gt.json")
