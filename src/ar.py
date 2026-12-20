"""Marker-based AR: ArUco detection -> solvePnP pose -> 3D-anchored overlays."""
import numpy as np
import cv2


def make_detector(dict_name="DICT_4X4_50"):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, p)


def marker_object_points(size):
    """Marker corners in its own frame (z=0 plane), same order as ArUco: TL, TR, BR, BL."""
    s = size / 2
    return np.float32([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])


def estimate_poses(frame, detector, K, dist, size):
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    poses = {}
    if ids is None or len(ids) == 0:
        return poses
    obj = marker_object_points(size)
    for c, i in zip(corners, np.asarray(ids).ravel()):
        img_pts = np.asarray(c, np.float32).reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            err = np.linalg.norm(cv2.projectPoints(obj, rvec, tvec, K, dist)[0].reshape(4, 2) - img_pts, axis=1).mean()
            poses[int(i)] = {"rvec": rvec, "tvec": tvec, "corners": img_pts, "reproj_px": float(err)}
    return poses


class PoseSmoother:
    """Exponential smoothing of each marker's pose to reduce jitter."""

    def __init__(self, alpha=0.6):
        self.alpha, self.state = alpha, {}

    def __call__(self, poses):
        out = {}
        for i, p in poses.items():
            if i in self.state:
                r0, t0 = self.state[i]
                p = dict(p, rvec=self.alpha * p["rvec"] + (1 - self.alpha) * r0,
                         tvec=self.alpha * p["tvec"] + (1 - self.alpha) * t0)
            self.state[i] = (p["rvec"], p["tvec"])
            out[i] = p
        for i in list(self.state):
            if i not in poses:
                del self.state[i]
        return out


def info_card(title, lines, color, w=600, h=300):
    card = np.full((h, w, 3), 250, np.uint8)
    cv2.rectangle(card, (0, 0), (w, 70), tuple(int(c) for c in color), -1)
    cv2.putText(card, title, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    for k, ln in enumerate(lines):
        cv2.putText(card, ln, (20, 125 + 55 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    cv2.rectangle(card, (0, 0), (w - 1, h - 1), tuple(int(c) for c in color), 6)
    return card


def draw_overlay(frame, pose, K, dist, size, exhibit):
    out = frame
    r, t = pose["rvec"], pose["tvec"]
    # 1) 3D wireframe cube standing on the marker
    s = size / 2
    cube = np.float32([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0],
                       [-s, -s, size], [s, -s, size], [s, s, size], [-s, s, size]])
    p = cv2.projectPoints(cube, r, t, K, dist)[0].reshape(-1, 2).astype(int)
    col = tuple(int(c) for c in exhibit["color"])
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        cv2.line(out, tuple(p[a]), tuple(p[b]), col, 3, cv2.LINE_AA)
    cv2.drawFrameAxes(out, K, dist, r, t, size * 0.6, 3)
    # 2) info card anchored on the wall plane, to the right of the marker
    card = info_card(exhibit["title"], exhibit["lines"], exhibit["color"])
    ch, cw = card.shape[:2]
    W = size * 2.6
    Hh = W * ch / cw
    x0 = s + size * 0.25
    plane = np.float32([[x0, Hh / 2, 0], [x0 + W, Hh / 2, 0], [x0 + W, -Hh / 2, 0], [x0, -Hh / 2, 0]])
    dst = cv2.projectPoints(plane, r, t, K, dist)[0].reshape(4, 2).astype(np.float32)
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]]), dst)
    warped = cv2.warpPerspective(card, Hm, frame.shape[1::-1])
    mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), Hm, frame.shape[1::-1])
    blend = cv2.addWeighted(out, 0.15, warped, 0.85, 0)
    out[mask > 0] = blend[mask > 0]
    dist_m = float(np.linalg.norm(t)) / 1000
    cv2.putText(out, f"{dist_m:.2f} m", tuple(p[4] + [0, -10]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    return out
