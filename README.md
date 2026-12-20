# AR Museum & Campus Exhibit Guide

Point a camera at a printed marker next to a museum exhibit or a campus building and an information card appears, anchored to the wall in 3D, together with a 3D box and axes showing the estimated pose. Each marker id triggers different content, so one app can guide a whole tour.

![demo](results/demo.jpg)

*Two frames from the simulated gallery tour: each exhibit's card stays glued to the wall as the camera moves.*

## Result
Calibration RMS **0.08 px** · markers detected in **148/153** frames where they were in view · pose accuracy against ground truth: median translation error **1.8 mm** and rotation error **0.38°** at 0.6–0.9 m distance · mean reprojection error 0.10 px.

## Pipeline
1. **One-time camera calibration** from chessboard photos (`calibrate.py`) → intrinsics K and lens distortion.
2. **ArUco marker detection** (`DICT_4X4_50`) with sub-pixel corner refinement.
3. **solvePnP** (`SOLVEPNP_IPPE_SQUARE`, made for square markers) → marker pose (rotation + translation in mm).
4. Light **pose smoothing** across frames to reduce jitter.
5. **Rendering**: a 3D wireframe cube and axes with `projectPoints`, and a 2D info card placed in 3D on the wall plane beside the marker (projected corners → homography → `warpPerspective`), plus the distance to the exhibit.
6. Stretch goal: **multiple markers**, each mapped to its own content in `exhibits.json`.

## How to run
```bash
git clone https://github.com/<username>/ar-guide
cd ar-guide
pip install -r requirements.txt
python samples/make_samples.py                         # calibration shots + simulated tour video
python calibrate.py --images samples/calib/ --output calib.json
python ar_guide.py --input samples/tour.mp4 --output results/tour_ar.mp4
python evaluate.py                                     # pose error vs ground truth
python ar_guide.py --input 0 --show                    # live webcam (calibrate your webcam first)
```

## Adding exhibits
Generate markers with `cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), ID, 400)`, print them, measure the printed side length, and set `marker_size_mm` in `exhibits.json`. Add an entry per id with a title, lines of text and a colour.

## Project structure
```
ar_guide.py / evaluate.py  CLI and pose evaluation
calibrate.py               chessboard calibration
src/ar.py                  detection, solvePnP, smoothing, 3D overlays and wall-anchored cards
src/calibration.py         calibration helpers
exhibits.json              marker id -> content
samples/make_samples.py    renders calibration shots and a camera tour past three markers
```

## What I learned
Getting the coordinate frames right was most of the work: OpenCV's camera looks down +z with y pointing down, while the marker's y points up, and a sign error flips every overlay. With a calibrated camera, a single 8 cm marker gives millimetre-level position, which is far more than an AR overlay needs.

## Built with
Python · OpenCV (aruco, calib3d) · NumPy — CSE381 Computer Vision, MSA University
