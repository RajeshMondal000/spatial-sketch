
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="SpatialSketch stereo camera calibration"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Folder containing paired checkerboard PNG images",
    )

    parser.add_argument(
        "--columns",
        type=int,
        default=None,
        help="Inner checkerboard corner columns",
    )

    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Inner checkerboard corner rows",
    )

    parser.add_argument(
        "--square-mm",
        type=float,
        default=None,
        help="Physical checkerboard square size in millimetres",
    )

    parser.add_argument(
        "--min-pairs",
        type=int,
        default=10,
        help="Minimum valid image pairs",
    )

    return parser.parse_args()


def load_configuration(input_dir, args):
    config_path = input_dir / "stereo_config.json"

    config = {}

    if config_path.exists():
        try:
            config = json.loads(
                config_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"Could not read stereo_config.json: {error}"
            )

    columns = (
        args.columns
        if args.columns is not None
        else int(config.get("innerCornersColumns", 9))
    )

    rows = (
        args.rows
        if args.rows is not None
        else int(config.get("innerCornersRows", 6))
    )

    square_mm = (
        args.square_mm
        if args.square_mm is not None
        else float(config.get("squareSizeMm", 25))
    )

    if columns < 3 or rows < 3 or square_mm <= 0:
        raise ValueError("Invalid checkerboard configuration.")

    return columns, rows, square_mm, config


def find_corners(gray, pattern_size):
    """
    Detect the inner checkerboard corners.

    Prefer findChessboardCornersSB, with classic
    findChessboardCorners as a fallback.
    """

    if hasattr(cv2, "findChessboardCornersSB"):
        flags = (
            getattr(cv2, "CALIB_CB_NORMALIZE_IMAGE", 0)
            | getattr(cv2, "CALIB_CB_EXHAUSTIVE", 0)
            | getattr(cv2, "CALIB_CB_ACCURACY", 0)
        )

        try:
            found, corners = cv2.findChessboardCornersSB(
                gray,
                pattern_size,
                flags=flags,
            )

            if found and corners is not None:
                return True, corners.astype(np.float32)

        except cv2.error:
            pass

    classic_flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    found, corners = cv2.findChessboardCorners(
        gray,
        pattern_size,
        flags=classic_flags,
    )

    if not found or corners is None:
        return False, None

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.001,
    )

    corners = cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        criteria,
    )

    return True, corners.astype(np.float32)


def main():
    args = parse_arguments()

    input_dir = Path(args.input).expanduser().resolve()

    if not input_dir.is_dir():
        raise SystemExit(
            f"Input folder does not exist: {input_dir}"
        )

    columns, rows, square_mm, config = load_configuration(
        input_dir,
        args,
    )

    pattern_size = (columns, rows)

    # Construct checkerboard points in millimetres.
    object_template = np.zeros(
        (rows * columns, 3),
        dtype=np.float32,
    )

    object_template[:, :2] = (
        np.mgrid[0:columns, 0:rows]
        .T.reshape(-1, 2)
        * square_mm
    )

    cam1_files = sorted(
        input_dir.glob("pair_*_cam1.png")
    )

    if not cam1_files:
        raise SystemExit(
            "No pair_*_cam1.png files found."
        )

    object_points = []
    image_points_1 = []
    image_points_2 = []

    image_size = None

    used_pairs = []
    skipped_pairs = []

    print("\nSpatialSketch Stereo Calibration")
    print("--------------------------------")
    print(f"Input folder: {input_dir}")
    print(f"Board inner corners: {columns} × {rows}")
    print(f"Square size: {square_mm:.2f} mm")
    print()

    for cam1_file in cam1_files:
        match = re.fullmatch(
            r"pair_(\d+)_cam1",
            cam1_file.stem,
        )

        if not match:
            continue

        pair_id = match.group(1)

        cam2_file = input_dir / f"pair_{pair_id}_cam2.png"

        if not cam2_file.exists():
            skipped_pairs.append(pair_id)
            print(f"[SKIP] Pair {pair_id}: Camera 2 image missing")
            continue

        image_1 = cv2.imread(
            str(cam1_file),
            cv2.IMREAD_COLOR,
        )

        image_2 = cv2.imread(
            str(cam2_file),
            cv2.IMREAD_COLOR,
        )

        if image_1 is None or image_2 is None:
            skipped_pairs.append(pair_id)
            print(f"[SKIP] Pair {pair_id}: Image could not be read")
            continue

        if image_1.shape[:2] != image_2.shape[:2]:
            skipped_pairs.append(pair_id)
            print(
                f"[SKIP] Pair {pair_id}: Camera resolutions differ"
            )
            continue

        height, width = image_1.shape[:2]
        current_size = (width, height)

        if image_size is None:
            image_size = current_size

        elif current_size != image_size:
            skipped_pairs.append(pair_id)
            print(
                f"[SKIP] Pair {pair_id}: Inconsistent image size"
            )
            continue

        gray_1 = cv2.cvtColor(
            image_1,
            cv2.COLOR_BGR2GRAY,
        )

        gray_2 = cv2.cvtColor(
            image_2,
            cv2.COLOR_BGR2GRAY,
        )

        found_1, corners_1 = find_corners(
            gray_1,
            pattern_size,
        )

        found_2, corners_2 = find_corners(
            gray_2,
            pattern_size,
        )

        if not found_1 or not found_2:
            skipped_pairs.append(pair_id)
            print(
                f"[SKIP] Pair {pair_id}: Checkerboard not detected in both cameras"
            )
            continue

        object_points.append(
            object_template.copy()
        )

        image_points_1.append(corners_1)
        image_points_2.append(corners_2)

        used_pairs.append(pair_id)

        print(f"[OK] Pair {pair_id}")

    print()
    print(f"Valid pairs: {len(used_pairs)}")
    print(f"Skipped pairs: {len(skipped_pairs)}")

    if len(used_pairs) < args.min_pairs:
        raise SystemExit(
            f"Need at least {args.min_pairs} valid pairs. "
            "Capture more diverse checkerboard positions."
        )

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-6,
    )

    print("\nCalibrating Camera 1...")

    rms_1, camera_matrix_1, distortion_1, _, _ = (
        cv2.calibrateCamera(
            object_points,
            image_points_1,
            image_size,
            None,
            None,
        )
    )

    print("Calibrating Camera 2...")

    rms_2, camera_matrix_2, distortion_2, _, _ = (
        cv2.calibrateCamera(
            object_points,
            image_points_2,
            image_size,
            None,
            None,
        )
    )

    print("Calibrating stereo geometry...")

    stereo_rms, camera_matrix_1, distortion_1, camera_matrix_2, distortion_2, rotation, translation, essential, fundamental = (
        cv2.stereoCalibrate(
            object_points,
            image_points_1,
            image_points_2,
            camera_matrix_1,
            distortion_1,
            camera_matrix_2,
            distortion_2,
            image_size,
            criteria=criteria,
            flags=cv2.CALIB_FIX_INTRINSIC,
        )
    )

    print("Calculating rectification parameters...")

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        camera_matrix_1,
        distortion_1,
        camera_matrix_2,
        distortion_2,
        image_size,
        rotation,
        translation,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    baseline_mm = float(
        np.linalg.norm(translation)
    )

    fx1 = float(camera_matrix_1[0, 0])
    fy1 = float(camera_matrix_1[1, 1])

    fx2 = float(camera_matrix_2[0, 0])
    fy2 = float(camera_matrix_2[1, 1])

    output_npz = input_dir / "stereo_calibration.npz"
    output_json = input_dir / "stereo_calibration.json"

    np.savez_compressed(
        output_npz,

        cameraMatrix1=camera_matrix_1,
        distCoeffs1=distortion_1,

        cameraMatrix2=camera_matrix_2,
        distCoeffs2=distortion_2,

        R=rotation,
        T=translation,
        E=essential,
        F=fundamental,

        R1=R1,
        R2=R2,

        P1=P1,
        P2=P2,
        Q=Q,

        imageSize=np.array(image_size),

        roi1=np.array(roi1),
        roi2=np.array(roi2),
    )

    result = {
        "imageWidth": image_size[0],
        "imageHeight": image_size[1],

        "board": {
            "innerCornersColumns": columns,
            "innerCornersRows": rows,
            "squareSizeMm": square_mm,
        },

        "camera1": {
            "cameraMatrix": camera_matrix_1.tolist(),
            "distortionCoefficients": distortion_1.tolist(),
            "fx": fx1,
            "fy": fy1,
            "rms": float(rms_1),
        },

        "camera2": {
            "cameraMatrix": camera_matrix_2.tolist(),
            "distortionCoefficients": distortion_2.tolist(),
            "fx": fx2,
            "fy": fy2,
            "rms": float(rms_2),
        },

        "stereo": {
            "rotation": rotation.tolist(),
            "translationMm": translation.tolist(),
            "essentialMatrix": essential.tolist(),
            "fundamentalMatrix": fundamental.tolist(),
            "baselineMm": baseline_mm,
            "rms": float(stereo_rms),
        },

        "rectification": {
            "R1": R1.tolist(),
            "R2": R2.tolist(),
            "P1": P1.tolist(),
            "P2": P2.tolist(),
            "Q": Q.tolist(),
            "validRoi1": list(roi1),
            "validRoi2": list(roi2),
        },

        "capture": {
            "validPairs": len(used_pairs),
            "skippedPairs": skipped_pairs,
            "usedPairIds": used_pairs,
        },

        "nominalBaselineMm": config.get(
            "nominalBaselineMm",
            160.7,
        ),
    }

    output_json.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nCalibration completed.")
    print("----------------------")
    print(f"Image size: {image_size}")
    print(f"Camera 1 RMS: {rms_1:.4f} px")
    print(f"Camera 2 RMS: {rms_2:.4f} px")
    print(f"Stereo RMS: {stereo_rms:.4f} px")
    print(f"Estimated baseline: {baseline_mm:.2f} mm")
    print()
    print(f"NPZ output: {output_npz}")
    print(f"JSON output: {output_json}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, cv2.error) as error:
        print(f"\nCalibration error: {error}")
        sys.exit(1)
