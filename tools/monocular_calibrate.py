import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="SpatialSketch monocular camera calibration"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--columns", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square-mm", type=float, default=22.0)
    parser.add_argument("--output", default="camera_intrinsics.json")
    parser.add_argument("--min-images", type=int, default=12)
    parser.add_argument("--max-view-error", type=float, default=2.0)

    return parser.parse_args()


def detect_corners(image, pattern):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if hasattr(cv2, "findChessboardCornersSB"):
        flags = (
            cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_EXHAUSTIVE
            | cv2.CALIB_CB_ACCURACY
        )

        try:
            found, corners = cv2.findChessboardCornersSB(
                gray,
                pattern,
                flags=flags,
            )

            if found and corners is not None:
                return corners.astype(np.float32), gray

        except cv2.error:
            pass

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    found, corners = cv2.findChessboardCorners(
        gray,
        pattern,
        flags=flags,
    )

    if not found or corners is None:
        return None, gray

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.001,
    )

    refined = cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        criteria,
    )

    return refined.astype(np.float32), gray


def calculate_view_error(
    object_points,
    image_points,
    rvec,
    tvec,
    camera_matrix,
    distortion,
):
    projected, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        camera_matrix,
        distortion,
    )

    difference = (
        projected.reshape(-1, 2)
        - image_points.reshape(-1, 2)
    )

    return float(
        np.sqrt(
            np.mean(
                np.sum(difference * difference, axis=1)
            )
        )
    )


def calibrate(active, object_template, image_size):
    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        150,
        1e-7,
    )

    object_points = [
        object_template.copy()
        for _ in active
    ]

    image_points = [
        item["corners"]
        for item in active
    ]

    camera_matrix = cv2.initCameraMatrix2D(
        object_points,
        image_points,
        image_size,
    )
    distortion = np.zeros((5, 1), dtype=np.float64)

    result = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        camera_matrix,
        distortion,
        flags=(
            cv2.CALIB_USE_INTRINSIC_GUESS
            | cv2.CALIB_FIX_K3
        ),
        criteria=criteria,
    )

    rms, matrix, distortion, rvecs, tvecs = result

    errors = [
        calculate_view_error(
            object_points[index],
            image_points[index],
            rvecs[index],
            tvecs[index],
            matrix,
            distortion,
        )
        for index in range(len(active))
    ]

    return rms, matrix, distortion, errors


def main():
    args = parse_args()

    folder = Path(args.input)
    pattern = (args.columns, args.rows)

    if not folder.is_dir():
        raise SystemExit(f"Input folder not found: {folder}")

    if args.columns < 3 or args.rows < 3:
        raise SystemExit("Checkerboard dimensions must be at least 3 × 3.")

    if args.square_mm <= 0:
        raise SystemExit("Square size must be positive.")

    object_template = np.zeros(
        (args.rows * args.columns, 3),
        dtype=np.float32,
    )

    object_template[:, :2] = (
        np.mgrid[0:args.columns, 0:args.rows]
        .T.reshape(-1, 2)
        - args.square_mm
    )

    accepted = []
    rejected = []
    image_size = None

    for path in sorted(folder.glob("checker_*")):
        if path.suffix.lower() not in {
            ".png",
            ".jpg",
            ".jpeg",
        }:
            continue

        image = cv2.imread(str(path))

        if image is None:
            rejected.append({
                "file": path.name,
                "reason": "Unreadable image",
            })
            continue

        height, width = image.shape[:2]
        current_size = (width, height)

        if image_size is None:
            image_size = current_size

        if current_size != image_size:
            rejected.append({
                "file": path.name,
                "reason": "Image resolution mismatch",
            })
            continue

        corners, _ = detect_corners(image, pattern)

        if corners is None:
            rejected.append({
                "file": path.name,
                "reason": "Checkerboard not detected",
            })
            continue

        accepted.append({
            "file": path.name,
            "corners": corners,
        })

        preview = image.copy()
        cv2.drawChessboardCorners(
            preview,
            pattern,
            corners,
            True,
        )

        preview_path = folder / f"detected_{path.name}"
        cv2.imwrite(str(preview_path), preview)

        print(f"Accepted: {path.name}")

    if image_size is None:
        raise SystemExit("No valid calibration images were found.")

    if len(accepted) < args.min_images:
        raise SystemExit(
            f"Only {len(accepted)} valid images. "
            f"At least {args.min_images} are required."
        )

    # Iteratively reject high-error views while retaining enough samples.
    active = list(accepted)
    removed = []

    while True:
        rms, matrix, distortion, errors = calibrate(
            active,
            object_template,
            image_size,
        )

        worst_index = int(np.argmax(errors))
        worst_error = errors[worst_index]

        median_error = float(np.median(errors))
        mad = float(
            np.median(
                np.abs(np.asarray(errors) - median_error)
            )
        )

        threshold = max(
            args.max_view_error,
            median_error + 3.0 * 1.4826 * mad,
        )

        if (
            worst_error > threshold
            and len(active) > args.min_images
        ):
            removed_item = active.pop(worst_index)

            removed.append({
                "file": removed_item["file"],
                "reprojectionErrorPx": worst_error,
            })

            print(
                f"Rejected high-error view: "
                f"{removed_item['file']} ({worst_error:.3f}px)"
            )
            continue

        break

    fx = float(matrix[0, 0])
    fy = float(matrix[1, 1])
    cx = float(matrix[0, 2])
    cy = float(matrix[1, 2])

    fov_x = float(
        np.degrees(
            2 * np.arctan(image_size[0] / (2 * fx))
        )
    )

    fov_y = float(
        np.degrees(
            2 * np.arctan(image_size[1] / (2 * fy))
        )
    )

    result = {
        "version": 1,
        "cameraModel": "pinhole",
        "imageWidth": image_size[0],
        "imageHeight": image_size[1],
        "checkerboard": {
            "innerCornersColumns": args.columns,
            "innerCornersRows": args.rows,
            "squareSizeMm": args.square_mm,
        },
        "cameraMatrix": matrix.tolist(),
        "distortionCoefficients": distortion.reshape(-1).tolist(),
        "focalLengthPx": {
            "fx": fx,
            "fy": fy,
        },
        "principalPointPx": {
            "cx": cx,
            "cy": cy,
        },
        "fieldOfViewDegrees": {
            "horizontal": fov_x,
            "vertical": fov_y,
        },
        "rmsReprojectionErrorPx": float(rms),
        "meanViewErrorPx": float(np.mean(errors)),
        "medianViewErrorPx": float(np.median(errors)),
        "maxViewErrorPx": float(np.max(errors)),
        "acceptedImages": [
            {
                "file": item["file"],
                "reprojectionErrorPx": float(error),
            }
            for item, error in zip(active, errors)
        ],
        "rejectedImages": rejected + removed,
    }

    output_path = Path(args.output)
    output_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nMONOCULAR CALIBRATION COMPLETE")
    print(f"Resolution: {image_size[0]} × {image_size[1]}")
    print(f"Accepted views: {len(active)}")
    print(f"Rejected views: {len(rejected) + len(removed)}")
    print(f"RMS reprojection error: {rms:.4f}px")
    print(f"fx: {fx:.2f}px")
    print(f"fy: {fy:.2f}px")
    print(f"cx: {cx:.2f}px")
    print(f"cy: {cy:.2f}px")
    print(f"Horizontal FOV: {fov_x:.2f}°")
    print(f"Vertical FOV: {fov_y:.2f}°")
    print(f"Saved: {output_path.resolve()}")


if __name__ == "__main__":
    main()