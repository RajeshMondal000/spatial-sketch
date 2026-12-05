
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np


TRANSFORMS = ("none", "horizontal", "vertical", "both")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quality-controlled SpatialSketch stereo calibration"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--columns", type=int, default=None)
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--square-mm", type=float, default=None)
    parser.add_argument("--expected-baseline-mm", type=float, default=None)

    parser.add_argument(
        "--baseline-tolerance",
        type=float,
        default=0.35,
    )

    parser.add_argument("--min-pairs", type=int, default=10)

    parser.add_argument(
        "--min-corner-spacing",
        type=float,
        default=8.0,
    )

    parser.add_argument(
        "--min-board-area",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--max-view-error",
        type=float,
        default=2.5,
    )

    parser.add_argument(
        "--max-pair-error",
        type=float,
        default=4.0,
    )

    parser.add_argument(
        "--max-stereo-rms",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--camera2-transform",
        choices=("auto",) + TRANSFORMS,
        default="auto",
    )

    return parser.parse_args()


def read_config(folder, args):
    config_path = folder / "stereo_config.json"

    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.exists()
        else {}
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

    square = (
        args.square_mm
        if args.square_mm is not None
        else float(config.get("squareSizeMm", 22))
    )

    baseline = (
        args.expected_baseline_mm
        if args.expected_baseline_mm is not None
        else config.get("nominalBaselineMm")
    )

    if columns < 3 or rows < 3 or square <= 0:
        raise ValueError(
            "Invalid checkerboard dimensions or square size."
        )

    if baseline is None or float(baseline) <= 0:
        raise ValueError(
            "Set nominalBaselineMm in stereo_config.json "
            "or pass --expected-baseline-mm."
        )

    return columns, rows, square, float(baseline), config


def transform_image(image, mode):
    transformations = {
        "none": lambda value: value,
        "horizontal": lambda value: cv2.flip(value, 1),
        "vertical": lambda value: cv2.flip(value, 0),
        "both": lambda value: cv2.flip(value, -1),
    }

    return transformations[mode](image)


def detect_corners(gray, pattern):
    """Prefer the more robust SB detector, then use classic detection."""

    if hasattr(cv2, "findChessboardCornersSB"):
        flags = (
            cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_EXHAUSTIVE
            | cv2.CALIB_CB_ACCURACY
        )

        try:
            found, points = cv2.findChessboardCornersSB(
                gray,
                pattern,
                flags=flags,
            )

            if found and points is not None:
                return points.astype(np.float32), "SB"

        except cv2.error:
            pass

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    found, points = cv2.findChessboardCorners(
        gray,
        pattern,
        flags=flags,
    )

    if not found or points is None:
        return None, "failed"

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.001,
    )

    points = cv2.cornerSubPix(
        gray,
        points,
        (11, 11),
        (-1, -1),
        criteria,
    )

    return points.astype(np.float32), "classic"


def corner_metrics(corners, columns, rows, image_size):
    grid = corners.reshape(rows, columns, 2)

    dx = np.linalg.norm(
        np.diff(grid, axis=1),
        axis=2,
    ).ravel()

    dy = np.linalg.norm(
        np.diff(grid, axis=0),
        axis=2,
    ).ravel()

    spacing = np.concatenate((dx, dy))

    area = (
        np.ptp(grid[:, :, 0])
        * np.ptp(grid[:, :, 1])
        / float(image_size[0] * image_size[1])
    )

    return (
        float(np.min(spacing)),
        float(np.median(spacing)),
        float(area),
    )


def make_object_points(columns, rows, square_size):
    points = np.zeros(
        (rows * columns, 3),
        dtype=np.float32,
    )

    points[:, :2] = (
        np.mgrid[0:columns, 0:rows]
        .T.reshape(-1, 2)
        * square_size
    )

    return points


def reprojection_error(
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

    delta = (
        projected.reshape(-1, 2)
        - image_points.reshape(-1, 2)
    )

    return float(
        np.sqrt(np.mean(np.sum(delta * delta, axis=1)))
    )


def calibrate_camera(
    samples,
    key,
    image_size,
    object_points,
    min_pairs,
    max_view_error,
):
    active = list(range(len(samples)))
    removed = []

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        150,
        1e-7,
    )

    while True:
        objects = [
            object_points.copy()
            for _ in active
        ]

        images = [
            samples[index][key]
            for index in active
        ]

        rms, matrix, distortion, rvecs, tvecs = (
            cv2.calibrateCamera(
                objects,
                images,
                image_size,
                np.eye(3, dtype=np.float64),
                np.zeros((1, 5), dtype=np.float64),
                flags=cv2.CALIB_FIX_K3,
                criteria=criteria,
            )
        )

        errors = [
            reprojection_error(
                object_points,
                images[j],
                rvecs[j],
                tvecs[j],
                matrix,
                distortion,
            )
            for j in range(len(active))
        ]

        median_error = float(np.median(errors))

        mad = float(
            np.median(
                np.abs(np.asarray(errors) - median_error)
            )
        )

        threshold = max(
            max_view_error,
            median_error + 3.0 * 1.4826 * mad,
        )

        worst = int(np.argmax(errors))

        if (
            errors[worst] > threshold
            and len(active) > min_pairs
        ):
            index = active.pop(worst)

            removed.append({
                "pairId": samples[index]["id"],
                "reprojectionPx": errors[worst],
            })

            continue

        return {
            "active": active,
            "removed": removed,
            "rms": float(rms),
            "K": matrix,
            "D": distortion,
            "errors": errors,
        }


def reorder_corners(corners, columns, rows, order):
    grid = corners.reshape(rows, columns, 2)

    if order == "rotate180":
        grid = grid[::-1, ::-1, :]

    return np.ascontiguousarray(
        grid.reshape(-1, 1, 2)
    )


def pair_stereo_error(
    sample,
    object_points,
    K1,
    D1,
    K2,
    D2,
    rotation,
    translation,
):
    ok, rv1, tv1 = cv2.solvePnP(
        object_points,
        sample["p1"],
        K1,
        D1,
    )

    if not ok:
        return float("inf")

    projected1, _ = cv2.projectPoints(
        object_points,
        rv1,
        tv1,
        K1,
        D1,
    )

    board_rotation, _ = cv2.Rodrigues(rv1)

    camera2_rotation = rotation @ board_rotation

    camera2_translation = (
        rotation @ tv1.reshape(3, 1)
        + translation.reshape(3, 1)
    )

    rv2, _ = cv2.Rodrigues(camera2_rotation)

    projected2, _ = cv2.projectPoints(
        object_points,
        rv2,
        camera2_translation,
        K2,
        D2,
    )

    delta1 = (
        projected1.reshape(-1, 2)
        - sample["p1"].reshape(-1, 2)
    )

    delta2 = (
        projected2.reshape(-1, 2)
        - sample["p2_active"].reshape(-1, 2)
    )

    squared_errors = np.concatenate((
        np.sum(delta1 * delta1, axis=1),
        np.sum(delta2 * delta2, axis=1),
    ))

    return float(np.sqrt(np.mean(squared_errors)))


def fit_stereo(
    samples,
    active,
    K1,
    D1,
    K2,
    D2,
    image_size,
    object_points,
    mode,
    min_pairs,
    max_pair_error,
):
    current = list(active)
    removed = []

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        150,
        1e-7,
    )

    flags = (
        cv2.CALIB_FIX_INTRINSIC
        if mode == "fixed"
        else cv2.CALIB_USE_INTRINSIC_GUESS
    )

    while True:
        result = cv2.stereoCalibrate(
            [
                object_points.copy()
                for _ in current
            ],
            [
                samples[i]["p1"]
                for i in current
            ],
            [
                samples[i]["p2_active"]
                for i in current
            ],
            K1.copy(),
            D1.copy(),
            K2.copy(),
            D2.copy(),
            image_size,
            criteria=criteria,
            flags=flags,
        )

        (
            rms,
            camera_matrix1,
            distortion1,
            camera_matrix2,
            distortion2,
            rotation,
            translation,
            essential,
            fundamental,
        ) = result

        errors = [
            pair_stereo_error(
                samples[i],
                object_points,
                camera_matrix1,
                distortion1,
                camera_matrix2,
                distortion2,
                rotation,
                translation,
            )
            for i in current
        ]

        median_error = float(np.median(errors))

        spread = float(
            np.median(
                np.abs(np.asarray(errors) - median_error)
            )
        )

        threshold = max(
            max_pair_error,
            median_error + 3.0 * 1.4826 * spread,
        )

        worst = int(np.argmax(errors))

        if (
            errors[worst] > threshold
            and len(current) > min_pairs
        ):
            index = current.pop(worst)

            removed.append({
                "pairId": samples[index]["id"],
                "reprojectionPx": errors[worst],
            })

            continue

        return {
            "active": current,
            "removed": removed,
            "rms": float(rms),
            "K1": camera_matrix1,
            "D1": distortion1,
            "K2": camera_matrix2,
            "D2": distortion2,
            "R": rotation,
            "T": translation,
            "E": essential,
            "F": fundamental,
            "medianPairError": median_error,
            "maxPairError": float(max(errors)),
        }


def fov_degrees(width, focal):
    return float(
        np.degrees(
            2.0 * np.arctan(width / (2.0 * focal))
        )
    )


def euler_xyz(rotation):
    sy = math.sqrt(
        rotation[0, 0] ** 2
        + rotation[1, 0] ** 2
    )

    if sy >= 1e-6:
        angles = (
            math.atan2(rotation[2, 1], rotation[2, 2]),
            math.atan2(-rotation[2, 0], sy),
            math.atan2(rotation[1, 0], rotation[0, 0]),
        )
    else:
        angles = (
            math.atan2(-rotation[1, 2], rotation[1, 1]),
            math.atan2(-rotation[2, 0], sy),
            0.0,
        )

    return [
        float(np.degrees(value))
        for value in angles
    ]


def json_safe(value):
    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    return value


def load_pair_set(
    folder,
    transform,
    columns,
    rows,
    min_spacing,
    min_area,
    diagnostics,
):
    image_size = None
    samples = []

    pattern = (columns, rows)

    for file1 in sorted(
        folder.glob("pair_*_cam1.png")
    ):
        match = re.fullmatch(
            r"pair_(\d+)_cam1",
            file1.stem,
        )

        if not match:
            continue

        pair_id = match.group(1)

        file2 = folder / f"pair_{pair_id}_cam2.png"

        image1 = cv2.imread(str(file1))
        image2_raw = (
            cv2.imread(str(file2))
            if file2.exists()
            else None
        )

        if image1 is None or image2_raw is None:
            diagnostics.append({
                "pairId": pair_id,
                "transform": transform,
                "accepted": False,
                "reason": "missing or unreadable image",
            })
            continue

        image2 = transform_image(image2_raw, transform)

        if image1.shape[:2] != image2.shape[:2]:
            diagnostics.append({
                "pairId": pair_id,
                "transform": transform,
                "accepted": False,
                "reason": "different image dimensions",
            })
            continue

        height, width = image1.shape[:2]
        current_size = (width, height)

        if image_size is None:
            image_size = current_size
        elif image_size != current_size:
            diagnostics.append({
                "pairId": pair_id,
                "transform": transform,
                "accepted": False,
                "reason": "inconsistent image dimensions",
            })
            continue

        points1, method1 = detect_corners(
            cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY),
            pattern,
        )

        points2, method2 = detect_corners(
            cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY),
            pattern,
        )

        if points1 is None or points2 is None:
            diagnostics.append({
                "pairId": pair_id,
                "transform": transform,
                "accepted": False,
                "reason": "board not found in both cameras",
                "cam1Method": method1,
                "cam2Method": method2,
            })
            continue

        q1 = corner_metrics(
            points1, columns, rows, current_size
        )

        q2 = corner_metrics(
            points2, columns, rows, current_size
        )

        minimum_spacing = min(q1[0], q2[0])
        minimum_area = min(q1[2], q2[2])

        reasons = []

        if minimum_spacing < min_spacing:
            reasons.append(
                f"minimum corner spacing {minimum_spacing:.2f}px "
                f"< {min_spacing:.2f}px"
            )

        if minimum_area < min_area:
            reasons.append(
                f"board area ratio {minimum_area:.4f} "
                f"< {min_area:.4f}"
            )

        accepted = not reasons

        diagnostics.append({
            "pairId": pair_id,
            "transform": transform,
            "accepted": accepted,
            "reason": "; ".join(reasons),
            "cam1Method": method1,
            "cam2Method": method2,
            "cam1MinSpacingPx": q1[0],
            "cam2MinSpacingPx": q2[0],
            "cam1MedianSpacingPx": q1[1],
            "cam2MedianSpacingPx": q2[1],
            "cam1BoardAreaRatio": q1[2],
            "cam2BoardAreaRatio": q2[2],
        })

        if accepted:
            samples.append({
                "id": pair_id,
                "p1": points1,
                "p2": points2,
            })

    return samples, image_size


def write_diagnostics(
    folder,
    pair_rows,
    candidate_rows,
    configuration,
    status,
    selected=None,
):
    report = {
        "status": status,
        "configuration": configuration,
        "selectedCandidate": selected,
        "candidates": candidate_rows,
        "pairDiagnostics": pair_rows,
    }

    (folder / "stereo_calibration_diagnostics.json").write_text(
        json.dumps(json_safe(report), indent=2),
        encoding="utf-8",
    )

    csv_path = folder / "stereo_pair_diagnostics.csv"

    keys = list(dict.fromkeys(
        key
        for row in pair_rows
        for key in row.keys()
    ))

    if not keys:
        keys = ["pairId", "accepted", "reason"]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=keys,
        )

        writer.writeheader()
        writer.writerows(pair_rows)


def main():
    args = parse_args()

    folder = Path(args.input).expanduser().resolve()

    if not folder.is_dir():
        raise SystemExit(
            f"Input folder does not exist: {folder}"
        )

    columns, rows, square, expected_baseline, config = (
        read_config(folder, args)
    )

    object_points = make_object_points(
        columns,
        rows,
        square,
    )

    transforms = (
        list(TRANSFORMS)
        if args.camera2_transform == "auto"
        else [args.camera2_transform]
    )

    pair_diagnostics = []
    candidates = []

    print("\nSpatialSketch Stereo Calibration — Quality Controlled")
    print("----------------------------------------------------")
    print(
        f"Checkerboard: {columns} × {rows} inner corners "
        f"| square: {square:.2f} mm"
    )
    print(f"Expected baseline: {expected_baseline:.2f} mm")
    print(
        f"Corner spacing threshold: "
        f"{args.min_corner_spacing:.1f} px"
    )
    print(
        f"Minimum board area ratio: "
        f"{args.min_board_area:.3f}"
    )

    for transform in transforms:
        samples, image_size = load_pair_set(
            folder,
            transform,
            columns,
            rows,
            args.min_corner_spacing,
            args.min_board_area,
            pair_diagnostics,
        )

        print(
            f"\nCamera 2 transform={transform}: "
            f"{len(samples)} quality-approved pairs"
        )

        if (
            image_size is None
            or len(samples) < args.min_pairs
        ):
            candidates.append({
                "transform": transform,
                "status": "insufficient_quality_pairs",
                "pairCount": len(samples),
            })
            continue

        camera1 = calibrate_camera(
            samples,
            "p1",
            image_size,
            object_points,
            args.min_pairs,
            args.max_view_error,
        )

        camera2 = calibrate_camera(
            samples,
            "p2",
            image_size,
            object_points,
            args.min_pairs,
            args.max_view_error,
        )

        common = sorted(
            set(camera1["active"])
            & set(camera2["active"])
        )

        if len(common) < args.min_pairs:
            candidates.append({
                "transform": transform,
                "status": "insufficient_intrinsic_inliers",
                "pairCount": len(common),
            })
            continue

        for order in ("normal", "rotate180"):
            # A symmetric checkerboard can produce a 180-degree
            # corner-order ambiguity. Test both correspondences.
            for sample in samples:
                sample["p2_active"] = reorder_corners(
                    sample["p2"],
                    columns,
                    rows,
                    order,
                )

            for mode in ("fixed", "joint"):
                try:
                    fit = fit_stereo(
                        samples,
                        common,
                        camera1["K"],
                        camera1["D"],
                        camera2["K"],
                        camera2["D"],
                        image_size,
                        object_points,
                        mode,
                        args.min_pairs,
                        args.max_pair_error,
                    )

                except cv2.error as error:
                    candidates.append({
                        "transform": transform,
                        "cornerOrder": order,
                        "mode": mode,
                        "status": "opencv_error",
                        "error": str(error),
                    })
                    continue

                baseline = float(
                    np.linalg.norm(fit["T"])
                )

                baseline_delta = (
                    abs(baseline - expected_baseline)
                    / expected_baseline
                )

                hfov1 = fov_degrees(
                    image_size[0],
                    fit["K1"][0, 0],
                )

                hfov2 = fov_degrees(
                    image_size[0],
                    fit["K2"][0, 0],
                )

                passed = (
                    baseline_delta <= args.baseline_tolerance
                    and fit["rms"] <= args.max_stereo_rms
                    and fit["medianPairError"] <= args.max_pair_error
                )

                summary = {
                    "transform": transform,
                    "cornerOrder": order,
                    "mode": mode,
                    "status": (
                        "passed"
                        if passed
                        else "failed_quality_gate"
                    ),
                    "baselineMm": baseline,
                    "expectedBaselineMm": expected_baseline,
                    "baselineRelativeError": baseline_delta,
                    "stereoRmsPx": fit["rms"],
                    "medianPairReprojectionPx": fit["medianPairError"],
                    "maxPairReprojectionPx": fit["maxPairError"],
                    "camera1RmsPx": camera1["rms"],
                    "camera2RmsPx": camera2["rms"],
                    "camera1FxPx": float(fit["K1"][0, 0]),
                    "camera2FxPx": float(fit["K2"][0, 0]),
                    "camera1HorizontalFovDeg": hfov1,
                    "camera2HorizontalFovDeg": hfov2,
                    "rotationEulerDeg": euler_xyz(fit["R"]),
                    "retainedPairIds": [
                        samples[i]["id"]
                        for i in fit["active"]
                    ],
                    "removedStereoOutliers": fit["removed"],
                    "removedCamera1Views": camera1["removed"],
                    "removedCamera2Views": camera2["removed"],
                    "fit": fit,
                    "samples": samples,
                    "imageSize": image_size,
                    "camera1": camera1,
                    "camera2": camera2,
                }

                candidates.append(summary)

                print(
                    f"  {order:8s} {mode:5s}: "
                    f"baseline={baseline:.1f} mm, "
                    f"stereo RMS={fit['rms']:.3f}px, "
                    f"pair median={fit['medianPairError']:.3f}px, "
                    f"{'PASS' if passed else 'FAIL'}"
                )

    fitted = [
        candidate
        for candidate in candidates
        if "fit" in candidate
    ]

    passing = [
        candidate
        for candidate in fitted
        if candidate["status"] == "passed"
    ]

    candidate_summaries = [
        {
            key: value
            for key, value in candidate.items()
            if key not in (
                "fit",
                "samples",
                "camera1",
                "camera2",
            )
        }
        for candidate in candidates
    ]

    config_report = {
        "innerCornersColumns": columns,
        "innerCornersRows": rows,
        "squareSizeMm": square,
        "expectedBaselineMm": expected_baseline,
        "minCornerSpacingPx": args.min_corner_spacing,
        "minBoardAreaRatio": args.min_board_area,
        "maxStereoRmsPx": args.max_stereo_rms,
        "baselineTolerance": args.baseline_tolerance,
    }

    if not fitted:
        write_diagnostics(
            folder,
            pair_diagnostics,
            candidate_summaries,
            config_report,
            "failed_no_candidate",
        )

        raise SystemExit(
            "No candidate could be fitted. See "
            "stereo_calibration_diagnostics.json and "
            "stereo_pair_diagnostics.csv."
        )

    best = min(
        passing if passing else fitted,
        key=lambda candidate: (
            candidate["baselineRelativeError"],
            candidate["stereoRmsPx"],
            candidate["medianPairReprojectionPx"],
        ),
    )

    selected_summary = {
        key: value
        for key, value in best.items()
        if key not in (
            "fit",
            "samples",
            "camera1",
            "camera2",
        )
    }

    write_diagnostics(
        folder,
        pair_diagnostics,
        candidate_summaries,
        config_report,
        "passed" if passing else "failed_quality_gate",
        selected_summary,
    )

    if not passing:
        print("\nNO CALIBRATION PASSED THE QUALITY GATES.")
        print(
            f"Best baseline: {best['baselineMm']:.2f} mm "
            f"(expected {expected_baseline:.2f} mm)"
        )
        print(
            f"Best stereo RMS: {best['stereoRmsPx']:.3f} px"
        )
        print(
            f"Best median pair error: "
            f"{best['medianPairReprojectionPx']:.3f} px"
        )
        print(
            "No new final calibration files were written. "
            "Do not use any old calibration output."
        )

        raise SystemExit(2)

    fit = best["fit"]
    width, height = best["imageSize"]

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        fit["K1"],
        fit["D1"],
        fit["K2"],
        fit["D2"],
        (width, height),
        fit["R"],
        fit["T"],
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    np.savez_compressed(
        folder / "stereo_calibration.npz",
        cameraMatrix1=fit["K1"],
        distCoeffs1=fit["D1"],
        cameraMatrix2=fit["K2"],
        distCoeffs2=fit["D2"],
        R=fit["R"],
        T=fit["T"],
        E=fit["E"],
        F=fit["F"],
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        imageSize=np.array((width, height)),
        roi1=np.array(roi1),
        roi2=np.array(roi2),
        camera2Transform=np.array(best["transform"]),
        camera2CornerOrder=np.array(best["cornerOrder"]),
    )

    result = {
        "status": "validated",
        "imageWidth": width,
        "imageHeight": height,
        "board": {
            "innerCornersColumns": columns,
            "innerCornersRows": rows,
            "squareSizeMm": square,
        },
        "camera1": {
            "cameraMatrix": fit["K1"].tolist(),
            "distortionCoefficients": fit["D1"].tolist(),
            "fx": float(fit["K1"][0, 0]),
            "fy": float(fit["K1"][1, 1]),
            "rms": best["camera1RmsPx"],
        },
        "camera2": {
            "cameraMatrix": fit["K2"].tolist(),
            "distortionCoefficients": fit["D2"].tolist(),
            "fx": float(fit["K2"][0, 0]),
            "fy": float(fit["K2"][1, 1]),
            "rms": best["camera2RmsPx"],
        },
        "stereo": {
            "rotation": fit["R"].tolist(),
            "translationMm": fit["T"].tolist(),
            "baselineMm": best["baselineMm"],
            "rms": best["stereoRmsPx"],
            "medianPairReprojectionPx": best["medianPairReprojectionPx"],
            "rotationEulerDeg": best["rotationEulerDeg"],
        },
        "camera2ImageTransform": best["transform"],
        "camera2CornerOrder": best["cornerOrder"],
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
            "validPairs": len(best["retainedPairIds"]),
            "usedPairIds": best["retainedPairIds"],
            "removedStereoOutliers": best["removedStereoOutliers"],
        },
        "nominalBaselineMm": expected_baseline,
    }

    (folder / "stereo_calibration.json").write_text(
        json.dumps(json_safe(result), indent=2),
        encoding="utf-8",
    )

    print("\nSTEREO CALIBRATION PASSED")
    print("-------------------------")
    print(f"Camera 1 RMS: {best['camera1RmsPx']:.3f} px")
    print(f"Camera 2 RMS: {best['camera2RmsPx']:.3f} px")
    print(f"Stereo RMS: {best['stereoRmsPx']:.3f} px")
    print(
        "Median pair reprojection error: "
        f"{best['medianPairReprojectionPx']:.3f} px"
    )
    print(f"Baseline: {best['baselineMm']:.2f} mm")
    print(
        f"Camera 2 transform: {best['transform']}; "
        f"corner order: {best['cornerOrder']}"
    )
    print(f"Retained pairs: {len(best['retainedPairIds'])}")
    print("Wrote stereo_calibration.npz and stereo_calibration.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, cv2.error) as error:
        print(f"\nCalibration error: {error}")
        sys.exit(1)
