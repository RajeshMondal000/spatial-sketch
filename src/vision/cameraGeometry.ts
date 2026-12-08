
export interface CameraIntrinsics {
    fx: number;
    fy: number;
    cx: number;
    cy: number;
    skew?: number;
    distortion?: number[];
}

/**
 * Scale camera intrinsics from calibration resolution
 * to the active camera resolution.
 *
 * Distortion coefficients remain unchanged because
 * they are dimensionless.
 */
export function scaleCameraIntrinsics(
    intrinsics: CameraIntrinsics,
    sourceWidth: number,
    sourceHeight: number,
    targetWidth: number,
    targetHeight: number
): CameraIntrinsics {
    if (
        sourceWidth <= 0 ||
        sourceHeight <= 0 ||
        targetWidth <= 0 ||
        targetHeight <= 0
    ) {
        throw new Error("Invalid camera resolution.");
    }

    const sx = targetWidth / sourceWidth;
    const sy = targetHeight / sourceHeight;

    return {
        fx: intrinsics.fx * sx,
        fy: intrinsics.fy * sy,
        cx: intrinsics.cx * sx,
        cy: intrinsics.cy * sy,
        skew: (intrinsics.skew ?? 0) * sx,
        distortion: intrinsics.distortion
            ? [...intrinsics.distortion]
            : undefined,
    };
}

/**
 * Converts a distorted image pixel into an undistorted pixel.
 * Uses iterative inversion of the OpenCV Brown-Conrady model.
 */
export function undistortPixel(
    u: number,
    v: number,
    intrinsics: CameraIntrinsics
): { x: number; y: number } {
    const {
        fx, fy, cx, cy,
        skew = 0,
        distortion = [],
    } = intrinsics;

    const [k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0] = distortion;

    const yd = (v - cy) / fy;
    const xd = (u - cx - skew * yd) / fx;

    let x = xd;
    let y = yd;

    // Fixed-point inversion. Eight iterations are sufficient
    // for the moderate distortion expected from a webcam lens.
    for (let i = 0; i < 8; i++) {
        const r2 = x * x + y * y;
        const r4 = r2 * r2;
        const r6 = r4 * r2;

        const radial =
            1 + k1 * r2 + k2 * r4 + k3 * r6;

        const deltaX =
            2 * p1 * x * y +
            p2 * (r2 + 2 * x * x);

        const deltaY =
            p1 * (r2 + 2 * y * y) +
            2 * p2 * x * y;

        if (!Number.isFinite(radial) || Math.abs(radial) < 1e-8) {
            break;
        }

        x = (xd - deltaX) / radial;
        y = (yd - deltaY) / radial;
    }

    return {
        x: fx * x + skew * y + cx,
        y: fy * y + cy,
    };
}

/**
 * Converts a distorted normalized landmark to an undistorted
 * normalized coordinate using the active camera intrinsics.
 */
export function undistortNormalizedPoint(
    normalizedX: number,
    normalizedY: number,
    imageWidth: number,
    imageHeight: number,
    intrinsics: CameraIntrinsics
): { x: number; y: number } {
    const result = undistortPixel(
        normalizedX * imageWidth,
        normalizedY * imageHeight,
        intrinsics
    );

    return {
        x: result.x / imageWidth,
        y: result.y / imageHeight,
    };
}
