
export interface SpatialPoint {
    x: number;
    y: number;
    z: number;
}

export interface ProjectionOptions {
    normalizedX: number;
    normalizedY: number;
    depthCm: number;
    imageWidth: number;
    imageHeight: number;
    horizontalFovDeg: number;
    mirrorX?: boolean;
}

/**
 * Converts an image landmark and estimated camera-to-palm depth
 * into approximate camera-relative coordinates in metres.
 *
 * Coordinate convention:
 * +X = viewer's right (mirrored preview convention when mirrorX=true)
 * +Y = up
 * +Z = away from the camera
 *
 * This uses palm depth as a proxy for fingertip depth.
 */
export function projectToCameraSpace(
    options: ProjectionOptions
): SpatialPoint | null {
    const {
        normalizedX,
        normalizedY,
        depthCm,
        imageWidth,
        imageHeight,
        horizontalFovDeg,
        mirrorX = true,
    } = options;

    if (
        !Number.isFinite(normalizedX) ||
        !Number.isFinite(normalizedY) ||
        !Number.isFinite(depthCm) ||
        imageWidth <= 0 ||
        imageHeight <= 0 ||
        depthCm <= 0
    ) {
        return null;
    }

    const fov = Math.min(110, Math.max(30, horizontalFovDeg));
    const fovRadians = (fov * Math.PI) / 180;

    const depthMeters = depthCm / 100;

    // Approximate pinhole camera focal length in pixels.
    const focalLengthPx =
        imageWidth / (2 * Math.tan(fovRadians / 2));

    // Principal point approximation: image centre.
    const centerX = imageWidth / 2;
    const centerY = imageHeight / 2;

    const pixelX = normalizedX * imageWidth;
    const pixelY = normalizedY * imageHeight;

    const horizontalOffset = mirrorX
        ? centerX - pixelX
        : pixelX - centerX;

    const verticalOffset = centerY - pixelY;

    const x = (horizontalOffset * depthMeters) / focalLengthPx;
    const y = (verticalOffset * depthMeters) / focalLengthPx;

    const result = {
        x,
        y,
        z: depthMeters,
    };

    if (!Object.values(result).every(Number.isFinite)) {
        return null;
    }

    return result;
}

function smoothingAlpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);

    return 1 / (1 + tau / dt);
}

/**
 * One Euro Filter:
 * Adaptive low-pass filtering that reduces jitter at low speeds
 * while remaining responsive to faster movement.
 */
class OneEuroScalar {
    private previousValue: number | null = null;
    private previousDerivative = 0;
    private previousTime: number | null = null;
    private readonly minCutoff: number;
    private readonly beta: number;
    private readonly derivativeCutoff: number;

    constructor(
        minCutoff = 1.2,
        beta = 0.08,
        derivativeCutoff = 1.0
    ) {
        this.minCutoff = minCutoff;
        this.beta = beta;
        this.derivativeCutoff = derivativeCutoff;
    }

    filter(value: number, timestampMs: number): number {
        if (
            !Number.isFinite(value) ||
            !Number.isFinite(timestampMs)
        ) {
            return this.previousValue ?? 0;
        }

        if (this.previousValue === null || this.previousTime === null) {
            this.previousValue = value;
            this.previousTime = timestampMs;
            return value;
        }

        const dt = Math.min(
            0.1,
            Math.max(0.001, (timestampMs - this.previousTime) / 1000)
        );

        const derivative =
            (value - this.previousValue) / dt;

        const derivativeAlpha = smoothingAlpha(
            this.derivativeCutoff,
            dt
        );

        const filteredDerivative =
            derivativeAlpha * derivative +
            (1 - derivativeAlpha) * this.previousDerivative;

        const adaptiveCutoff =
            this.minCutoff +
            this.beta * Math.abs(filteredDerivative);

        const alpha = smoothingAlpha(adaptiveCutoff, dt);

        const filteredValue =
            alpha * value +
            (1 - alpha) * this.previousValue;

        this.previousValue = filteredValue;
        this.previousDerivative = filteredDerivative;
        this.previousTime = timestampMs;

        return filteredValue;
    }

    reset() {
        this.previousValue = null;
        this.previousDerivative = 0;
        this.previousTime = null;
    }
}

export class OneEuroFilter3D {
    private xFilter = new OneEuroScalar();
    private yFilter = new OneEuroScalar();
    private zFilter = new OneEuroScalar();

    update(point: SpatialPoint, timestampMs: number): SpatialPoint {
        return {
            x: this.xFilter.filter(point.x, timestampMs),
            y: this.yFilter.filter(point.y, timestampMs),
            z: this.zFilter.filter(point.z, timestampMs),
        };
    }

    reset() {
        this.xFilter.reset();
        this.yFilter.reset();
        this.zFilter.reset();
    }
}
