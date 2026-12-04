
export type CalibrationPointId = "near" | "middle" | "far";

export interface DepthSample {
    id: CalibrationPointId;
    distanceCm: number;
    palmWidthPx: number;

    // New measurement: wrist (0) to middle MCP (9).
    // Optional for backward compatibility with old saved data.
    palmLengthPx?: number;
}

export interface DepthCalibration {
    // Retained for focal-length estimation.
    scalePxCm: number;

    // New orientation-aware depth model.
    scaleAreaPxCm?: number;
    referencePalmAspectRatio?: number;

    samples: DepthSample[];
    meanAbsolutePercentError: number;
    quality: "good" | "moderate" | "poor";
}

export function median(values: number[]): number {
    if (values.length === 0) return 0;

    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);

    return sorted.length % 2 === 0
        ? (sorted[middle - 1] + sorted[middle]) / 2
        : sorted[middle];
}

// Landmark 5 = index MCP.
// Landmark 17 = pinky MCP.
export function getPalmWidthPx(
    landmarks: ReadonlyArray<{ x: number; y: number }>,
    imageWidth: number,
    imageHeight: number
): number | null {
    if (landmarks.length < 18) return null;

    const index = landmarks[5];
    const pinky = landmarks[17];

    const width = Math.hypot(
        (index.x - pinky.x) * imageWidth,
        (index.y - pinky.y) * imageHeight
    );

    return Number.isFinite(width) && width > 5
        ? width
        : null;
}

// Landmark 0 = wrist.
// Landmark 9 = middle finger MCP.
export function getPalmLengthPx(
    landmarks: ReadonlyArray<{ x: number; y: number }>,
    imageWidth: number,
    imageHeight: number
): number | null {
    if (landmarks.length < 10) return null;

    const wrist = landmarks[0];
    const middleMcp = landmarks[9];

    const length = Math.hypot(
        (wrist.x - middleMcp.x) * imageWidth,
        (wrist.y - middleMcp.y) * imageHeight
    );

    return Number.isFinite(length) && length > 5
        ? length
        : null;
}

export function buildDepthCalibration(
    samples: DepthSample[]
): DepthCalibration | null {
    if (samples.length !== 3) return null;

    if (
        samples.some(
            (sample) =>
                !Number.isFinite(sample.distanceCm) ||
                !Number.isFinite(sample.palmWidthPx) ||
                sample.distanceCm <= 0 ||
                sample.palmWidthPx <= 5
        )
    ) {
        return null;
    }

    // Original width-based calibration.
    const scalePxCm = median(
        samples.map(
            (sample) =>
                sample.distanceCm * sample.palmWidthPx
        )
    );

    // Activate the improved model only when all three
    // calibration positions include palm length.
    const hasCompletePalmShape = samples.every(
        (sample) =>
            Number.isFinite(sample.palmLengthPx) &&
            (sample.palmLengthPx ?? 0) > 5
    );

    let scaleAreaPxCm: number | undefined;
    let referencePalmAspectRatio: number | undefined;

    if (hasCompletePalmShape) {
        scaleAreaPxCm = median(
            samples.map(
                (sample) =>
                    sample.distanceCm *
                    Math.sqrt(
                        sample.palmWidthPx *
                        sample.palmLengthPx!
                    )
            )
        );

        referencePalmAspectRatio = median(
            samples.map(
                (sample) =>
                    sample.palmWidthPx /
                    sample.palmLengthPx!
            )
        );
    }

    // Calculate fitting error using the active model.
    const errors = samples.map((sample) => {
        const predictedDistance =
            scaleAreaPxCm !== undefined &&
                sample.palmLengthPx !== undefined
                ? scaleAreaPxCm /
                Math.sqrt(
                    sample.palmWidthPx *
                    sample.palmLengthPx
                )
                : scalePxCm / sample.palmWidthPx;

        return (
            (Math.abs(
                predictedDistance - sample.distanceCm
            ) / sample.distanceCm) * 100
        );
    });

    const meanAbsolutePercentError =
        errors.reduce((sum, error) => sum + error, 0) /
        errors.length;

    const quality =
        meanAbsolutePercentError <= 8
            ? "good"
            : meanAbsolutePercentError <= 18
                ? "moderate"
                : "poor";

    return {
        scalePxCm,

        ...(scaleAreaPxCm !== undefined
            ? {
                scaleAreaPxCm,
                referencePalmAspectRatio,
            }
            : {}),

        samples: [...samples],
        meanAbsolutePercentError,
        quality,
    };
}

/**
 * Orientation-aware depth estimation.
 *
 * Uses sqrt(palmWidth * palmLength) when the new
 * three-dimensional calibration shape is available.
 *
 * Falls back to palm width for older saved calibrations.
 */
export function estimateDepthCm(
    palmWidthPx: number,
    calibration: DepthCalibration,
    palmLengthPx?: number
): number | null {
    if (
        !Number.isFinite(palmWidthPx) ||
        palmWidthPx <= 5
    ) {
        return null;
    }

    let estimatedDistance: number;

    if (
        calibration.scaleAreaPxCm !== undefined &&
        palmLengthPx !== undefined &&
        Number.isFinite(palmLengthPx) &&
        palmLengthPx > 5
    ) {
        const palmScale = Math.sqrt(
            palmWidthPx * palmLengthPx
        );

        estimatedDistance =
            calibration.scaleAreaPxCm / palmScale;
    } else {
        estimatedDistance =
            calibration.scalePxCm / palmWidthPx;
    }

    return Number.isFinite(estimatedDistance) &&
        estimatedDistance > 0
        ? estimatedDistance
        : null;
}

/**
 * Measures how closely the current palm shape matches
 * the palm orientation used during calibration.
 *
 * A score near 1 indicates a similar projected aspect ratio.
 * A score near 0 indicates a substantial orientation change.
 */
export function estimatePalmPoseConfidence(
    palmWidthPx: number,
    palmLengthPx: number,
    calibration: DepthCalibration
): number {
    const referenceRatio =
        calibration.referencePalmAspectRatio;

    if (
        referenceRatio === undefined ||
        !Number.isFinite(referenceRatio) ||
        referenceRatio <= 0 ||
        palmWidthPx <= 5 ||
        palmLengthPx <= 5
    ) {
        // Legacy width-only calibration.
        return 1;
    }

    const currentRatio =
        palmWidthPx / palmLengthPx;

    if (!Number.isFinite(currentRatio) || currentRatio <= 0) {
        return 0;
    }

    const logDeviation = Math.abs(
        Math.log(currentRatio / referenceRatio)
    );

    // Confidence reaches zero when the aspect ratio differs
    // by approximately a factor of 1.5.
    const maximumDeviation = Math.log(1.5);

    return Math.max(
        0,
        Math.min(
            1,
            1 - logDeviation / maximumDeviation
        )
    );
}
