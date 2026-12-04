
export type CalibrationPointId = "near" | "middle" | "far";

export interface DepthSample {
    id: CalibrationPointId;
    distanceCm: number;
    palmWidthPx: number;
}

export interface DepthCalibration {
    scalePxCm: number;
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

    return Number.isFinite(width) && width > 5 ? width : null;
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

    // Pin-hole camera approximation:
    // apparent size is approximately inversely proportional to distance.
    //
    // distance ≈ scalePxCm / apparentPalmWidth
    const scalePxCm = median(
        samples.map((sample) => sample.distanceCm * sample.palmWidthPx)
    );

    const errors = samples.map((sample) => {
        const predictedDistance = scalePxCm / sample.palmWidthPx;

        return (
            (Math.abs(predictedDistance - sample.distanceCm) /
                sample.distanceCm) *
            100
        );
    });

    const meanAbsolutePercentError =
        errors.reduce((sum, error) => sum + error, 0) / errors.length;

    const quality =
        meanAbsolutePercentError <= 8
            ? "good"
            : meanAbsolutePercentError <= 18
                ? "moderate"
                : "poor";

    return {
        scalePxCm,
        samples: [...samples],
        meanAbsolutePercentError,
        quality,
    };
}

export function estimateDepthCm(
    palmWidthPx: number,
    calibration: DepthCalibration
): number | null {
    if (!Number.isFinite(palmWidthPx) || palmWidthPx <= 5) {
        return null;
    }

    const estimatedDistance = calibration.scalePxCm / palmWidthPx;

    return Number.isFinite(estimatedDistance)
        ? estimatedDistance
        : null;
}
