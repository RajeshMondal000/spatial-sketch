export type CalibrationPointId = "near" | "middle" | "far";
export type CalibrationHand = "Left" | "Right";
export type CalibrationHandKey = "left" | "right";

export interface PalmShapeSample {
    palmWidthPx: number;
    palmLengthPx: number;
}

export interface DepthSample {
    id: CalibrationPointId;
    distanceCm: number;
    palmWidthPx: number;

    // New measurement: wrist (0) to middle MCP (9).
    // Optional for backward compatibility with old saved data.
    palmLengthPx?: number;

    // Separate measurements from both physical hands, captured in the
    // same camera session. Optional so older one-hand samples remain valid.
    hands?: Partial<Record<CalibrationHandKey, PalmShapeSample>>;
}

export interface HandDepthCalibration {
    scalePxCm: number;
    scaleAreaPxCm?: number;
    referencePalmAspectRatio?: number;
}

export interface DepthCalibration {
    // Retained for focal-length estimation and legacy calibration fallback.
    scalePxCm: number;

    // Orientation-aware generic model.
    scaleAreaPxCm?: number;
    referencePalmAspectRatio?: number;

    // A separate model for each hand avoids assuming both palms have the
    // same physical dimensions. Old saved calibration files omit this field.
    handCalibrations?: Partial<Record<CalibrationHandKey, HandDepthCalibration>>;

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

// Landmark 5 = index MCP. Landmark 17 = pinky MCP.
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

// Landmark 0 = wrist. Landmark 9 = middle finger MCP.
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

    return Number.isFinite(length) && length > 5 ? length : null;
}

function isValidPalmShape(value: PalmShapeSample | undefined): value is PalmShapeSample {
    return Boolean(
        value &&
        Number.isFinite(value.palmWidthPx) &&
        Number.isFinite(value.palmLengthPx) &&
        value.palmWidthPx > 5 &&
        value.palmLengthPx > 5
    );
}

function buildHandCalibration(
    samples: DepthSample[],
    hand: CalibrationHandKey
): HandDepthCalibration | undefined {
    const measurements = samples.map(sample => sample.hands?.[hand]);

    if (!measurements.every(isValidPalmShape)) return undefined;

    const validMeasurements = measurements as PalmShapeSample[];
    const scalePxCm = median(
        samples.map((sample, index) =>
            sample.distanceCm * validMeasurements[index].palmWidthPx
        )
    );
    const scaleAreaPxCm = median(
        samples.map((sample, index) =>
            sample.distanceCm * Math.sqrt(
                validMeasurements[index].palmWidthPx *
                validMeasurements[index].palmLengthPx
            )
        )
    );
    const referencePalmAspectRatio = median(
        validMeasurements.map(
            measurement => measurement.palmWidthPx / measurement.palmLengthPx
        )
    );

    return {
        scalePxCm,
        scaleAreaPxCm,
        referencePalmAspectRatio,
    };
}

export function buildDepthCalibration(
    samples: DepthSample[]
): DepthCalibration | null {
    if (samples.length !== 3) return null;

    if (
        samples.some(sample =>
            !Number.isFinite(sample.distanceCm) ||
            !Number.isFinite(sample.palmWidthPx) ||
            sample.distanceCm <= 0 ||
            sample.palmWidthPx <= 5
        )
    ) {
        return null;
    }

    // Generic baseline is used for focal-length estimation and as a fallback
    // for older calibration records that only contain a single palm.
    const scalePxCm = median(
        samples.map(sample => sample.distanceCm * sample.palmWidthPx)
    );

    const hasCompletePalmShape = samples.every(
        sample => Number.isFinite(sample.palmLengthPx) &&
            (sample.palmLengthPx ?? 0) > 5
    );

    let scaleAreaPxCm: number | undefined;
    let referencePalmAspectRatio: number | undefined;

    if (hasCompletePalmShape) {
        scaleAreaPxCm = median(
            samples.map(sample =>
                sample.distanceCm * Math.sqrt(
                    sample.palmWidthPx * sample.palmLengthPx!
                )
            )
        );
        referencePalmAspectRatio = median(
            samples.map(sample =>
                sample.palmWidthPx / sample.palmLengthPx!
            )
        );
    }

    const handCalibrations: DepthCalibration["handCalibrations"] = {};
    const leftCalibration = buildHandCalibration(samples, "left");
    const rightCalibration = buildHandCalibration(samples, "right");

    if (leftCalibration) handCalibrations.left = leftCalibration;
    if (rightCalibration) handCalibrations.right = rightCalibration;

    // Validate against every available hand measurement. For legacy records,
    // the original three generic samples continue to drive this calculation.
    const validationEntries: Array<{
        distanceCm: number;
        width: number;
        length?: number;
        model: HandDepthCalibration;
    }> = [];

    for (const sample of samples) {
        let handEntriesAdded = false;

        for (const hand of ["left", "right"] as const) {
            const measurement = sample.hands?.[hand];
            const model = handCalibrations[hand];
            if (!isValidPalmShape(measurement) || !model) continue;

            validationEntries.push({
                distanceCm: sample.distanceCm,
                width: measurement.palmWidthPx,
                length: measurement.palmLengthPx,
                model,
            });
            handEntriesAdded = true;
        }

        if (!handEntriesAdded) {
            validationEntries.push({
                distanceCm: sample.distanceCm,
                width: sample.palmWidthPx,
                length: sample.palmLengthPx,
                model: {
                    scalePxCm,
                    ...(scaleAreaPxCm !== undefined ? { scaleAreaPxCm } : {}),
                    ...(referencePalmAspectRatio !== undefined
                        ? { referencePalmAspectRatio }
                        : {}),
                },
            });
        }
    }

    const errors = validationEntries.map(entry => {
        const predictedDistance =
            entry.model.scaleAreaPxCm !== undefined &&
                entry.length !== undefined
                ? entry.model.scaleAreaPxCm / Math.sqrt(entry.width * entry.length)
                : entry.model.scalePxCm / entry.width;

        return Math.abs(predictedDistance - entry.distanceCm) /
            entry.distanceCm * 100;
    });

    const meanAbsolutePercentError =
        errors.reduce((sum, error) => sum + error, 0) /
        Math.max(1, errors.length);

    const quality = meanAbsolutePercentError <= 8
        ? "good"
        : meanAbsolutePercentError <= 18
            ? "moderate"
            : "poor";

    return {
        scalePxCm,
        ...(scaleAreaPxCm !== undefined
            ? { scaleAreaPxCm, referencePalmAspectRatio }
            : {}),
        ...(Object.keys(handCalibrations).length > 0
            ? { handCalibrations }
            : {}),
        samples: [...samples],
        meanAbsolutePercentError,
        quality,
    };
}

function getHandCalibration(
    calibration: DepthCalibration,
    hand?: CalibrationHand | CalibrationHandKey
): HandDepthCalibration {
    if (!hand) return calibration;
    const key = hand.toLowerCase() as CalibrationHandKey;
    return calibration.handCalibrations?.[key] ?? calibration;
}

/**
 * Orientation-aware depth estimation. Prefers a hand-specific calibration
 * model where available, then falls back to the generic/legacy model.
 */
export function estimateDepthCm(
    palmWidthPx: number,
    calibration: DepthCalibration,
    palmLengthPx?: number,
    hand?: CalibrationHand | CalibrationHandKey
): number | null {
    if (!Number.isFinite(palmWidthPx) || palmWidthPx <= 5) return null;

    const model = getHandCalibration(calibration, hand);
    let estimatedDistance: number;

    if (
        model.scaleAreaPxCm !== undefined &&
        palmLengthPx !== undefined &&
        Number.isFinite(palmLengthPx) &&
        palmLengthPx > 5
    ) {
        estimatedDistance = model.scaleAreaPxCm /
            Math.sqrt(palmWidthPx * palmLengthPx);
    } else {
        estimatedDistance = model.scalePxCm / palmWidthPx;
    }

    return Number.isFinite(estimatedDistance) && estimatedDistance > 0
        ? estimatedDistance
        : null;
}

/** Returns how closely the current palm shape matches its calibration pose. */
export function estimatePalmPoseConfidence(
    palmWidthPx: number,
    palmLengthPx: number,
    calibration: DepthCalibration,
    hand?: CalibrationHand | CalibrationHandKey
): number {
    const model = getHandCalibration(calibration, hand);
    const referenceRatio = model.referencePalmAspectRatio;

    if (
        referenceRatio === undefined ||
        !Number.isFinite(referenceRatio) ||
        referenceRatio <= 0 ||
        palmWidthPx <= 5 ||
        palmLengthPx <= 5
    ) {
        return 1;
    }

    const currentRatio = palmWidthPx / palmLengthPx;
    if (!Number.isFinite(currentRatio) || currentRatio <= 0) return 0;

    const logDeviation = Math.abs(Math.log(currentRatio / referenceRatio));
    const maximumDeviation = Math.log(1.5);

    return Math.max(0, Math.min(1, 1 - logDeviation / maximumDeviation));
}
