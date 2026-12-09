
import type { DepthCalibration } from "./depthCalibration";

import {
    undistortNormalizedPoint,
    type CameraIntrinsics,
} from "./cameraGeometry";
export interface SpatialPoint {
    x: number;
    y: number;
    z: number;
}

export interface WorldLandmark3D {
    x: number;
    y: number;
    z: number;
}

export interface FingertipDepthEstimate {
    depthCm: number;
    offsetCm: number;
}

export interface ProjectionOptions {
    normalizedX: number;
    normalizedY: number;
    depthCm: number;
    imageWidth: number;
    imageHeight: number;
    cameraIntrinsics?: CameraIntrinsics | null;

    // Preferred: focal length estimated from physical palm measurement.
    focalLengthPx?: number | null;

    // Fallback when physical palm span has not been entered.
    horizontalFovDeg?: number;

    // Match the horizontally mirrored webcam preview.
    mirrorX?: boolean;
}

/**
 * Estimate camera focal length using the existing depth calibration.
 *
 * calibration.scalePxCm = distanceCm * palmWidthPx
 *
 * focalLengthPx = (distanceCm * palmWidthPx) / physicalPalmSpanCm
 *
 * physicalPalmSpanCm must measure the same landmark pair:
 * landmark 5 (index MCP) to landmark 17 (pinky MCP).
 */
export function estimateFocalLengthPx(
    calibration: Pick<DepthCalibration, "scalePxCm">,
    physicalPalmSpanCm: number
): number | null {
    if (
        !Number.isFinite(calibration.scalePxCm) ||
        !Number.isFinite(physicalPalmSpanCm) ||
        calibration.scalePxCm <= 0 ||
        physicalPalmSpanCm <= 0
    ) {
        return null;
    }

    const focalLength =
        calibration.scalePxCm / physicalPalmSpanCm;

    return Number.isFinite(focalLength) && focalLength > 0
        ? focalLength
        : null;
}

/**
 * Calculate fingertip depth relative to the calibrated palm depth.
 *
 * MediaPipe world landmarks use metres.
 * Smaller Z means closer to the camera.
 *
 * Palm reference = median Z of wrist and MCP landmarks.
 * Fingertip correction = index fingertip Z - palm reference Z.
 *
 * This is an approximation and should be validated with
 * different hand orientations.
 */
export function estimateFingertipDepthCm(
    palmDepthCm: number,
    worldLandmarks: ReadonlyArray<WorldLandmark3D> | undefined
): FingertipDepthEstimate | null {
    if (
        !Number.isFinite(palmDepthCm) ||
        palmDepthCm <= 0 ||
        !worldLandmarks ||
        worldLandmarks.length < 21
    ) {
        return null;
    }

    const palmIndices = [0, 5, 9, 13, 17];

    const palmZValues = palmIndices
        .map((index) => worldLandmarks[index].z)
        .filter(Number.isFinite);

    const fingertipZ = worldLandmarks[8].z;

    if (
        palmZValues.length !== palmIndices.length ||
        !Number.isFinite(fingertipZ)
    ) {
        return null;
    }

    const sorted = [...palmZValues].sort((a, b) => a - b);

    const palmReferenceZ = sorted[
        Math.floor(sorted.length / 2)
    ];

    // World landmarks are in metres. Convert the relative
    // fingertip displacement into centimetres.
    const rawOffsetCm = (fingertipZ - palmReferenceZ) * 100;

    // Reject implausibly large single-frame corrections.
    const offsetCm = Math.max(
        -12,
        Math.min(12, rawOffsetCm)
    );

    const depthCm = Math.max(10, palmDepthCm + offsetCm);

    return {
        depthCm,
        offsetCm,
    };
}

/**
 * Project a camera-image landmark into camera-relative 3D space.
 *
 * Coordinate convention:
 * +X = right in the mirrored webcam preview
 * +Y = up
 * +Z = away from the camera
 *
 * Assumptions:
 * - Pinhole camera model.
 * - Principal point is at the image centre.
 * - Square pixels, so fx = fy.
 * - Lens distortion has not yet been corrected.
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
        focalLengthPx,
        horizontalFovDeg = 65,
        mirrorX = true,
        cameraIntrinsics,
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

    let fx: number;

    if (
        focalLengthPx !== null &&
        focalLengthPx !== undefined &&
        Number.isFinite(focalLengthPx) &&
        focalLengthPx > 0
    ) {
        fx = focalLengthPx;
    } else {
        const fov = Math.max(
            30,
            Math.min(110, horizontalFovDeg)
        );

        const fovRadians = (fov * Math.PI) / 180;

        fx = imageWidth / (2 * Math.tan(fovRadians / 2));
    }

    const intrinsics = cameraIntrinsics;

    // FIX: when calibrated intrinsics exist, fx must come from the same
    // calibration as fy. Previously a palm-derived focal length could be
    // paired with the calibrated fy, stretching X and Y differently.
    if (intrinsics && Number.isFinite(intrinsics.fx) && intrinsics.fx > 0) {
        fx = intrinsics.fx;
    }

    const fy = intrinsics?.fy ?? fx;
    const cx = intrinsics?.cx ?? imageWidth / 2;
    const cy = intrinsics?.cy ?? imageHeight / 2;

    const corrected = intrinsics
        ? undistortNormalizedPoint(
            normalizedX,
            normalizedY,
            imageWidth,
            imageHeight,
            intrinsics
        )
        : { x: normalizedX, y: normalizedY };

    const u = corrected.x * imageWidth;
    const v = corrected.y * imageHeight;

    const depthMeters = depthCm / 100;

    const xOffset = mirrorX
        ? cx - u
        : u - cx;

    const yOffset = cy - v;

    const x = (xOffset * depthMeters) / fx;
    const y = (yOffset * depthMeters) / fy;

    const result: SpatialPoint = {
        x,
        y,
        z: depthMeters,
    };

    if (
        !Number.isFinite(result.x) ||
        !Number.isFinite(result.y) ||
        !Number.isFinite(result.z)
    ) {
        return null;
    }

    return result;
}

function smoothingAlpha(
    cutoff: number,
    dt: number
): number {
    const tau = 1 / (2 * Math.PI * cutoff);

    return 1 / (1 + tau / dt);
}

/**
 * One Euro scalar filter.
 *
 * Uses the raw previous value for derivative estimation,
 * and the previous filtered value for smoothing.
 */
class OneEuroScalar {
    private previousRawValue: number | null = null;
    private previousFilteredValue: number | null = null;

    private previousDerivative = 0;
    private previousTime: number | null = null;
    private readonly minCutoff: number;
    private readonly beta: number;
    private readonly derivativeCutoff: number;

    constructor(
        minCutoff = 1.35,
        beta = 0.18,
        derivativeCutoff = 1.0
    ) {
        this.minCutoff = minCutoff;
        this.beta = beta;
        this.derivativeCutoff = derivativeCutoff;
    }

    filter(
        value: number,
        timestampMs: number
    ): number {
        if (
            !Number.isFinite(value) ||
            !Number.isFinite(timestampMs)
        ) {
            return this.previousFilteredValue ?? 0;
        }

        if (
            this.previousRawValue === null ||
            this.previousFilteredValue === null ||
            this.previousTime === null
        ) {
            this.previousRawValue = value;
            this.previousFilteredValue = value;
            this.previousTime = timestampMs;

            return value;
        }

        const dt = Math.max(
            0.001,
            Math.min(
                0.1,
                (timestampMs - this.previousTime) / 1000
            )
        );

        // Estimate velocity using raw input.
        const derivative =
            (value - this.previousRawValue) / dt;

        const derivativeAlpha = smoothingAlpha(
            this.derivativeCutoff,
            dt
        );

        const filteredDerivative =
            derivativeAlpha * derivative +
            (1 - derivativeAlpha) * this.previousDerivative;

        // Faster movement means less smoothing.
        const adaptiveCutoff =
            this.minCutoff +
            this.beta * Math.abs(filteredDerivative);

        const alpha = smoothingAlpha(
            adaptiveCutoff,
            dt
        );

        const filteredValue =
            alpha * value +
            (1 - alpha) * this.previousFilteredValue;

        this.previousRawValue = value;
        this.previousFilteredValue = filteredValue;
        this.previousDerivative = filteredDerivative;
        this.previousTime = timestampMs;

        return filteredValue;
    }

    reset() {
        this.previousRawValue = null;
        this.previousFilteredValue = null;
        this.previousDerivative = 0;
        this.previousTime = null;
    }
}


/**
 * Independently stabilizes palm-derived depth for each hand.
 * Uses a seven-sample median, bounded depth changes and
 * confidence-dependent smoothing.
 */
export interface OneEuroFilter3DOptions {
    minCutoff?: number;
    beta?: number;
}

export class OneEuroFilter3D {
    private readonly xFilter: OneEuroScalar;
    private readonly yFilter: OneEuroScalar;

    // Stronger smoothing on Z to reduce depth oscillation.
    private readonly zFilter: OneEuroScalar;

    // IMPROVEMENT: tunable filter. The beta term scales with the signal's
    // speed, so it must match the units of the filtered coordinates:
    // metres (default) need a small beta, normalised 0..1 image coordinates
    // need a much larger one. With the old fixed beta of 0.18 a normalised
    // pointer barely reacted to fast motion, which felt like laggy dragging.
    constructor(options: OneEuroFilter3DOptions = {}) {
        const minCutoff = options.minCutoff ?? 1.35;
        const beta = options.beta ?? 0.18;

        this.xFilter = new OneEuroScalar(minCutoff, beta);
        this.yFilter = new OneEuroScalar(minCutoff, beta);
        this.zFilter = new OneEuroScalar(
            Math.min(minCutoff, 0.90),
            Math.min(beta, 0.12)
        );
    }

    private depthSamples: number[] = [];
    private filteredDepthCm: number | null = null;

    filterDepth(
        rawDepthCm: number,
        confidence: number
    ): number | null {
        if (
            !Number.isFinite(rawDepthCm) ||
            rawDepthCm <= 0 ||
            !Number.isFinite(confidence) ||
            confidence < 0.45
        ) {
            return this.filteredDepthCm;
        }

        this.depthSamples.push(rawDepthCm);

        if (this.depthSamples.length > 7) {
            this.depthSamples.shift();
        }

        // Wait for a few valid readings before accepting depth.
        if (this.depthSamples.length < 3) {
            return this.filteredDepthCm;
        }

        const sorted = [...this.depthSamples].sort(
            (a, b) => a - b
        );

        const middle = Math.floor(sorted.length / 2);

        const stableDepth =
            sorted.length % 2 === 0
                ? (sorted[middle - 1] + sorted[middle]) / 2
                : sorted[middle];

        if (this.filteredDepthCm === null) {
            this.filteredDepthCm = stableDepth;
            return stableDepth;
        }

        // Limit sudden depth changes.
        const maxStepCm = 3.0;

        const boundedDepth =
            this.filteredDepthCm +
            Math.max(
                -maxStepCm,
                Math.min(
                    maxStepCm,
                    stableDepth - this.filteredDepthCm
                )
            );

        // Better confidence permits faster tracking.
        const alpha =
            0.12 + 0.18 * Math.min(1, confidence);

        this.filteredDepthCm +=
            alpha * (boundedDepth - this.filteredDepthCm);

        return this.filteredDepthCm;
    }

    update(
        point: SpatialPoint,
        timestampMs: number
    ): SpatialPoint {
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

        this.depthSamples = [];
        this.filteredDepthCm = null;
    }
}
