
export interface MonocularCalibration {
    version: number;
    cameraModel: "pinhole";
    imageWidth: number;
    imageHeight: number;
    checkerboard: {
        innerCornersColumns: number;
        innerCornersRows: number;
        squareSizeMm: number;
    };
    cameraMatrix: number[][];
    distortionCoefficients: number[];
    focalLengthPx: {
        fx: number;
        fy: number;
    };
    principalPointPx: {
        cx: number;
        cy: number;
    };
    fieldOfViewDegrees: {
        horizontal: number;
        vertical: number;
    };
    rmsReprojectionErrorPx: number;
    meanViewErrorPx: number;
    medianViewErrorPx: number;
    maxViewErrorPx: number;
    acceptedImages: Array<{
        file: string;
        reprojectionErrorPx: number;
    }>;
    rejectedImages: Array<{
        file: string;
        reason?: string;
        reprojectionErrorPx?: number;
    }>;
    cameraDeviceId?: string;
    cameraLabel?: string;
    importedAt?: string;
}

function isFiniteNumber(value: unknown): value is number {
    return typeof value === "number" && Number.isFinite(value);
}

export function parseMonocularCalibration(
    input: unknown
): MonocularCalibration {
    if (!input || typeof input !== "object") {
        throw new Error("Calibration file must contain a JSON object.");
    }

    const value = input as Record<string, unknown>;

    if (value.version !== 1 || value.cameraModel !== "pinhole") {
        throw new Error("Unsupported monocular calibration format.");
    }

    const width = value.imageWidth;
    const height = value.imageHeight;

    if (
        !isFiniteNumber(width) ||
        !isFiniteNumber(height) ||
        width < 1 ||
        height < 1
    ) {
        throw new Error("Invalid calibration image resolution.");
    }

    const matrix = value.cameraMatrix;

    if (
        !Array.isArray(matrix) ||
        matrix.length !== 3 ||
        !matrix.every(
            (row) =>
                Array.isArray(row) &&
                row.length === 3 &&
                row.every(isFiniteNumber)
        )
    ) {
        throw new Error("Camera matrix must be a finite 3 × 3 matrix.");
    }

    const fx = matrix[0][0];
    const fy = matrix[1][1];
    const cx = matrix[0][2];
    const cy = matrix[1][2];

    if (fx <= 0 || fy <= 0) {
        throw new Error("Focal lengths must be positive.");
    }

    if (
        cx < 0 ||
        cx > width ||
        cy < 0 ||
        cy > height
    ) {
        throw new Error("Principal point is outside the calibration image.");
    }

    const distortion = value.distortionCoefficients;

    if (
        !Array.isArray(distortion) ||
        distortion.length < 4 ||
        !distortion.every(isFiniteNumber)
    ) {
        throw new Error("Invalid distortion coefficients.");
    }

    const checkerboard = value.checkerboard as
        | Record<string, unknown>
        | undefined;

    if (
        !checkerboard ||
        !isFiniteNumber(checkerboard.innerCornersColumns) ||
        !isFiniteNumber(checkerboard.innerCornersRows) ||
        !isFiniteNumber(checkerboard.squareSizeMm) ||
        checkerboard.innerCornersColumns < 3 ||
        checkerboard.innerCornersRows < 3 ||
        checkerboard.squareSizeMm <= 0
    ) {
        throw new Error("Invalid checkerboard metadata.");
    }

    const rms = value.rmsReprojectionErrorPx;

    if (!isFiniteNumber(rms) || rms < 0) {
        throw new Error("Invalid reprojection error.");
    }

    const fov = value.fieldOfViewDegrees as
        | Record<string, unknown>
        | undefined;

    if (
        !fov ||
        !isFiniteNumber(fov.horizontal) ||
        !isFiniteNumber(fov.vertical)
    ) {
        throw new Error("Invalid field-of-view metadata.");
    }

    return {
        ...(value as unknown as MonocularCalibration),
        cameraMatrix: matrix as number[][],
        distortionCoefficients: distortion as number[],
        focalLengthPx: { fx, fy },
        principalPointPx: { cx, cy },
    };
}

export const MONOCULAR_CALIBRATION_STORAGE_KEY =
    "spatial-sketch-monocular-camera-calibration";

export function loadMonocularCalibration():
    MonocularCalibration | null {
    try {
        const raw = localStorage.getItem(
            MONOCULAR_CALIBRATION_STORAGE_KEY
        );

        if (!raw) return null;

        return parseMonocularCalibration(JSON.parse(raw));
    } catch (error) {
        console.warn("Could not load monocular calibration:", error);
        return null;
    }
}

export function saveMonocularCalibration(
    calibration: MonocularCalibration
): void {
    localStorage.setItem(
        MONOCULAR_CALIBRATION_STORAGE_KEY,
        JSON.stringify(calibration)
    );
}

export function clearMonocularCalibration(): void {
    localStorage.removeItem(
        MONOCULAR_CALIBRATION_STORAGE_KEY
    );
}
