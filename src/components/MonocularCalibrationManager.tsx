import { useRef, useState } from "react";
import type { ChangeEvent } from "react";
import {
    parseMonocularCalibration,
    type MonocularCalibration,
} from "../vision/monocularCalibration";

interface Props {
    calibration: MonocularCalibration | null;
    fileName: string;
    cameraDeviceId: string;
    cameraLabel: string;
    cameraWidth: number;
    cameraHeight: number;
    onImport: (calibration: MonocularCalibration, fileName: string) => void;
    onClear: () => void;
}

export function MonocularCalibrationManager({
    calibration,
    fileName,
    cameraDeviceId,
    cameraLabel,
    cameraWidth,
    cameraHeight,
    onImport,
    onClear,
}: Props) {
    const inputRef = useRef<HTMLInputElement>(null);
    const [error, setError] = useState("");

    const handleFile = async (
        event: ChangeEvent<HTMLInputElement>
    ) => {
        const input = event.currentTarget;
        const file = input.files?.[0];

        if (!file) return;

        try {
            setError("");

            const parsed = parseMonocularCalibration(
                JSON.parse(await file.text())
            );

            const enriched: MonocularCalibration = {
                ...parsed,
                cameraDeviceId: cameraDeviceId || undefined,
                cameraLabel: cameraLabel || undefined,
                importedAt: new Date().toISOString(),
            };

            onImport(enriched, file.name);
        } catch (cause) {
            setError(
                cause instanceof Error
                    ? cause.message
                    : "Unable to read calibration file."
            );
        } finally {
            input.value = "";
        }
    };

    const resolutionMatches =
        calibration !== null &&
        calibration.imageWidth === cameraWidth &&
        calibration.imageHeight === cameraHeight;

    const deviceMatches =
        calibration !== null &&
        (!calibration.cameraDeviceId ||
            !cameraDeviceId ||
            calibration.cameraDeviceId === cameraDeviceId);

    const calibrationMatches = resolutionMatches && deviceMatches;

    return (
        <section className="calibration-panel">
            <div className="calibration-heading">
                <div>
                    <span className="eyebrow">
                        MONOCULAR CALIBRATION · STEP 02
                    </span>
                    <h3>Camera Calibration Manager</h3>
                    <p>
                        Load the OpenCV checkerboard calibration for
                        the active laptop camera.
                    </p>
                </div>

                <span
                    className={`detection-pill ${calibrationMatches ? "active" : ""
                        }`}
                >
                    {!calibration
                        ? "NOT LOADED"
                        : calibrationMatches
                            ? "ACTIVE"
                            : "MISMATCH"}
                </span>
            </div>

            <input
                ref={inputRef}
                type="file"
                accept=".json,application/json"
                onChange={handleFile}
                style={{ display: "none" }}
            />

            <div className="background-actions">
                <button
                    type="button"
                    className="primary-button"
                    onClick={() => inputRef.current?.click()}
                >
                    Import camera_intrinsics.json
                </button>

                {calibration && (
                    <button
                        type="button"
                        className="secondary-button"
                        onClick={onClear}
                    >
                        Remove calibration
                    </button>
                )}
            </div>

            {error && (
                <div className="calibration-result">
                    <p style={{ color: "#fca5a5" }}>{error}</p>
                </div>
            )}

            {calibration && (
                <>
                    <div className="calibration-result">
                        <div>
                            <span className="eyebrow">
                                LOADED FILE
                            </span>
                            <p>{fileName || "Saved calibration"}</p>
                            <p>
                                {calibration.imageWidth} ×{" "}
                                {calibration.imageHeight} ·{" "}
                                {calibration.acceptedImages?.length ?? 0}{" "}
                                accepted views
                            </p>
                            <p>
                                RMS reprojection error:{" "}
                                {calibration.rmsReprojectionErrorPx.toFixed(4)} px
                            </p>
                        </div>
                    </div>

                    <div className="technical-note">
                        <strong>Camera intrinsics</strong>
                        <p>
                            fx: {calibration.focalLengthPx.fx.toFixed(2)} px
                            {" · "}
                            fy: {calibration.focalLengthPx.fy.toFixed(2)} px
                        </p>
                        <p>
                            cx: {calibration.principalPointPx.cx.toFixed(2)}
                            {" · "}
                            cy: {calibration.principalPointPx.cy.toFixed(2)}
                        </p>
                        <p>
                            Horizontal FOV:{" "}
                            {calibration.fieldOfViewDegrees.horizontal.toFixed(2)}°
                            {" · "}
                            Vertical FOV:{" "}
                            {calibration.fieldOfViewDegrees.vertical.toFixed(2)}°
                        </p>
                        <p>
                            Distortion:{" "}
                            {calibration.distortionCoefficients
                                .map((value) => value.toFixed(5))
                                .join(", ")}
                        </p>
                    </div>

                    {!resolutionMatches && (
                        <div className="technical-note">
                            <strong style={{ color: "#fbbf24" }}>
                                Resolution mismatch
                            </strong>
                            <p>
                                Calibration was captured at{" "}
                                {calibration.imageWidth} ×{" "}
                                {calibration.imageHeight}, while the active
                                camera is reporting {cameraWidth} × {cameraHeight}.
                                The renderer will scale the intrinsics, but
                                verify that the camera is using the same sensor
                                mode and crop.
                            </p>
                        </div>
                    )}

                    {!deviceMatches && (
                        <div className="technical-note">
                            <strong style={{ color: "#fbbf24" }}>
                                Camera mismatch
                            </strong>
                            <p>
                                This calibration was imported for a different
                                camera device. Recalibrate or explicitly verify
                                the active camera before relying on it.
                            </p>
                        </div>
                    )}
                </>
            )}

            <div className="technical-note">
                <strong>Active camera</strong>
                <p>{cameraLabel || "Camera not currently active"}</p>
                <p>
                    Current resolution: {cameraWidth} × {cameraHeight}
                </p>
                <p>
                    This calibration controls the pinhole projection.
                    Lens-distortion correction is a separate rendering step.
                </p>
            </div>
        </section>
    );
}