
import { useRef, useState } from "react";
import type { RefObject } from "react";

import { createStereoCheckerboardSvg } from "../utils/stereoCheckerboard";
import {
    parseMonocularCalibration,
    type MonocularCalibration,
} from "../vision/monocularCalibration";

interface Props {
    videoRef: RefObject<HTMLVideoElement | null>;
    cameraActive: boolean;
    cameraDeviceId: string;
    cameraLabel: string;
    onCalibrationComplete: (
        calibration: MonocularCalibration,
        fileName: string
    ) => void;
}

function blobToDataUrl(blob: Blob): Promise<string> {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();

        reader.onload = () =>
            resolve(String(reader.result));

        reader.onerror = () =>
            reject(new Error("Unable to read captured image."));

        reader.readAsDataURL(blob);
    });
}

function captureJpeg(
    canvas: HTMLCanvasElement
): Promise<Blob> {
    return new Promise((resolve, reject) => {
        canvas.toBlob(
            (blob) => {
                if (blob) resolve(blob);
                else reject(new Error("Image encoding failed."));
            },
            "image/jpeg",
            0.94
        );
    });
}

export function MonocularCalibrationCapture({
    videoRef,
    cameraActive,
    cameraDeviceId,
    cameraLabel,
    onCalibrationComplete,
}: Props) {
    const [images, setImages] = useState<Blob[]>([]);
    const [columns, setColumns] = useState(9);
    const [rows, setRows] = useState(6);
    const [squareSizeMm, setSquareSizeMm] = useState(22);

    const [busy, setBusy] = useState(false);
    const [message, setMessage] = useState(
        "Start the camera and position the checkerboard."
    );

    const lastCaptureAt = useRef(0);

    const downloadCheckerboard = () => {
        const svg = createStereoCheckerboardSvg({
            columns,
            rows,
            squareSizeMm,
        });

        const blob = new Blob([svg], {
            type: "image/svg+xml;charset=utf-8",
        });

        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");

        anchor.href = url;
        anchor.download =
            `spatial-sketch-checkerboard-${columns}x${rows}-${squareSizeMm}mm.svg`;

        anchor.click();
        URL.revokeObjectURL(url);

        setMessage(
            "Print at 100% scale without resizing."
        );
    };

    const captureFrame = async () => {
        const video = videoRef.current;

        if (
            !video ||
            !cameraActive ||
            video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
        ) {
            setMessage("The laptop camera is not ready.");
            return;
        }

        if (images.length >= 30) {
            setMessage("Maximum of 30 images reached.");
            return;
        }

        if (performance.now() - lastCaptureAt.current < 1000) {
            setMessage("Wait one second before the next capture.");
            return;
        }

        try {
            const canvas = document.createElement("canvas");

            // Preserve the actual camera frame resolution.
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;

            const context = canvas.getContext("2d");

            if (!context) {
                throw new Error("Unable to create capture canvas.");
            }

            // Raw, unmirrored frame. No crop or resize.
            context.drawImage(
                video,
                0,
                0,
                canvas.width,
                canvas.height
            );

            const blob = await captureJpeg(canvas);

            setImages((previous) => [
                ...previous,
                blob,
            ]);

            lastCaptureAt.current = performance.now();

            setMessage(
                `Captured ${images.length + 1}/30 at ` +
                `${canvas.width} × ${canvas.height}.`
            );
        } catch (error) {
            setMessage(
                error instanceof Error
                    ? error.message
                    : "Image capture failed."
            );
        }
    };

    const calibrateCamera = async () => {
        if (images.length < 20) {
            setMessage("Capture at least 20 images first.");
            return;
        }

        setBusy(true);
        setMessage("Preparing images for OpenCV...");

        try {
            const encodedImages = await Promise.all(
                images.map(async (blob, index) => ({
                    name: `checker_${String(index + 1).padStart(3, "0")}.jpg`,
                    data: await blobToDataUrl(blob),
                }))
            );

            setMessage(
                "Running OpenCV camera calibration. Please wait..."
            );

            const response = await fetch(
                "/calibration-api/calibrate",
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json",
                    },
                    body: JSON.stringify({
                        images: encodedImages,
                        columns,
                        rows,
                        squareSizeMm,
                    }),
                }
            );

            const result = await response.json();

            if (!response.ok || !result.ok) {
                throw new Error(
                    result.error || "Calibration failed."
                );
            }

            const parsed = parseMonocularCalibration(
                result.calibration
            );

            const enriched: MonocularCalibration = {
                ...parsed,
                cameraDeviceId: cameraDeviceId || undefined,
                cameraLabel: cameraLabel || undefined,
                importedAt: new Date().toISOString(),
            };

            onCalibrationComplete(
                enriched,
                "camera_intrinsics.json"
            );

            setImages([]);

            setMessage(
                `Calibration successful! ` +
                `${parsed.acceptedImages.length} accepted images. ` +
                `RMS error: ${parsed.rmsReprojectionErrorPx.toFixed(4)} px. ` +
                `Saved camera_intrinsics.json.`
            );
        } catch (error) {
            setMessage(
                error instanceof Error
                    ? error.message
                    : "Calibration failed."
            );
        } finally {
            setBusy(false);
        }
    };

    const resetCaptures = () => {
        if (busy) return;

        setImages([]);
        setMessage("Captured images cleared.");
    };

    return (
        <section className="calibration-panel">
            <div className="calibration-heading">
                <div>
                    <span className="eyebrow">
                        MONOCULAR CALIBRATION · STEP 01
                    </span>

                    <h3>Checkerboard Camera Calibration</h3>

                    <p>
                        Capture 20–30 images and automatically
                        calculate the camera intrinsics.
                    </p>
                </div>

                <span className={`detection-pill ${images.length >= 20 ? "active" : ""
                    }`}>
                    {images.length}/30 CAPTURED
                </span>
            </div>

            <div className="calibration-field">
                <label>Inner corner columns</label>
                <input
                    type="number"
                    min={3}
                    max={20}
                    value={columns}
                    disabled={busy || images.length > 0}
                    onChange={(event) =>
                        setColumns(Number(event.target.value))
                    }
                />
            </div>

            <div className="calibration-field">
                <label>Inner corner rows</label>
                <input
                    type="number"
                    min={3}
                    max={20}
                    value={rows}
                    disabled={busy || images.length > 0}
                    onChange={(event) =>
                        setRows(Number(event.target.value))
                    }
                />
            </div>

            <div className="calibration-field">
                <label>Square size (mm)</label>
                <input
                    type="number"
                    min={5}
                    max={100}
                    step={0.5}
                    value={squareSizeMm}
                    disabled={busy || images.length > 0}
                    onChange={(event) =>
                        setSquareSizeMm(Number(event.target.value))
                    }
                />
            </div>

            <div className="technical-note">
                <strong>Print configuration</strong>
                <p>
                    {columns} × {rows} inner corners,
                    {` ${squareSizeMm} mm `} squares.
                    Print at 100% scale.
                </p>
            </div>

            <div className="background-actions">
                <button
                    type="button"
                    className="secondary-button"
                    onClick={downloadCheckerboard}
                    disabled={busy}
                >
                    Download checkerboard
                </button>

                <button
                    type="button"
                    className="primary-button"
                    onClick={() => void captureFrame()}
                    disabled={
                        !cameraActive ||
                        busy ||
                        images.length >= 30
                    }
                >
                    Capture image ({images.length}/30)
                </button>

                <button
                    type="button"
                    className="secondary-button"
                    onClick={resetCaptures}
                    disabled={busy || images.length === 0}
                >
                    Clear images
                </button>
            </div>

            <div className="calibration-result">
                <span className="eyebrow">
                    CALIBRATION PROGRESS
                </span>

                <div className="metrics-grid">
                    <div>
                        <strong className="metric-value">
                            {images.length}
                        </strong>
                        <small>Captured</small>
                    </div>

                    <div>
                        <strong className="metric-value">
                            {images.length >= 20 ? "READY" : "WAITING"}
                        </strong>
                        <small>Calibration status</small>
                    </div>
                </div>

                <p>{message}</p>
            </div>

            <button
                type="button"
                className="primary-button"
                onClick={() => void calibrateCamera()}
                disabled={busy || images.length < 20}
                style={{
                    width: "100%",
                    marginTop: 12,
                }}
            >
                {busy
                    ? "Calibrating camera..."
                    : "Calibrate Camera"}
            </button>
        </section>
    );
}
