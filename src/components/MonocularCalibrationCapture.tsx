
import { useRef, useState } from "react";
import type { RefObject } from "react";
import { createStereoCheckerboardSvg } from "../utils/stereoCheckerboard";

interface MonocularCalibrationCaptureProps {
    videoRef: RefObject<HTMLVideoElement | null>;
    cameraActive: boolean;
}

export function MonocularCalibrationCapture({
    videoRef,
    cameraActive,
}: MonocularCalibrationCaptureProps) {
    const [captures, setCaptures] = useState(0);
    const [columns, setColumns] = useState(9);
    const [rows, setRows] = useState(6);
    const [squareSizeMm, setSquareSizeMm] = useState(22);
    const [message, setMessage] = useState(
        "Start the camera before capturing calibration images."
    );

    const lastCaptureAt = useRef(0);

    const downloadBlob = (blob: Blob, filename: string) => {
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");

        anchor.href = url;
        anchor.download = filename;
        anchor.click();

        URL.revokeObjectURL(url);
    };

    const downloadCheckerboard = () => {
        const svg = createStereoCheckerboardSvg({
            columns,
            rows,
            squareSizeMm,
        });

        downloadBlob(
            new Blob([svg], {
                type: "image/svg+xml;charset=utf-8",
            }),
            `spatial-sketch-checkerboard-${columns}x${rows}-${squareSizeMm}mm.svg`
        );

        setMessage(
            "Checkerboard downloaded. Print it at 100% scale without fitting or resizing."
        );
    };

    const captureFrame = () => {
        const video = videoRef.current;

        if (
            !video ||
            !cameraActive ||
            video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
        ) {
            setMessage("The laptop camera is not ready.");
            return;
        }

        if (
            video.videoWidth < 320 ||
            video.videoHeight < 240
        ) {
            setMessage("Camera resolution is too low.");
            return;
        }

        const now = performance.now();

        if (now - lastCaptureAt.current < 1000) {
            setMessage("Wait a moment before capturing another frame.");
            return;
        }

        const canvas = document.createElement("canvas");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const context = canvas.getContext("2d");

        if (!context) {
            setMessage("Unable to create the capture canvas.");
            return;
        }

        // Capture the unmirrored camera frame.
        context.drawImage(
            video,
            0,
            0,
            canvas.width,
            canvas.height
        );

        const nextNumber = captures + 1;
        const filename =
            `checker_${String(nextNumber).padStart(3, "0")}.png`;

        canvas.toBlob((blob) => {
            if (!blob) {
                setMessage("Image capture failed.");
                return;
            }

            downloadBlob(blob, filename);
            setCaptures(nextNumber);
            lastCaptureAt.current = performance.now();

            setMessage(
                `${filename} captured at ${canvas.width} × ${canvas.height}.`
            );
        }, "image/png");
    };

    const resetCounter = () => {
        setCaptures(0);
        setMessage(
            "Capture counter reset. Keep previous images in a separate folder."
        );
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
                        Capture multiple views of a printed checkerboard
                        using the active laptop camera.
                    </p>
                </div>

                <span className={`detection-pill ${captures >= 15 ? "active" : ""}`}>
                    {captures} CAPTURED
                </span>
            </div>

            <div className="calibration-field">
                <label>Inner corner columns</label>
                <input
                    type="number"
                    min={3}
                    max={20}
                    value={columns}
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
                    onChange={(event) =>
                        setSquareSizeMm(Number(event.target.value))
                    }
                />
            </div>

            <div className="technical-note">
                <strong>Print configuration</strong>
                <p>
                    Use {columns} × {rows} inner corners, with
                    {` ${squareSizeMm} mm `} squares. Print at 100% scale.
                    Measure the printed squares with a ruler.
                </p>
            </div>

            <div className="background-actions">
                <button
                    type="button"
                    className="secondary-button"
                    onClick={downloadCheckerboard}
                    disabled={
                        columns < 3 ||
                        rows < 3 ||
                        squareSizeMm <= 0
                    }
                >
                    Download checkerboard
                </button>

                <button
                    type="button"
                    className="primary-button"
                    onClick={captureFrame}
                    disabled={!cameraActive}
                >
                    Capture checkerboard image
                </button>

                <button
                    type="button"
                    className="secondary-button"
                    onClick={resetCounter}
                >
                    Reset counter
                </button>
            </div>

            <div className="calibration-result">
                <div>
                    <span className="eyebrow">CAPTURE STATUS</span>
                    <p>{message}</p>
                    <p>
                        Recommended: 20–30 images with different
                        board positions and orientations.
                    </p>
                </div>
            </div>
        </section>
    );
}
