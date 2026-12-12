
import { useEffect, useRef, useState } from "react";
import type { MutableRefObject } from "react";
import type { WidthReading } from "../types/app.types";
import {
    median,
    type DepthSample,
    type CalibrationPointId,
} from "../vision/depthCalibration";

interface Props {
    cameraActive: boolean;
    handDetected: boolean;
    recentWidthsRef: MutableRefObject<WidthReading[]>;
    samples: DepthSample[];
    onSamplesChange: (samples: DepthSample[]) => void;
    palmSpanCm: string;
    onPalmSpanChange: (value: string) => void;
    onComplete: (
        samples: DepthSample[],
        palmSpanCm: number
    ) => boolean;
    onReset: () => void;
}

const POSITIONS: Array<{
    id: CalibrationPointId;
    label: string;
}> = [
        { id: "near", label: "Near position" },
        { id: "middle", label: "Middle position" },
        { id: "far", label: "Far position" },
    ];

const DEFAULT_DISTANCES: Record<CalibrationPointId, string> = {
    near: "35",
    middle: "55",
    far: "75",
};

function calculateVariation(values: number[], center: number) {
    return median(values.map(value => Math.abs(value - center)))
        / center * 100;
}

export function PalmCalibrationWizard({
    cameraActive,
    handDetected,
    recentWidthsRef,
    samples,
    onSamplesChange,
    palmSpanCm,
    onPalmSpanChange,
    onComplete,
    onReset,
}: Props) {
    const [distances, setDistances] =
        useState(DEFAULT_DISTANCES);
    const [collecting, setCollecting] = useState(false);
    const [progress, setProgress] = useState(0);
    const [message, setMessage] = useState(
        "Start the camera and position your palm."
    );

    const cancelRef = useRef<number | null>(null);

    useEffect(() => () => {
        if (cancelRef.current !== null) {
            window.clearInterval(cancelRef.current);
        }
    }, []);

    const currentIndex = POSITIONS.findIndex(
        position => !samples.some(sample => sample.id === position.id)
    );

    const currentPosition =
        POSITIONS[currentIndex] ?? null;

    const cancelCollection = () => {
        if (cancelRef.current !== null) {
            window.clearInterval(cancelRef.current);
            cancelRef.current = null;
        }

        setCollecting(false);
        setProgress(0);
    };

    const resetWizard = () => {
        cancelCollection();
        setDistances(DEFAULT_DISTANCES);
        setMessage("Calibration reset. Start again.");
        onReset();
    };

    const captureAutomatically = () => {
        if (!cameraActive || !handDetected || !currentPosition) {
            setMessage("Start the camera and show your palm.");
            return;
        }

        const distanceCm = Number(
            distances[currentPosition.id]
        );

        if (
            !Number.isFinite(distanceCm) ||
            distanceCm < 10 ||
            distanceCm > 300
        ) {
            setMessage("Enter a valid distance between 10 and 300 cm.");
            return;
        }

        const span = Number(palmSpanCm);

        if (
            !Number.isFinite(span) ||
            span < 3 ||
            span > 15
        ) {
            setMessage(
                "Enter your measured physical palm span (3–15 cm)."
            );
            return;
        }

        cancelCollection();

        setCollecting(true);
        setProgress(0);
        setMessage("Collecting stable palm measurements...");

        const readings: WidthReading[] = [];
        let lastTimestamp = -1;
        const startedAt = performance.now();

        cancelRef.current = window.setInterval(() => {
            const now = performance.now();

            const latest = recentWidthsRef.current.at(-1);

            if (
                latest &&
                latest.timestamp !== lastTimestamp &&
                now - latest.timestamp < 300
            ) {
                readings.push(latest);
                lastTimestamp = latest.timestamp;
            }

            setProgress(
                Math.min(100, ((now - startedAt) / 1500) * 100)
            );

            if (now - startedAt < 1500) return;

            cancelCollection();

            if (readings.length < 20) {
                setMessage(
                    `Only ${readings.length} valid frames collected. ` +
                    "Keep your palm visible and try again."
                );
                return;
            }

            const widths = readings.map(item => item.width);
            const lengths = readings.map(item => item.length);

            const palmWidthPx = median(widths);
            const palmLengthPx = median(lengths);

            const widthVariation = calculateVariation(
                widths,
                palmWidthPx
            );

            const lengthVariation = calculateVariation(
                lengths,
                palmLengthPx
            );

            if (
                widthVariation > 5 ||
                lengthVariation > 7
            ) {
                setMessage(
                    `Unstable measurements: width ${widthVariation.toFixed(1)}%, ` +
                    `length ${lengthVariation.toFixed(1)}%. Hold your palm still.`
                );
                return;
            }

            const newSample: DepthSample = {
                id: currentPosition.id,
                distanceCm,
                palmWidthPx,
                palmLengthPx,
            };

            const nextSamples = [
                ...samples.filter(
                    sample => sample.id !== newSample.id
                ),
                newSample,
            ].sort(
                (a, b) =>
                    POSITIONS.findIndex(p => p.id === a.id) -
                    POSITIONS.findIndex(p => p.id === b.id)
            );

            onSamplesChange(nextSamples);

            const nextPosition = POSITIONS.find(
                position =>
                    !nextSamples.some(
                        sample => sample.id === position.id
                    )
            );

            if (nextSamples.length === 3) {
                setMessage(
                    "All positions collected. Validating calibration..."
                );

                const completed = onComplete(nextSamples, span);

                setMessage(
                    completed
                        ? "Calibration completed successfully."
                        : "Calibration validation failed. Please repeat the measurements."
                );
            } else {
                setMessage(
                    `${currentPosition.label} captured successfully. ` +
                    `Move your palm to the ${nextPosition?.label.toLowerCase()} ` +
                    "and update the distance if necessary."
                );
            }
        }, 50);
    };

    return (
        <section className="calibration-panel">
            <div className="calibration-heading">
                <div>
                    <span className="eyebrow">
                        AUTOMATIC CALIBRATION
                    </span>
                    <h3>Palm Calibration Wizard</h3>
                    <p>
                        Automatically collect and validate three
                        palm measurements.
                    </p>
                </div>

                <span className={`detection-pill ${samples.length === 3 ? "active" : ""
                    }`}>
                    {samples.length}/3 COMPLETE
                </span>
            </div>

            <div className="calibration-field">
                <label htmlFor="wizard-palm-span">
                    Physical palm span (cm)
                </label>

                <input
                    id="wizard-palm-span"
                    type="number"
                    min="3"
                    max="15"
                    step="0.1"
                    value={palmSpanCm}
                    onChange={event => onPalmSpanChange(event.target.value)}
                    placeholder="Measure landmarks 5–17"
                    disabled={collecting}
                />

                <small>
                    Measure between the centres of the index MCP
                    and pinky MCP joints.
                </small>
            </div>

            <div className="calibration-grid">
                {POSITIONS.map(position => {
                    const saved = samples.find(
                        sample => sample.id === position.id
                    );

                    return (
                        <div
                            className="calibration-card"
                            key={position.id}
                        >
                            <div className="calibration-card-heading">
                                <strong>{position.label}</strong>
                                <span className={
                                    saved ? "sample-complete" : ""
                                }>
                                    {saved ? "Captured" : "Pending"}
                                </span>
                            </div>

                            <label htmlFor={`wizard-${position.id}`}>
                                Camera-to-palm distance (cm)
                            </label>

                            <input
                                id={`wizard-${position.id}`}
                                type="number"
                                min="10"
                                max="300"
                                value={distances[position.id]}
                                disabled={collecting || Boolean(saved)}
                                onChange={event =>
                                    setDistances(previous => ({
                                        ...previous,
                                        [position.id]: event.target.value,
                                    }))
                                }
                            />

                            <div className="sample-measurement">
                                <span>Palm width</span>
                                <strong>
                                    {saved
                                        ? `${saved.palmWidthPx.toFixed(1)} px`
                                        : "--"}
                                </strong>
                            </div>

                            <div className="sample-measurement">
                                <span>Palm length</span>
                                <strong>
                                    {saved?.palmLengthPx
                                        ? `${saved.palmLengthPx.toFixed(1)} px`
                                        : "--"}
                                </strong>
                            </div>

                            {currentPosition?.id === position.id && (
                                <span className="eyebrow">
                                    CURRENT POSITION
                                </span>
                            )}
                        </div>
                    );
                })}
            </div>

            {collecting && (
                <div className="pipeline-card">
                    <strong>Collecting measurements</strong>
                    <div style={{
                        height: 7,
                        background: "#263449",
                        borderRadius: 8,
                        overflow: "hidden",
                    }}>
                        <div style={{
                            width: `${progress}%`,
                            height: "100%",
                            background: "#38bdf8",
                            transition: "width 50ms linear",
                        }} />
                    </div>
                    <small>{Math.round(progress)}%</small>
                </div>
            )}

            <div className="technical-note">
                <strong>Calibration instructions</strong>
                <p>
                    Face your palm towards the camera, spread your
                    fingers naturally and keep your wrist straight.
                    Move your palm between the three measured distances.
                </p>
                <p>
                    {message}
                </p>
            </div>

            <div className="background-actions">
                <button
                    className="primary-button"
                    onClick={captureAutomatically}
                    disabled={
                        !cameraActive ||
                        !handDetected ||
                        collecting ||
                        !currentPosition
                    }
                >
                    {collecting
                        ? "Collecting..."
                        : currentPosition
                            ? `Capture ${currentPosition.label}`
                            : "All positions captured"}
                </button>

                {collecting && (
                    <button
                        className="secondary-button"
                        onClick={cancelCollection}
                    >
                        Cancel
                    </button>
                )}

                <button
                    className="secondary-button"
                    onClick={resetWizard}
                >
                    Reset wizard
                </button>
            </div>
        </section>
    );
}
