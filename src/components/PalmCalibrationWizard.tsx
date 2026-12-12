import { useEffect, useRef, useState } from "react";
import type { MutableRefObject } from "react";
import type { WidthReading } from "../types/app.types";
import {
    median,
    type CalibrationHandKey,
    type CalibrationPointId,
    type DepthSample,
    type PalmShapeSample,
} from "../vision/depthCalibration";

interface Props {
    cameraActive: boolean;
    recentWidthsRef: MutableRefObject<WidthReading[]>;
    samples: DepthSample[];
    onSamplesChange: (samples: DepthSample[]) => void;
    palmSpanCm: string;
    onPalmSpanChange: (value: string) => void;
    onComplete: (samples: DepthSample[], palmSpanCm: number) => boolean;
    onReset: () => void;
}

const POSITIONS: Array<{
    id: CalibrationPointId;
    label: string;
    shortLabel: string;
    guidance: string;
}> = [
    {
        id: "far",
        label: "Far position",
        shortLabel: "Far",
        guidance: "Arm comfortably extended; keep both palms visible.",
    },
    {
        id: "middle",
        label: "Middle position",
        shortLabel: "Middle",
        guidance: "Bring both palms to a comfortable middle distance.",
    },
    {
        id: "near",
        label: "Short position",
        shortLabel: "Short",
        guidance: "Move both palms closer without cropping either hand.",
    },
];

const DEFAULT_DISTANCES: Record<CalibrationPointId, string> = {
    near: "35",
    middle: "55",
    far: "75",
};

const REQUIRED_FRAMES = 20;
const COUNTDOWN_SECONDS = 5;
const COLLECTION_MS = 1800;
const HANDS: CalibrationHandKey[] = ["left", "right"];

type CapturePhase = "countdown" | "sampling" | null;

function calculateVariation(values: number[], center: number) {
    if (values.length === 0 || center <= 0) return Number.POSITIVE_INFINITY;
    return median(values.map(value => Math.abs(value - center))) / center * 100;
}

function newestHandReadings(readings: WidthReading[]) {
    const now = performance.now();
    const fresh = readings.filter(
        reading => now - reading.timestamp <= 450 && reading.handedness
    );
    const latestLeft = [...fresh].reverse().find(item => item.handedness === "Left");
    const latestRight = [...fresh].reverse().find(item => item.handedness === "Right");

    if (!latestLeft || !latestRight) return null;
    if (Math.abs(latestLeft.timestamp - latestRight.timestamp) > 180) return null;

    return { left: latestLeft, right: latestRight };
}

function hasPairedHands(sample: DepthSample) {
    return Boolean(sample.hands?.left && sample.hands?.right);
}

function summarizeHand(readings: WidthReading[]): {
    measurement: PalmShapeSample;
    widthVariation: number;
    lengthVariation: number;
} | null {
    if (readings.length < REQUIRED_FRAMES) return null;

    const widths = readings.map(reading => reading.width);
    const lengths = readings.map(reading => reading.length);
    const palmWidthPx = median(widths);
    const palmLengthPx = median(lengths);

    return {
        measurement: { palmWidthPx, palmLengthPx },
        widthVariation: calculateVariation(widths, palmWidthPx),
        lengthVariation: calculateVariation(lengths, palmLengthPx),
    };
}

export function PalmCalibrationWizard({
    cameraActive,
    recentWidthsRef,
    samples,
    onSamplesChange,
    palmSpanCm,
    onPalmSpanChange,
    onComplete,
    onReset,
}: Props) {
    const [distances, setDistances] = useState(DEFAULT_DISTANCES);
    const [collectingPosition, setCollectingPosition] = useState<CalibrationPointId | null>(null);
    const [capturePhase, setCapturePhase] = useState<CapturePhase>(null);
    const [countdown, setCountdown] = useState<number | null>(null);
    const [progress, setProgress] = useState(0);
    const [message, setMessage] = useState(
        "Capture each distance with both palms visible. The camera records the left and right hand together."
    );
    const [pairedHandsVisible, setPairedHandsVisible] = useState(false);
    const timerRef = useRef<number | null>(null);

    const collecting = collectingPosition !== null;
    const completeCount = POSITIONS.filter(position =>
        samples.some(sample => sample.id === position.id && hasPairedHands(sample))
    ).length;
    const pairVisible = cameraActive && pairedHandsVisible;

    useEffect(() => {
        if (!cameraActive) return;

        const visibilityTimer = window.setInterval(() => {
            setPairedHandsVisible(
                Boolean(newestHandReadings(recentWidthsRef.current))
            );
        }, 150);

        return () => window.clearInterval(visibilityTimer);
    }, [cameraActive, recentWidthsRef]);

    const stopTimer = () => {
        if (timerRef.current !== null) {
            window.clearInterval(timerRef.current);
            timerRef.current = null;
        }
    };

    useEffect(() => () => {
        if (timerRef.current !== null) {
            window.clearInterval(timerRef.current);
            timerRef.current = null;
        }
    }, []);

    const cancelCapture = (nextMessage?: string) => {
        stopTimer();
        setCollectingPosition(null);
        setCapturePhase(null);
        setCountdown(null);
        setProgress(0);
        if (nextMessage) setMessage(nextMessage);
    };

    const resetWizard = () => {
        cancelCapture();
        setDistances(DEFAULT_DISTANCES);
        setMessage("Calibration reset. Capture Far, Middle and Short again.");
        onReset();
    };

    const updateDistance = (positionId: CalibrationPointId, value: string) => {
        setDistances(previous => ({ ...previous, [positionId]: value }));

        // A distance is part of the calibration measurement, not just a UI
        // label. Changing it invalidates every captured point and the active
        // model so stale pixel measurements cannot be paired with new values.
        if (samples.length > 0) {
            onReset();
            setMessage("A distance changed. Capture Far, Middle and Short again to rebuild the depth model.");
        }
    };

    const capturePosition = (positionId: CalibrationPointId) => {
        if (!cameraActive) {
            setMessage("Start the primary camera before capturing palm measurements.");
            return;
        }

        const initialPair = newestHandReadings(recentWidthsRef.current);
        if (!initialPair) {
            setMessage("Show both hands to the camera together. Keep both palms fully visible, facing forward.");
            return;
        }

        const distanceCm = Number(distances[positionId]);
        if (!Number.isFinite(distanceCm) || distanceCm < 10 || distanceCm > 300) {
            setMessage("Enter a valid camera-to-palm distance between 10 and 300 cm.");
            return;
        }

        const span = Number(palmSpanCm);
        if (!Number.isFinite(span) || span < 3 || span > 15) {
            setMessage("Enter your measured physical palm span (3–15 cm) in the field above.");
            return;
        }

        // Old saved one-hand samples cannot create separate models for each
        // hand. Start a clean three-distance paired calibration rather than
        // mixing legacy and new measurements.
        if (samples.some(sample => !hasPairedHands(sample))) {
            onReset();
            setMessage("Replacing the saved single-hand calibration. Capture all three distances with both hands.");
        }

        // Stop using a previously completed model while one of its points is
        // being replaced. The other paired samples remain available in this
        // wizard and are retained when the new point is committed.
        if (samples.some(sample => sample.id === positionId && hasPairedHands(sample))) {
            onReset();
        }

        stopTimer();
        setCollectingPosition(positionId);
        setCapturePhase("countdown");
        setCountdown(COUNTDOWN_SECONDS);
        setProgress(0);
        setMessage(`Get both palms ready for the ${positionId} position.`);

        const captured: Record<CalibrationHandKey, WidthReading[]> = {
            left: [],
            right: [],
        };
        const lastTimestamp: Record<CalibrationHandKey, number> = {
            left: initialPair.left.timestamp,
            right: initialPair.right.timestamp,
        };

        const countdownStartedAt = performance.now();
        let samplingStartedAt: number | null = null;
        let phase: CapturePhase = "countdown";

        timerRef.current = window.setInterval(() => {
            const now = performance.now();

            if (phase === "countdown") {
                const elapsed = now - countdownStartedAt;
                const remaining = Math.max(
                    0,
                    COUNTDOWN_SECONDS - Math.floor(elapsed / 1000)
                );
                setCountdown(remaining || 1);

                if (elapsed < COUNTDOWN_SECONDS * 1000) return;

                if (!newestHandReadings(recentWidthsRef.current)) {
                    cancelCapture("Both hands must remain visible. Capture cancelled; position both palms and try again.");
                    return;
                }

                phase = "sampling";
                samplingStartedAt = now;
                setCapturePhase("sampling");
                setCountdown(null);
                setMessage("Capturing both hands. Hold your palms steady until the progress bar finishes.");
                lastTimestamp.left = now;
                lastTimestamp.right = now;
            }

            if (phase !== "sampling" || samplingStartedAt === null) return;

            for (const reading of recentWidthsRef.current) {
                if (!reading.handedness || reading.timestamp <= lastTimestamp[reading.handedness.toLowerCase() as CalibrationHandKey]) {
                    continue;
                }

                const handKey = reading.handedness.toLowerCase() as CalibrationHandKey;
                captured[handKey].push(reading);
                lastTimestamp[handKey] = reading.timestamp;
            }

            const sampleElapsed = now - samplingStartedAt;
            setProgress(Math.min(100, (sampleElapsed / COLLECTION_MS) * 100));
            if (sampleElapsed < COLLECTION_MS) return;

            cancelCapture();

            // Only use readings recorded in the exact same inference frame.
            // This prevents one hand's measurements from being combined with
            // another hand captured at a different moment.
            const rightByTimestamp = new Map(
                captured.right.map(reading => [reading.timestamp, reading])
            );
            const pairedLeft: WidthReading[] = [];
            const pairedRight: WidthReading[] = [];

            for (const leftReading of captured.left) {
                const rightReading = rightByTimestamp.get(leftReading.timestamp);
                if (!rightReading) continue;
                pairedLeft.push(leftReading);
                pairedRight.push(rightReading);
            }

            const left = summarizeHand(pairedLeft);
            const right = summarizeHand(pairedRight);
            if (!left || !right) {
                setMessage(
                    `Only ${pairedLeft.length} paired camera frames were captured. Both palms must be detected in the same frame; keep them fully visible and retry.`
                );
                return;
            }

            const worstWidthVariation = Math.max(left.widthVariation, right.widthVariation);
            const worstLengthVariation = Math.max(left.lengthVariation, right.lengthVariation);
            if (worstWidthVariation > 5 || worstLengthVariation > 7) {
                setMessage(
                    `Palm movement was too high (width ${worstWidthVariation.toFixed(1)}%, length ${worstLengthVariation.toFixed(1)}%). Hold both palms still and retry.`
                );
                return;
            }

            const nextSample: DepthSample = {
                id: positionId,
                distanceCm,
                palmWidthPx: median([
                    left.measurement.palmWidthPx,
                    right.measurement.palmWidthPx,
                ]),
                palmLengthPx: median([
                    left.measurement.palmLengthPx,
                    right.measurement.palmLengthPx,
                ]),
                hands: {
                    left: left.measurement,
                    right: right.measurement,
                },
            };

            const nextSamples = [
                ...samples.filter(sample =>
                    sample.id !== positionId && hasPairedHands(sample)
                ),
                nextSample,
            ].sort(
                (a, b) => POSITIONS.findIndex(item => item.id === a.id) -
                    POSITIONS.findIndex(item => item.id === b.id)
            );

            if (nextSamples.length === 3) {
                const farDistance = nextSamples.find(sample => sample.id === "far")?.distanceCm ?? 0;
                const middleDistance = nextSamples.find(sample => sample.id === "middle")?.distanceCm ?? 0;
                const shortDistance = nextSamples.find(sample => sample.id === "near")?.distanceCm ?? 0;

                if (!(farDistance > middleDistance && middleDistance > shortDistance)) {
                    setMessage("Use three distinct distances in order: Far must be greatest, Middle next, and Short closest. Correct the values, then capture all three positions again.");
                    return;
                }

                onSamplesChange(nextSamples);
                const completed = onComplete(nextSamples, span);
                setMessage(
                    completed
                        ? "Both-hand calibration completed. Left and right palms now have independent depth models."
                        : "Calibration validation failed. Check the distances and repeat the measurements."
                );
            } else {
                onSamplesChange(nextSamples);
                const remaining = POSITIONS.filter(position =>
                    !nextSamples.some(sample => sample.id === position.id)
                ).map(position => position.shortLabel);
                setMessage(
                    `${positionId[0].toUpperCase()}${positionId.slice(1)} position captured for both hands. Still needed: ${remaining.join(" and ")}.`
                );
            }
        }, 50);
    };

    return (
        <section className="calibration-panel palm-calibration-wizard">
            <div className="calibration-heading">
                <div>
                    <span className="eyebrow">DEPTH SETUP</span>
                    <h3>Palm calibration</h3>
                    <p>
                        Capture both hands together at three measured distances. Each hand is calibrated independently.
                    </p>
                </div>
                <span className={`detection-pill ${completeCount === 3 ? "active" : ""}`}>
                    {completeCount}/3 positions
                </span>
            </div>

            <div className="calibration-field palm-span-field">
                <label htmlFor="wizard-palm-span">Physical palm span (cm)</label>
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
                <small>Measure from the index MCP to the pinky MCP. This value is used for camera projection.</small>
            </div>

            <div className="palm-capture-list">
                {POSITIONS.map(position => {
                    const saved = samples.find(sample =>
                        sample.id === position.id && hasPairedHands(sample)
                    );
                    const handSamples = saved?.hands;
                    const isActive = collectingPosition === position.id;

                    return (
                        <article className={`palm-capture-card${isActive ? " is-capturing" : ""}`} key={position.id}>
                            <div className="palm-capture-card-top">
                                <div>
                                    <span className="palm-step-label">{position.shortLabel.toUpperCase()} DISTANCE</span>
                                    <h4>{position.label}</h4>
                                    <p className="palm-position-guidance">{position.guidance}</p>
                                </div>
                                <span className={`palm-capture-status${saved ? " is-complete" : ""}`}>
                                    {saved ? "Captured" : "Not captured"}
                                </span>
                            </div>

                            <div className="calibration-field">
                                <label htmlFor={`wizard-${position.id}`}>Camera-to-palm distance (cm)</label>
                                <input
                                    id={`wizard-${position.id}`}
                                    type="number"
                                    min="10"
                                    max="300"
                                    value={distances[position.id]}
                                    disabled={collecting}
                                    onChange={event => updateDistance(position.id, event.target.value)}
                                />
                            </div>

                            <div className="palm-hand-measurements">
                                {HANDS.map(hand => {
                                    const handData = handSamples?.[hand];
                                    return (
                                        <div className="palm-hand-measurement" key={hand}>
                                            <strong>{hand === "left" ? "Left hand" : "Right hand"}</strong>
                                            <span>
                                                {handData
                                                    ? `${handData.palmWidthPx.toFixed(1)} × ${handData.palmLengthPx.toFixed(1)} px`
                                                    : "Waiting for capture"}
                                            </span>
                                        </div>
                                    );
                                })}
                            </div>

                            <button
                                type="button"
                                className={saved ? "secondary-button sample-button" : "primary-button sample-button"}
                                onClick={() => capturePosition(position.id)}
                                disabled={!cameraActive || collecting}
                            >
                                {isActive
                                    ? capturePhase === "countdown"
                                        ? `Starting in ${countdown ?? 5}…`
                                        : "Capturing both hands…"
                                    : saved
                                        ? "Retake both hands"
                                        : `Capture ${position.shortLabel.toLowerCase()} distance`}
                            </button>
                        </article>
                    );
                })}
            </div>

            {collecting && (
                <div className="palm-capture-live" aria-live="polite">
                    {capturePhase === "countdown" ? (
                        <>
                            <div className="palm-countdown-number">{countdown ?? COUNTDOWN_SECONDS}</div>
                            <div>
                                <strong>Get both palms in position</strong>
                                <p>Capture starts when the countdown reaches zero.</p>
                            </div>
                        </>
                    ) : (
                        <>
                            <div className="palm-capture-spinner" aria-hidden="true" />
                            <div className="palm-capture-progress-copy">
                                <strong>Measuring left and right palms</strong>
                                <p>Keep both hands visible and still.</p>
                                <div className="palm-progress-track">
                                    <div style={{ width: `${progress}%` }} />
                                </div>
                            </div>
                        </>
                    )}
                    <button type="button" className="secondary-button" onClick={() => cancelCapture("Capture cancelled.")}>Cancel</button>
                </div>
            )}

            <div className="palm-pair-status">
                <span className={`status-dot${pairVisible ? " is-live" : ""}`} />
                {pairVisible
                    ? "Both hands detected — ready for paired capture"
                    : "Show both hands together to enable paired capture"}
            </div>

            <div className="technical-note">
                <strong>How to capture</strong>
                <p>Face both palms towards the camera, spread your fingers naturally and keep your wrists straight. Enter the measured camera distance for each position.</p>
                <p>{message}</p>
            </div>

            <div className="palm-wizard-actions">
                <span>{completeCount === 3 ? "All three distances captured" : `${3 - completeCount} distance${3 - completeCount === 1 ? "" : "s"} remaining`}</span>
                <button type="button" className="secondary-button" onClick={resetWizard} disabled={collecting}>Reset calibration</button>
            </div>
        </section>
    );
}
