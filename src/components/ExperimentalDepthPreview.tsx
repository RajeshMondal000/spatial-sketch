
import { useEffect, useRef, useState } from "react";
import type { MutableRefObject, RefObject } from "react";
import type { DepthFrame } from "../vision/depthEstimation";
type DepthEstimator = (
    image: HTMLCanvasElement
) => Promise<{
    depth: {
        data: Uint8Array;
        width: number;
        height: number;
        channels: number;
    };
}>;

type DepthStatus =
    | "disabled"
    | "loading"
    | "ready"
    | "processing"
    | "error";

interface ExperimentalDepthPreviewProps {
    videoRef: RefObject<HTMLVideoElement | null>;
    enabled: boolean;
    depthFrameRef: MutableRefObject<DepthFrame | null>;
}

interface DepthMetrics {
    variation: number;
    spatialDetail: number;
    frameConsistency: number | null;
    quality: "Low variation" | "Moderate variation" | "Strong variation";
}

function normalizeDepthMap(
    data: Uint8Array,
    width: number,
    height: number,
    channels: number
): Float32Array {
    const pixelCount = width * height;
    const values = new Uint8Array(pixelCount);

    for (let i = 0; i < pixelCount; i++) {
        values[i] = data[i * channels];
    }

    const sorted = Array.from(values).sort((a, b) => a - b);

    const low = sorted[Math.floor(pixelCount * 0.05)] ?? 0;
    const high = sorted[Math.floor(pixelCount * 0.95)] ?? 255;
    const range = Math.max(high - low, 1);

    const normalized = new Float32Array(pixelCount);

    for (let i = 0; i < pixelCount; i++) {
        normalized[i] = Math.max(
            0,
            Math.min(1, (values[i] - low) / range)
        );
    }

    return normalized;
}

function calculateDepthMetrics(
    current: Float32Array,
    previous: Float32Array | null,
    width: number,
    height: number
): DepthMetrics {
    const count = current.length;

    let sum = 0;

    for (let i = 0; i < count; i++) {
        sum += current[i];
    }

    const mean = sum / count;

    let variance = 0;

    for (let i = 0; i < count; i++) {
        const difference = current[i] - mean;
        variance += difference * difference;
    }

    const standardDeviation = Math.sqrt(variance / count);
    const variation = Math.min(100, standardDeviation * 250);

    let gradientSum = 0;
    let gradientCount = 0;

    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const index = y * width + x;

            if (x + 1 < width) {
                gradientSum += Math.abs(
                    current[index] - current[index + 1]
                );
                gradientCount++;
            }

            if (y + 1 < height) {
                gradientSum += Math.abs(
                    current[index] - current[index + width]
                );
                gradientCount++;
            }
        }
    }

    const averageGradient =
        gradientCount > 0 ? gradientSum / gradientCount : 0;

    const spatialDetail = Math.min(
        100,
        averageGradient * 500
    );

    let frameConsistency: number | null = null;

    if (previous && previous.length === current.length) {
        let differenceSum = 0;

        for (let i = 0; i < count; i++) {
            differenceSum += Math.abs(current[i] - previous[i]);
        }

        frameConsistency = Math.max(
            0,
            Math.min(100, (1 - differenceSum / count) * 100)
        );
    }

    let quality: DepthMetrics["quality"] = "Low variation";

    if (variation >= 18) {
        quality = "Strong variation";
    } else if (variation >= 8) {
        quality = "Moderate variation";
    }

    return {
        variation,
        spatialDetail,
        frameConsistency,
        quality,
    };
}

/**
 * Builds a binary foreground mask.
 *
 * Hysteresis:
 * - New foreground pixels must cross threshold + margin.
 * - Existing foreground pixels remain foreground until they
 *   fall below threshold - margin.
 *
 * This reduces rapid mask switching near the threshold.
 */
function createDepthMask(
    depth: Float32Array,
    previousMask: Uint8Array | null,
    threshold: number,
    brightMeansNear: boolean
): Uint8Array {
    const mask = new Uint8Array(depth.length);
    const hysteresisMargin = 0.035;

    for (let i = 0; i < depth.length; i++) {
        const value = brightMeansNear
            ? depth[i]
            : 1 - depth[i];

        const wasForeground = previousMask?.[i] === 1;

        const enterThreshold = Math.min(
            1,
            threshold + hysteresisMargin
        );

        const exitThreshold = Math.max(
            0,
            threshold - hysteresisMargin
        );

        const isForeground = wasForeground
            ? value >= exitThreshold
            : value >= enterThreshold;

        mask[i] = isForeground ? 1 : 0;
    }

    return mask;
}

/**
 * Removes isolated mask pixels using a 3x3 majority filter.
 *
 * A pixel remains foreground when at least five of its
 * neighboring pixels are also foreground.
 */
function cleanDepthMask(
    source: Uint8Array,
    width: number,
    height: number
): Uint8Array {
    const result = new Uint8Array(source.length);

    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            let foregroundCount = 0;
            let neighborCount = 0;

            for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                    const nx = x + dx;
                    const ny = y + dy;

                    if (
                        nx < 0 ||
                        nx >= width ||
                        ny < 0 ||
                        ny >= height
                    ) {
                        continue;
                    }

                    neighborCount++;

                    if (source[ny * width + nx] === 1) {
                        foregroundCount++;
                    }
                }
            }

            result[y * width + x] =
                foregroundCount >= Math.ceil(neighborCount * 0.55)
                    ? 1
                    : 0;
        }
    }

    return result;
}

function drawDepthMap(
    canvas: HTMLCanvasElement,
    depth: Float32Array,
    width: number,
    height: number
) {
    const context = canvas.getContext("2d");

    if (!context) return;

    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }

    const imageData = context.createImageData(width, height);

    for (let i = 0; i < depth.length; i++) {
        const value = Math.round(depth[i] * 255);
        const pixel = i * 4;

        imageData.data[pixel] = value;
        imageData.data[pixel + 1] = value;
        imageData.data[pixel + 2] = value;
        imageData.data[pixel + 3] = 255;
    }

    context.putImageData(imageData, 0, 0);
}

function drawForegroundMask(
    canvas: HTMLCanvasElement,
    mask: Uint8Array,
    width: number,
    height: number
) {
    const context = canvas.getContext("2d");

    if (!context) return;

    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }

    const imageData = context.createImageData(width, height);

    for (let i = 0; i < mask.length; i++) {
        const value = mask[i] === 1 ? 255 : 0;
        const pixel = i * 4;

        imageData.data[pixel] = value;
        imageData.data[pixel + 1] = value;
        imageData.data[pixel + 2] = value;
        imageData.data[pixel + 3] = 255;
    }

    context.putImageData(imageData, 0, 0);
}

export function ExperimentalDepthPreview({
    videoRef,
    enabled,
    depthFrameRef,
}: ExperimentalDepthPreviewProps) {
    const depthCanvasRef = useRef<HTMLCanvasElement>(null);
    const maskCanvasRef = useRef<HTMLCanvasElement>(null);

    const thresholdRef = useRef(0.62);
    const directionRef = useRef(true);

    const [threshold, setThreshold] = useState(0.62);
    const [brightMeansNear, setBrightMeansNear] = useState(true);

    const [status, setStatus] = useState<DepthStatus>("disabled");
    const [backend, setBackend] = useState("Not initialized");
    const [latency, setLatency] = useState<number | null>(null);
    const [metrics, setMetrics] = useState<DepthMetrics | null>(null);
    const [foregroundPercentage, setForegroundPercentage] =
        useState<number | null>(null);
    const [error, setError] = useState("");

    useEffect(() => {
        thresholdRef.current = threshold;
        directionRef.current = brightMeansNear;
    }, [threshold, brightMeansNear]);

    useEffect(() => {
        if (!enabled) {
            const depthCanvas = depthCanvasRef.current;
            const maskCanvas = maskCanvasRef.current;
            depthFrameRef.current = null;

            depthCanvas?.getContext("2d")?.clearRect(
                0,
                0,
                depthCanvas.width,
                depthCanvas.height
            );

            maskCanvas?.getContext("2d")?.clearRect(
                0,
                0,
                maskCanvas.width,
                maskCanvas.height
            );

            return;
        }

        let active = true;
        let estimator: DepthEstimator | null = null;

        let animationId = 0;
        let lastInferenceAt = 0;
        let lastVideoTime = -1;
        let inFlight = false;

        let previousRawDepth: Float32Array | null = null;
        let smoothedDepth: Float32Array | null = null;
        let previousMask: Uint8Array | null = null;

        let previousWidth = 0;
        let previousHeight = 0;

        const inputCanvas = document.createElement("canvas");
        inputCanvas.width = 320;
        inputCanvas.height = 240;

        const inputContext = inputCanvas.getContext("2d");

        const smoothingAlpha = 0.45;

        const initialize = async () => {
            setStatus("loading");
            setError("");

            try {
                const { env, pipeline } = await import("@huggingface/transformers");

                // Use the exact ONNX Runtime version from package-lock.json.
                const wasmBackend = env.backends.onnx.wasm;
                if (wasmBackend) {
                    wasmBackend.wasmPaths =
                        "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/";
                }

                if (!active) return;

                const createEstimator = async (
                    device: "webgpu" | "wasm"
                ) => {
                    const result = await pipeline(
                        "depth-estimation",
                        "onnx-community/depth-anything-v2-small",
                        { device }
                    );

                    return result as unknown as DepthEstimator;
                };

                let loadedBackend: "webgpu" | "wasm" = "wasm";

                if ("gpu" in navigator) {
                    try {
                        estimator = await createEstimator("webgpu");
                        loadedBackend = "webgpu";
                    } catch (gpuError) {
                        console.warn(
                            "[SpatialSketch] WebGPU initialization failed. Falling back to WASM.",
                            gpuError
                        );
                    }
                }

                if (!estimator) {
                    estimator = await createEstimator("wasm");
                    loadedBackend = "wasm";
                }

                if (!active) return;

                setBackend(
                    loadedBackend === "webgpu" ? "WebGPU" : "WASM · CPU"
                );

                setStatus("ready");
            } catch (cause) {
                if (!active) return;

                const message =
                    cause instanceof Error ? cause.message : String(cause);

                setError(message);
                setStatus("error");

                console.error(
                    "[SpatialSketch] Depth initialization failed:",
                    cause
                );
            }
        };

        const processFrame = async (timestamp: number) => {
            if (!active || !estimator || !inputContext || inFlight) {
                return;
            }

            const video = videoRef.current;

            if (
                !video ||
                video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
                video.videoWidth <= 0 ||
                video.videoHeight <= 0 ||
                video.currentTime === lastVideoTime ||
                timestamp - lastInferenceAt < 500
            ) {
                return;
            }

            inFlight = true;
            lastInferenceAt = timestamp;
            lastVideoTime = video.currentTime;

            const startedAt = performance.now();

            try {
                const inputWidth = 320;

                const inputHeight = Math.max(
                    1,
                    Math.round(
                        inputWidth * video.videoHeight / video.videoWidth
                    )
                );

                if (
                    inputCanvas.width !== inputWidth ||
                    inputCanvas.height !== inputHeight
                ) {
                    inputCanvas.width = inputWidth;
                    inputCanvas.height = inputHeight;
                }

                inputContext.drawImage(
                    video,
                    0,
                    0,
                    inputCanvas.width,
                    inputCanvas.height
                );

                const result = await estimator(inputCanvas);

                if (!active) return;

                const { data, width, height, channels } = result.depth;

                if (
                    !data ||
                    width <= 0 ||
                    height <= 0 ||
                    channels <= 0 ||
                    data.length < width * height * channels
                ) {
                    throw new Error(
                        "The depth model returned an invalid depth map."
                    );
                }

                const currentDepth = normalizeDepthMap(
                    data,
                    width,
                    height,
                    channels
                );

                // Reset temporal state if model output dimensions change.
                if (
                    width !== previousWidth ||
                    height !== previousHeight ||
                    !smoothedDepth
                ) {
                    smoothedDepth = new Float32Array(currentDepth);
                    previousRawDepth = null;
                    previousMask = null;

                    previousWidth = width;
                    previousHeight = height;
                } else {
                    // Smooth the depth estimate across consecutive frames.
                    for (let i = 0; i < currentDepth.length; i++) {
                        smoothedDepth[i] =
                            smoothingAlpha * currentDepth[i] +
                            (1 - smoothingAlpha) * smoothedDepth[i];
                    }
                }

                const depthMetrics = calculateDepthMetrics(
                    currentDepth,
                    previousRawDepth,
                    width,
                    height
                );

                previousRawDepth = new Float32Array(currentDepth);

                // Build the foreground/background mask.
                const rawMask = createDepthMask(
                    smoothedDepth,
                    previousMask,
                    thresholdRef.current,
                    directionRef.current
                );

                const cleanedMask = cleanDepthMask(
                    rawMask,
                    width,
                    height
                );
                // Publish the smoothed depth map for the AR renderer.
                // Copy the array so the next inference cannot mutate a frame
                // currently being consumed by another component.
                depthFrameRef.current = {
                    data: new Float32Array(smoothedDepth),
                    width,
                    height,
                    nearIsHigh: directionRef.current,
                    timestamp: performance.now(),
                };

                previousMask = cleanedMask;

                // Measure the percentage classified as foreground.
                let foregroundPixels = 0;

                for (let i = 0; i < cleanedMask.length; i++) {
                    foregroundPixels += cleanedMask[i];
                }

                const foregroundRatio =
                    (foregroundPixels / cleanedMask.length) * 100;

                // Update both diagnostic canvases.
                const depthCanvas = depthCanvasRef.current;
                const maskCanvas = maskCanvasRef.current;

                if (depthCanvas) {
                    drawDepthMap(
                        depthCanvas,
                        smoothedDepth,
                        width,
                        height
                    );
                }

                if (maskCanvas) {
                    drawForegroundMask(
                        maskCanvas,
                        cleanedMask,
                        width,
                        height
                    );
                }

                setLatency(
                    Math.round(performance.now() - startedAt)
                );

                setMetrics(depthMetrics);
                setForegroundPercentage(foregroundRatio);
                setStatus("processing");
            } catch (cause) {
                if (active) {
                    console.warn(
                        "[SpatialSketch] Depth-mask processing failed:",
                        cause
                    );

                    setStatus("error");

                    setError(
                        cause instanceof Error ? cause.message : String(cause)
                    );
                }
            } finally {
                inFlight = false;
            }
        };

        const loop = (timestamp: number) => {
            if (!active) return;

            animationId = requestAnimationFrame(loop);
            void processFrame(timestamp);
        };

        void initialize().then(() => {
            if (active && estimator) {
                animationId = requestAnimationFrame(loop);
            }
        });

        return () => {
            active = false;

            cancelAnimationFrame(animationId);

            estimator = null;
            smoothedDepth = null;
            previousRawDepth = null;
            previousMask = null;
            depthFrameRef.current = null;
        };
    }, [enabled, videoRef, depthFrameRef]);

    const displayedStatus = enabled ? status : "disabled";
    const displayedBackend = enabled ? backend : "Not initialized";
    const displayedLatency = enabled ? latency : null;
    const displayedMetrics = enabled ? metrics : null;
    const displayedForegroundPercentage = enabled
        ? foregroundPercentage
        : null;
    const displayedError = enabled ? error : "";

    const statusLabel: Record<DepthStatus, string> = {
        disabled: "DISABLED",
        loading: "LOADING MODEL",
        ready: "READY",
        processing: "RUNNING",
        error: "ERROR",
    };

    const statusColor =
        displayedStatus === "error"
            ? "#f87171"
            : displayedStatus === "processing"
                ? "#4ade80"
                : displayedStatus === "loading"
                    ? "#fbbf24"
                    : "#94a3b8";

    return (
        <div
            style={{
                marginTop: 10,
                padding: 12,
                border: "1px solid #35445d",
                borderRadius: 9,
                background: "#0b1423",
            }}
        >
            <div
                style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                }}
            >
                <strong style={{ fontSize: 11 }}>
                    Depth estimation and segmentation
                </strong>

                <span
                    style={{
                        color: statusColor,
                        fontSize: 9,
                        fontWeight: 800,
                    }}
                >
                    {statusLabel[displayedStatus]}
                </span>
            </div>

            {/* Depth and mask previews */}
            <div
                style={{
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr",
                    gap: 8,
                    marginTop: 12,
                }}
            >
                <div style={{ minWidth: 0 }}>
                    <div
                        style={{
                            fontSize: 9,
                            color: "#aabbd0",
                            fontWeight: 800,
                            marginBottom: 6,
                        }}
                    >
                        DEPTH MAP
                    </div>

                    <div
                        style={{
                            width: "100%",
                            aspectRatio: "4 / 3",
                            overflow: "hidden",
                            borderRadius: 7,
                            background: "#020617",
                            border: "1px solid #293a50",
                        }}
                    >
                        <canvas
                            ref={depthCanvasRef}
                            style={{
                                display: "block",
                                width: "100%",
                                height: "100%",
                            }}
                        />
                    </div>
                </div>

                <div style={{ minWidth: 0 }}>
                    <div
                        style={{
                            fontSize: 9,
                            color: "#aabbd0",
                            fontWeight: 800,
                            marginBottom: 6,
                        }}
                    >
                        FOREGROUND MASK
                    </div>

                    <div
                        style={{
                            width: "100%",
                            aspectRatio: "4 / 3",
                            overflow: "hidden",
                            borderRadius: 7,
                            background: "#020617",
                            border: "1px solid #293a50",
                        }}
                    >
                        <canvas
                            ref={maskCanvasRef}
                            style={{
                                display: "block",
                                width: "100%",
                                height: "100%",
                            }}
                        />
                    </div>
                </div>
            </div>

            {/* Threshold control */}
            <div
                style={{
                    marginTop: 14,
                    padding: 10,
                    background: "#111d30",
                    borderRadius: 8,
                    border: "1px solid #293a50",
                }}
            >
                <div
                    style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 8,
                    }}
                >
                    <strong style={{ fontSize: 10 }}>
                        Foreground threshold
                    </strong>

                    <strong
                        style={{
                            color: "#c4b5fd",
                            fontSize: 11,
                        }}
                    >
                        {threshold.toFixed(2)}
                    </strong>
                </div>

                <input
                    type="range"
                    min="0.30"
                    max="0.90"
                    step="0.01"
                    value={threshold}
                    onChange={(event) =>
                        setThreshold(Number(event.target.value))
                    }
                    disabled={!enabled || status === "error"}
                    style={{
                        width: "100%",
                        marginTop: 10,
                        accentColor: "#a78bfa",
                    }}
                />

                <div
                    style={{
                        display: "flex",
                        justifyContent: "space-between",
                        color: "#8498b2",
                        fontSize: 9,
                    }}
                >
                    <span>More foreground</span>
                    <span>Less foreground</span>
                </div>

                <label
                    style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                        marginTop: 12,
                        fontSize: 10,
                        color: "#cbd5e1",
                        cursor: "pointer",
                    }}
                >
                    <input
                        type="checkbox"
                        checked={brightMeansNear}
                        onChange={(event) =>
                            setBrightMeansNear(event.target.checked)
                        }
                        disabled={!enabled || status === "error"}
                        style={{ accentColor: "#a78bfa" }}
                    />

                    Brighter depth values represent nearer objects
                </label>
            </div>

            {/* Diagnostics */}
            <div
                style={{
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr",
                    gap: 10,
                    marginTop: 12,
                }}
            >
                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Backend
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {displayedBackend}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Inference latency
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {displayedLatency !== null
                            ? `${displayedLatency} ms`
                            : "—"}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Foreground coverage
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {displayedForegroundPercentage !== null
                            ? `${displayedForegroundPercentage.toFixed(1)}%`
                            : "—"}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Depth variation
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {displayedMetrics
                            ? `${displayedMetrics.variation.toFixed(1)} / 100`
                            : "—"}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Spatial detail
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {displayedMetrics
                            ? `${displayedMetrics.spatialDetail.toFixed(1)} / 100`
                            : "—"}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Frame consistency
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {displayedMetrics?.frameConsistency !== null &&
                            displayedMetrics?.frameConsistency !== undefined
                            ? `${displayedMetrics.frameConsistency.toFixed(1)}%`
                            : "—"}
                    </strong>
                </div>
            </div>

            {displayedStatus === "loading" && (
                <p style={{ color: "#fbbf24", fontSize: 9, lineHeight: 1.6 }}>
                    Initializing the depth model. The first initialization may
                    take some time.
                </p>
            )}

            {displayedStatus === "error" && (
                <p
                    style={{
                        color: "#fca5a5",
                        fontSize: 9,
                        lineHeight: 1.6,
                        overflowWrap: "anywhere",
                    }}
                >
                    {displayedError}
                </p>
            )}

            <p
                style={{
                    color: "#91a1b6",
                    fontSize: 9,
                    lineHeight: 1.6,
                    marginBottom: 0,
                }}
            >
                White indicates estimated foreground; black indicates
                estimated background. This is a relative-depth mask, not
                metric distance or a validated physical segmentation.
                It does not modify the AR renderer.
            </p>
        </div>
    );
}
