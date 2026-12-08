
import { useEffect, useRef, useState } from "react";
import type { RefObject } from "react";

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
}

interface DepthMetrics {
    variation: number;
    spatialDetail: number;
    frameConsistency: number | null;
    quality: "Low variation" | "Moderate variation" | "Strong variation";
}

// Normalize depth values using the 5th and 95th percentiles.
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

// Calculate basic image-space depth characteristics.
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

        const averageDifference = differenceSum / count;

        frameConsistency = Math.max(
            0,
            Math.min(100, (1 - averageDifference) * 100)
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

export function ExperimentalDepthPreview({
    videoRef,
    enabled,
}: ExperimentalDepthPreviewProps) {
    const previewRef = useRef<HTMLCanvasElement>(null);

    const [status, setStatus] = useState<DepthStatus>("disabled");
    const [backend, setBackend] = useState("Not initialized");
    const [latency, setLatency] = useState<number | null>(null);
    const [metrics, setMetrics] = useState<DepthMetrics | null>(null);
    const [error, setError] = useState("");

    useEffect(() => {
        if (!enabled) {
            setStatus("disabled");
            setBackend("Not initialized");
            setLatency(null);
            setMetrics(null);
            setError("");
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

        let previousWidth = 0;
        let previousHeight = 0;

        const inputCanvas = document.createElement("canvas");
        inputCanvas.width = 320;
        inputCanvas.height = 240;

        const inputContext = inputCanvas.getContext("2d");

        // Higher alpha responds faster; lower alpha produces more smoothing.
        const smoothingAlpha = 0.45;

        const initialize = async () => {
            setStatus("loading");
            setError("");

            try {
                const { pipeline } = await import("@huggingface/transformers");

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
                    throw new Error("The depth model returned an invalid depth map.");
                }

                const currentDepth = normalizeDepthMap(
                    data,
                    width,
                    height,
                    channels
                );

                // Reset temporal history if the output resolution changes.
                if (
                    width !== previousWidth ||
                    height !== previousHeight ||
                    !smoothedDepth
                ) {
                    smoothedDepth = new Float32Array(currentDepth);
                    previousRawDepth = null;
                    previousWidth = width;
                    previousHeight = height;
                } else {
                    // Exponential moving average across consecutive depth maps.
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

                const preview = previewRef.current;
                const previewContext = preview?.getContext("2d");

                if (!preview || !previewContext) return;

                if (
                    preview.width !== width ||
                    preview.height !== height
                ) {
                    preview.width = width;
                    preview.height = height;
                }

                const imageData = previewContext.createImageData(
                    width,
                    height
                );

                for (let i = 0; i < smoothedDepth.length; i++) {
                    const value = Math.round(smoothedDepth[i] * 255);
                    const pixel = i * 4;

                    imageData.data[pixel] = value;
                    imageData.data[pixel + 1] = value;
                    imageData.data[pixel + 2] = value;
                    imageData.data[pixel + 3] = 255;
                }

                previewContext.putImageData(imageData, 0, 0);

                setLatency(
                    Math.round(performance.now() - startedAt)
                );

                setMetrics(depthMetrics);
                setStatus("processing");
            } catch (cause) {
                if (active) {
                    console.warn(
                        "[SpatialSketch] Depth inference failed:",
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
        };
    }, [enabled, videoRef]);

    const statusLabel: Record<DepthStatus, string> = {
        disabled: "DISABLED",
        loading: "LOADING MODEL",
        ready: "READY",
        processing: "RUNNING",
        error: "ERROR",
    };

    const statusColor =
        status === "error"
            ? "#f87171"
            : status === "processing"
                ? "#4ade80"
                : status === "loading"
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
                    Live depth estimation
                </strong>

                <span
                    style={{
                        color: statusColor,
                        fontSize: 9,
                        fontWeight: 800,
                    }}
                >
                    {statusLabel[status]}
                </span>
            </div>

            <div
                style={{
                    marginTop: 10,
                    width: "100%",
                    aspectRatio: "4 / 3",
                    overflow: "hidden",
                    borderRadius: 7,
                    background: "#020617",
                    border: "1px solid #293a50",
                }}
            >
                <canvas
                    ref={previewRef}
                    style={{
                        display: "block",
                        width: "100%",
                        height: "100%",
                        objectFit: "contain",
                    }}
                />
            </div>

            <div
                style={{
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr",
                    gap: 8,
                    marginTop: 10,
                }}
            >
                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Backend
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {backend}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Inference latency
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {latency !== null ? `${latency} ms` : "—"}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Depth variation
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {metrics
                            ? `${metrics.variation.toFixed(1)} / 100`
                            : "—"}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Spatial detail
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {metrics
                            ? `${metrics.spatialDetail.toFixed(1)} / 100`
                            : "—"}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Frame consistency
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {metrics?.frameConsistency !== null &&
                            metrics?.frameConsistency !== undefined
                            ? `${metrics.frameConsistency.toFixed(1)}%`
                            : "—"}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Depth-map assessment
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {metrics?.quality ?? "—"}
                    </strong>
                </div>
            </div>

            {status === "loading" && (
                <p style={{ color: "#fbbf24", fontSize: 9, lineHeight: 1.6 }}>
                    Downloading and initializing the depth model. Initial
                    initialization may take some time.
                </p>
            )}

            {status === "error" && (
                <p
                    style={{
                        color: "#fca5a5",
                        fontSize: 9,
                        lineHeight: 1.6,
                        overflowWrap: "anywhere",
                    }}
                >
                    {error}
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
                Temporal smoothing reduces flickering between estimates.
                Variation, spatial detail, and frame consistency are
                image-space diagnostics, not measures of physical depth
                accuracy. This preview does not affect virtual object rendering.
            </p>
        </div>
    );
}
