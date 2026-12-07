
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

export function ExperimentalDepthPreview({
    videoRef,
    enabled,
}: ExperimentalDepthPreviewProps) {
    const previewRef = useRef<HTMLCanvasElement>(null);
    const inputRef = useRef<HTMLCanvasElement | null>(null);

    const [status, setStatus] = useState<DepthStatus>("disabled");
    const [backend, setBackend] = useState("Not initialized");
    const [latency, setLatency] = useState<number | null>(null);
    const [inferenceFps, setInferenceFps] = useState(0);
    const [error, setError] = useState("");

    useEffect(() => {
        if (!enabled) {
            setStatus("disabled");
            setBackend("Not initialized");
            setLatency(null);
            setInferenceFps(0);
            setError("");
            return;
        }

        let active = true;
        let estimator: DepthEstimator | null = null;
        let animationId = 0;
        let lastInferenceAt = 0;
        let lastVideoTime = -1;
        let inFlight = false;

        const inputCanvas = document.createElement("canvas");
        inputCanvas.width = 320;
        inputCanvas.height = 240;
        inputRef.current = inputCanvas;

        const inputContext = inputCanvas.getContext("2d", {
            willReadFrequently: false,
        });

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
                            "[SpatialSketch] WebGPU depth initialization failed. Falling back to WASM.",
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
                    loadedBackend === "webgpu"
                        ? "WebGPU"
                        : "WASM · CPU"
                );

                setStatus("ready");
            } catch (cause) {
                if (!active) return;

                const message =
                    cause instanceof Error ? cause.message : String(cause);

                setError(message);
                setStatus("error");

                console.error(
                    "[SpatialSketch] Depth estimation initialization failed:",
                    cause
                );
            }
        };

        const processFrame = async (timestamp: number) => {
            if (
                !active ||
                !estimator ||
                !inputContext ||
                inFlight
            ) {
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
                const aspectRatio = video.videoWidth / video.videoHeight;

                const inputWidth = 320;
                const inputHeight = Math.max(
                    1,
                    Math.round(inputWidth / aspectRatio)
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

                const preview = previewRef.current;
                const previewContext = preview?.getContext("2d");

                if (!preview || !previewContext) return;

                preview.width = width;
                preview.height = height;

                const imageData = previewContext.createImageData(
                    width,
                    height
                );

                for (let i = 0; i < width * height; i++) {
                    const value = data[i * channels];

                    const pixel = i * 4;

                    imageData.data[pixel] = value;
                    imageData.data[pixel + 1] = value;
                    imageData.data[pixel + 2] = value;
                    imageData.data[pixel + 3] = 255;
                }

                previewContext.putImageData(imageData, 0, 0);

                const elapsed = performance.now() - startedAt;

                setLatency(Math.round(elapsed));
                setInferenceFps(
                    Number((1000 / Math.max(elapsed, 1)).toFixed(1))
                );
                setStatus("processing");
            } catch (cause) {
                if (active) {
                    console.warn(
                        "[SpatialSketch] Depth inference failed:",
                        cause
                    );

                    setStatus("error");
                    setError(
                        cause instanceof Error
                            ? cause.message
                            : String(cause)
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
            inputRef.current = null;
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
                        Inference backend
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
                        Estimated inference rate
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        {inferenceFps > 0 ? `${inferenceFps} FPS` : "—"}
                    </strong>
                </div>

                <div>
                    <small style={{ color: "#8498b2", fontSize: 9 }}>
                        Input resolution
                    </small>
                    <strong style={{ display: "block", fontSize: 11 }}>
                        320 px wide
                    </strong>
                </div>
            </div>

            {status === "loading" && (
                <p style={{ color: "#fbbf24", fontSize: 9, lineHeight: 1.6 }}>
                    Downloading and initializing the depth model. The first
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
                Grayscale visualization: brighter and darker regions represent
                relative depth estimates, not physical distances. This preview
                does not affect virtual object rendering.
            </p>
        </div>
    );
}
