
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

export type InferenceDelegate = "GPU" | "CPU";

export interface HandLandmarkerInstance {
    landmarker: HandLandmarker;
    delegate: InferenceDelegate;
}

export async function createHandLandmarker(): Promise<HandLandmarkerInstance> {
    const vision = await FilesetResolver.forVisionTasks("/wasm");

    const options = {
        baseOptions: {
            modelAssetPath: "/models/hand_landmarker.task",
            delegate: "GPU" as const,
        },
        runningMode: "VIDEO" as const,
        numHands: 1,
        minHandDetectionConfidence: 0.65,
        minHandPresenceConfidence: 0.65,
        minTrackingConfidence: 0.65,
    };

    try {
        const landmarker = await HandLandmarker.createFromOptions(
            vision,
            options
        );

        return { landmarker, delegate: "GPU" };
    } catch (gpuError) {
        console.warn("GPU initialization failed. Falling back to CPU.", gpuError);

        const landmarker = await HandLandmarker.createFromOptions(vision, {
            ...options,
            baseOptions: {
                modelAssetPath: "/models/hand_landmarker.task",
                delegate: "CPU",
            },
        });

        return { landmarker, delegate: "CPU" };
    }
}
