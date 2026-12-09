
import {
    FilesetResolver,
    HandLandmarker,
} from "@mediapipe/tasks-vision";

export type InferenceDelegate = "GPU" | "CPU";

export interface HandLandmarkerInstance {
    landmarker: HandLandmarker;
    delegate: InferenceDelegate;
}

export async function createHandLandmarker(
    preferredDelegate: InferenceDelegate = "GPU",
    numHands = 1
): Promise<HandLandmarkerInstance> {
    // FIX: resolve assets relative to the app's base URL so the app still
    // works when it is deployed in a sub-folder (not only at "/").
    const baseUrl = import.meta.env.BASE_URL;

    const vision = await FilesetResolver.forVisionTasks(
        `${baseUrl}wasm`
    );

    const createWithDelegate = async (
        delegate: InferenceDelegate
    ) => {
        return HandLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: `${baseUrl}models/hand_landmarker.task`,
                delegate,
            },
            runningMode: "VIDEO",
            numHands: Math.max(
                1,
                Math.min(2, Math.floor(numHands))
            ),
            minHandDetectionConfidence: 0.65,
            minHandPresenceConfidence: 0.65,
            minTrackingConfidence: 0.65,
        });
    };

    const fallbackDelegate: InferenceDelegate =
        preferredDelegate === "GPU" ? "CPU" : "GPU";

    try {
        const landmarker = await createWithDelegate(
            preferredDelegate
        );

        return {
            landmarker,
            delegate: preferredDelegate,
        };
    } catch (primaryError) {
        console.warn(
            `${preferredDelegate} initialization failed. Trying ${fallbackDelegate}.`,
            primaryError
        );

        const landmarker = await createWithDelegate(
            fallbackDelegate
        );

        return {
            landmarker,
            delegate: fallbackDelegate,
        };
    }
}
