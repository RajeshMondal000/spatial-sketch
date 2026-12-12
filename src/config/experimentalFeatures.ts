
export interface ExperimentalFeatures {
    enabled: boolean;
    personOcclusion: boolean;
    personReference: boolean;
    depthPreview: boolean;
    depthOcclusion: boolean;
    calibratedTracking: boolean;
}

export const DEFAULT_EXPERIMENTAL_FEATURES: ExperimentalFeatures = {
    enabled: false,
    personOcclusion: false,
    personReference: false,
    depthPreview: false,
    depthOcclusion: false,

    // Camera intrinsics are opt-in until validated.
    calibratedTracking: false,
};

const STORAGE_KEY = "spatial-sketch-experimental-features";

export function loadExperimentalFeatures(): ExperimentalFeatures {
    try {
        const saved = localStorage.getItem(STORAGE_KEY);

        if (!saved) {
            return { ...DEFAULT_EXPERIMENTAL_FEATURES };
        }

        const parsed: unknown = JSON.parse(saved);

        if (!parsed || typeof parsed !== "object") {
            return { ...DEFAULT_EXPERIMENTAL_FEATURES };
        }

        const value = parsed as Partial<ExperimentalFeatures>;

        return {
            enabled: value.enabled === true,
            personOcclusion: value.personOcclusion === true,
            personReference: value.personReference === true,
            depthOcclusion: value.depthOcclusion === true,
            depthPreview: value.depthPreview === true,
            calibratedTracking: value.calibratedTracking === true,
        };
    } catch {
        return { ...DEFAULT_EXPERIMENTAL_FEATURES };
    }
}

export function saveExperimentalFeatures(
    features: ExperimentalFeatures
): void {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(features));
    } catch (error) {
        console.warn(
            "[SpatialSketch] Unable to save experimental preferences:",
            error
        );
    }
}
