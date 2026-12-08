
export interface DepthFrame {
    data: Float32Array;
    width: number;
    height: number;
    nearIsHigh: boolean;
    timestamp: number;
}

export interface PersonDepthEstimate {
    /** 0 = near camera, 1 = far from camera. */
    relativeDepth: number;
    /** Number of valid person pixels used in the estimate. */
    sampleCount: number;
    /** Confidence based on the number of valid samples. */
    confidence: number;
    timestamp: number;
}

export interface SharedDepthState {
    depthFrame: DepthFrame | null;
    personEstimate: PersonDepthEstimate | null;
}
