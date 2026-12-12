import type { SpatialPoint } from "../vision/spatialMapping";

export type Status = "idle" | "starting" | "running" | "error";

export type ObjectGestureState = {
  pinching: boolean;
  grabbedObjectId: string | null;
  offset: SpatialPoint | null;
  lastMoveAt: number;
};

export const createObjectGestureState = (): ObjectGestureState => ({
  pinching: false,
  grabbedObjectId: null,
  offset: null,
  lastMoveAt: 0,
});

export interface HandDebug {
  x: number;
  y: number;
  imageZ: number;
  worldZ: number | null;
  palmWidth: number | null;
  rawDepth: number | null;
  filteredDepth: number | null;
  tipDepthCm: number | null;
  palmPoseConfidence: number | null;
}

export interface DebugData {
  /** Per-hand diagnostics: [left, right]. */
  hands: [HandDebug | null, HandDebug | null];
  detected: boolean;
  fps: number;
  x: number | null;
  y: number | null;
  imageZ: number | null;
  worldZ: number | null;
  palmWidth: number | null;
  rawDepth: number | null;
  filteredDepth: number | null;
  backgroundDifference: number | null;
  tipDepthCm: number | null;
  palmPoseConfidence: number | null;
}

export interface WidthReading {
  timestamp: number;
  width: number;
  length: number;
  /** Physical hand label from MediaPipe; required for paired palm calibration. */
  handedness?: "Left" | "Right";
}

export interface GrabbedObjectInfo {
  objectId: string;
  objectName: string;
  mode: "one-hand" | "two-hand";
}

export interface CameraStreamMetrics {
  width: number;
  height: number;
  reportedFps: number | null;
  observedFps: number;
  frameArrivalGapMs: number | null;
  inferenceFps: number;
}

export interface StereoRuntimeDiagnostics {
  status: string;
  pairSkewMs: number | null;
  rayGapMm: number | null;
  reprojectionErrorPx: number | null;
  depthCm: number | null;
}

export interface StereoThresholds {
  maxPairSkewMs: number;
  maxRayGapMm: number;
  maxReprojectionErrorPx: number;
  minDepthMm: number;
  maxDepthMm: number;
}

// Camera Mode shows the webcam image; Virtual Space hides it (tracking still runs).
export type WorkspaceMode = "camera" | "virtual";
