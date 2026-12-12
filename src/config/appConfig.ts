import type {
  CameraStreamMetrics,
  DebugData,
  StereoRuntimeDiagnostics,
  StereoThresholds,
} from "../types/app.types";
import type { CalibrationPointId } from "../vision/depthCalibration";

export const STORAGE_KEY = "spatial-sketch-depth-calibration";
export const PALM_SPAN_STORAGE_KEY = "spatial-sketch-palm-span-cm";
export const BACKGROUND_WIDTH = 96;
export const BACKGROUND_HEIGHT = 72;

export const INITIAL_STEREO_DIAGNOSTICS: StereoRuntimeDiagnostics = {
  status: "Calibration not loaded",
  pairSkewMs: null,
  rayGapMm: null,
  reprojectionErrorPx: null,
  depthCm: null,
};

export const STEREO_THRESHOLDS: StereoThresholds = {
  maxPairSkewMs: 75,
  maxRayGapMm: 40,
  maxReprojectionErrorPx: 8,
  minDepthMm: 150,
  maxDepthMm: 3000,
};

export const INITIAL_CAMERA_METRICS: CameraStreamMetrics = {
  width: 0,
  height: 0,
  reportedFps: null,
  observedFps: 0,
  inferenceFps: 0,
  frameArrivalGapMs: null,
};

export const INITIAL_DEBUG: DebugData = {
  hands: [null, null],
  detected: false,
  fps: 0,
  x: null,
  y: null,
  imageZ: null,
  worldZ: null,
  palmWidth: null,
  rawDepth: null,
  filteredDepth: null,
  backgroundDifference: null,
  tipDepthCm: null,
  palmPoseConfidence: null,
};

export const SAMPLE_DEFINITIONS: Array<{
  id: CalibrationPointId;
  label: string;
}> = [
  { id: "near", label: "Near position" },
  { id: "middle", label: "Middle position" },
  { id: "far", label: "Far position" },
];
