import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";

import type {
  NormalizedLandmark,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

import {
  buildDepthCalibration,
  estimateDepthCm,
  estimatePalmPoseConfidence,
  getPalmLengthPx,
  getPalmWidthPx,
  median,
  type CalibrationPointId,
  type DepthCalibration,
  type DepthSample,
} from "./vision/depthCalibration";

import SpatialPreview, {
  type SpatialHandPosition,
} from "./vision/SpatialPreview";

import {
  OneEuroFilter3D,
  estimateFocalLengthPx,
  projectToCameraSpace,
  type SpatialPoint,
} from "./vision/spatialMapping";

import {
  parseStereoCalibration,
  triangulateStereoPoint,
  type PixelObservation,
  type StereoCalibration,
} from "./vision/stereoReconstruction";

import {
  chooseStereoCaptureFolder,
  captureStereoPairFiles,
  type StereoCaptureFolder,
} from "./vision/stereoCapture";

import { createHandLandmarker, type InferenceDelegate } from "./vision/handLandmarker";
import "./App.css";

import SpatialAROverlay from "./vision/SpatialAROverlay";

import {
  findSpatialObjectAtImagePoint,
} from "./vision/spatialHitTest";

import * as THREE from "three";

import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

import {
  createSpatialObjectId,
  createSpatialSceneObject,
  createSpatialModelObject,
  type SpatialPrimitiveType,
  type SpatialSceneObject,
} from "./vision/spatialScene";

type Status = "idle" | "starting" | "running" | "error";

interface WorldHandLandmark {
  x: number;
  y: number;
  z: number;
}

type ObjectGestureState = {
  pinching: boolean;
  grabbedObjectId: string | null;
  offset: SpatialPoint | null;
  lastMoveAt: number;
};

const createObjectGestureState = (): ObjectGestureState => ({
  pinching: false,
  grabbedObjectId: null,
  offset: null,
  lastMoveAt: 0,
});


const STORAGE_KEY = "spatial-sketch-depth-calibration";
const PALM_SPAN_STORAGE_KEY = "spatial-sketch-palm-span-cm";
const BACKGROUND_WIDTH = 96;
const BACKGROUND_HEIGHT = 72;

const CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

interface DebugData {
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

interface WidthReading {
  timestamp: number;
  width: number;
  length: number;
}

interface GrabbedObjectInfo {
  objectId: string;
  objectName: string;
  mode: "one-hand" | "two-hand";
}

interface CameraStreamMetrics {
  width: number;
  height: number;
  reportedFps: number | null;
  observedFps: number;
  frameArrivalGapMs: number | null;
  inferenceFps: number;
}

interface StereoRuntimeDiagnostics {
  status: string;
  pairSkewMs: number | null;
  rayGapMm: number | null;
  reprojectionErrorPx: number | null;
  depthCm: number | null;
}

const INITIAL_STEREO_DIAGNOSTICS: StereoRuntimeDiagnostics = {
  status: "Calibration not loaded",
  pairSkewMs: null,
  rayGapMm: null,
  reprojectionErrorPx: null,
  depthCm: null,
};

interface StereoThresholds {
  maxPairSkewMs: number;
  maxRayGapMm: number;
  maxReprojectionErrorPx: number;
  minDepthMm: number;
  maxDepthMm: number;
}

const STEREO_THRESHOLDS: StereoThresholds = {
  maxPairSkewMs: 75,
  maxRayGapMm: 40,
  maxReprojectionErrorPx: 8,
  minDepthMm: 150,
  maxDepthMm: 3000,
};

const INITIAL_CAMERA_METRICS: CameraStreamMetrics = {
  width: 0,
  height: 0,
  reportedFps: null,
  observedFps: 0,
  inferenceFps: 0,
  frameArrivalGapMs: null,
};


const INITIAL_DEBUG: DebugData = {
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

const SAMPLE_DEFINITIONS: Array<{
  id: CalibrationPointId;
  label: string;
}> = [
    { id: "near", label: "Near position" },
    { id: "middle", label: "Middle position" },
    { id: "far", label: "Far position" },
  ];


function drawHand(
  canvas: HTMLCanvasElement,
  points: NormalizedLandmark[],
  clearCanvas = true,
  handColor = "#38bdf8",
  tipState: "idle" | "in-range" | "grabbed" = "idle"
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;

  const width = canvas.width;
  const height = canvas.height;

  // Clear only before drawing the first hand.
  if (clearCanvas) {
    ctx.clearRect(0, 0, width, height);
  }

  const toX = (index: number) => points[index].x * width;
  const toY = (index: number) => points[index].y * height;

  ctx.strokeStyle = handColor;
  ctx.lineWidth = Math.max(2, width / 320);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  for (const [start, end] of CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(toX(start), toY(start));
    ctx.lineTo(toX(end), toY(end));
    ctx.stroke();
  }

  for (let i = 0; i < points.length; i++) {
    ctx.beginPath();

    ctx.arc(
      toX(i),
      toY(i),
      Math.max(3, width / 160),
      0,
      Math.PI * 2
    );

    ctx.fillStyle = i === 8
      ? "#facc15"
      : "#f8fafc";

    ctx.fill();
  }


  // Highlight the exact index fingertip used for selection.
  if (tipState !== "idle") {
    const tipX = toX(8);
    const tipY = toY(8);

    const highlightColor =
      tipState === "grabbed"
        ? "#22c55e"
        : "#a3e635";

    ctx.save();

    ctx.shadowColor = highlightColor;
    ctx.shadowBlur = 14;

    ctx.strokeStyle = highlightColor;
    ctx.lineWidth = Math.max(2, width / 300);

    // Targeting ring.
    ctx.beginPath();

    ctx.arc(
      tipX,
      tipY,
      Math.max(12, width / 42),
      0,
      Math.PI * 2
    );

    ctx.stroke();

    // Centre point.
    ctx.beginPath();

    ctx.arc(
      tipX,
      tipY,
      Math.max(3.5, width / 140),
      0,
      Math.PI * 2
    );

    ctx.fillStyle = highlightColor;
    ctx.fill();

    // Small crosshair for more precise visual targeting.
    const crossSize = Math.max(7, width / 90);
    const gap = Math.max(4, width / 180);

    ctx.beginPath();

    ctx.moveTo(tipX - crossSize, tipY);
    ctx.lineTo(tipX - gap, tipY);

    ctx.moveTo(tipX + gap, tipY);
    ctx.lineTo(tipX + crossSize, tipY);

    ctx.moveTo(tipX, tipY - crossSize);
    ctx.lineTo(tipX, tipY - gap);

    ctx.moveTo(tipX, tipY + gap);
    ctx.lineTo(tipX, tipY + crossSize);

    ctx.stroke();

    ctx.restore();
  }
}


function estimateTrackedHandPoint(
  hand: NormalizedLandmark[],
  imageWidth: number,
  imageHeight: number,
  calibration: DepthCalibration | null,
  focalLengthPx: number | null,
  horizontalFovDeg: number,
  filter: OneEuroFilter3D,
  timestamp: number
): SpatialPoint | null {
  if (!calibration || hand.length < 21) {
    return null;
  }

  const palmWidth = getPalmWidthPx(
    hand,
    imageWidth,
    imageHeight
  );
  const palmLength = getPalmLengthPx(
    hand,
    imageWidth,
    imageHeight
  );

  if (palmWidth === null || palmLength === null) {
    return null;
  }

  const depthCm = estimateDepthCm(
    palmWidth,
    calibration,
    palmLength
  );
  const poseConfidence = estimatePalmPoseConfidence(
    palmWidth,
    palmLength,
    calibration
  );

  if (depthCm === null || poseConfidence < 0.45) {
    return null;
  }

  const tip = hand[8];
  const candidate = projectToCameraSpace({
    normalizedX: tip.x,
    normalizedY: tip.y,
    depthCm,
    imageWidth,
    imageHeight,
    focalLengthPx,
    horizontalFovDeg,
    mirrorX: true,
  });

  return candidate ? filter.update(candidate, timestamp) : null;
}


/**
 * Estimate the palm's 3D orientation from MediaPipe world landmarks.
 *
 * Uses:
 * 0  = wrist
 * 5  = index MCP
 * 17 = pinky MCP
 *
 * This measures palm orientation, not absolute hand position.
 */
function estimatePalmNormal(
  landmarks: WorldHandLandmark[] | null
): SpatialPoint | null {
  if (!landmarks || landmarks.length < 18) {
    return null;
  }

  const wrist = landmarks[0];
  const index = landmarks[5];
  const pinky = landmarks[17];

  const ax = index.x - wrist.x;
  const ay = index.y - wrist.y;
  const az = index.z - wrist.z;

  const bx = pinky.x - wrist.x;
  const by = pinky.y - wrist.y;
  const bz = pinky.z - wrist.z;

  // Cross product gives the palm-plane normal.
  let nx = ay * bz - az * by;
  let ny = az * bx - ax * bz;
  let nz = ax * by - ay * bx;

  const magnitude = Math.hypot(nx, ny, nz);

  if (
    !Number.isFinite(magnitude) ||
    magnitude < 0.00001
  ) {
    return null;
  }

  nx /= magnitude;
  ny /= magnitude;
  nz /= magnitude;

  // Canonicalize the normal so both palms use
  // the same camera-facing direction.
  if (nz > 0) {
    nx *= -1;
    ny *= -1;
    nz *= -1;
  }

  return {
    x: nx,
    y: ny,
    z: nz,
  };
}

function averagePalmNormal(
  firstHand: WorldHandLandmark[] | null,
  secondHand: WorldHandLandmark[] | null
): SpatialPoint | null {
  const first = estimatePalmNormal(firstHand);
  const second = estimatePalmNormal(secondHand);

  if (!first && !second) return null;

  if (!first) return second;
  if (!second) return first;

  // Align both normals before averaging.
  const dot =
    first.x * second.x +
    first.y * second.y +
    first.z * second.z;

  const direction = dot < 0 ? -1 : 1;

  const x = first.x + second.x * direction;
  const y = first.y + second.y * direction;
  const z = first.z + second.z * direction;

  const magnitude = Math.hypot(x, y, z);

  if (magnitude < 0.00001) return first;

  return {
    x: x / magnitude,
    y: y / magnitude,
    z: z / magnitude,
  };
}



function format(value: number | null, digits = 2) {
  return value === null ? "--" : value.toFixed(digits);
}

function Metric({
  label,
  value,
  description,
}: {
  label: string;
  value: string;
  description?: string;
}) {
  return (
    <div className="metric-card">
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{value}</strong>
      {description && (
        <span className="metric-description">{description}</span>
      )}
    </div>
  );
}

function loadSavedCalibration() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);

    if (!saved) {
      return {
        calibration: null,
        backgroundDistance: "",
        physicalPalmSpanCm: "",
      };
    }

    const parsed = JSON.parse(saved) as {
      samples?: DepthSample[];
      backgroundDistance?: string;
    };

    const calibration = Array.isArray(parsed.samples)
      ? buildDepthCalibration(parsed.samples)
      : null;

    const savedPalmSpan = localStorage.getItem(
      PALM_SPAN_STORAGE_KEY
    );

    return {
      calibration,
      backgroundDistance:
        typeof parsed.backgroundDistance === "string"
          ? parsed.backgroundDistance
          : "",
      physicalPalmSpanCm: savedPalmSpan ?? "",
    };
  } catch (cause) {
    console.warn("Could not restore calibration:", cause);

    return {
      calibration: null,
      backgroundDistance: "",
      physicalPalmSpanCm: "",
    };
  }
}


interface FloatingWindowRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface FloatingWindowProps {
  title: string;
  visible: boolean;
  onClose: () => void;
  children: ReactNode;
  defaultWidth: number;
  defaultHeight: number;
  placement?: "top-right" | "bottom-right";
  className?: string;
}

function FloatingWindow({
  title,
  visible,
  onClose,
  children,
  defaultWidth,
  defaultHeight,
  placement = "top-right",
  className,
}: FloatingWindowProps) {
  const [rect, setRect] = useState<FloatingWindowRect>(() => {
    const viewportWidth = typeof window === "undefined" ? 1440 : window.innerWidth;
    const viewportHeight = typeof window === "undefined" ? 900 : window.innerHeight;
    const width = Math.min(defaultWidth, Math.max(300, viewportWidth - 24));
    const height = Math.min(defaultHeight, Math.max(220, viewportHeight - 100));

    return {
      left: Math.max(12, viewportWidth - width - 22),
      top: placement === "bottom-right"
        ? Math.max(78, viewportHeight - height - 22)
        : 84,
      width,
      height,
    };
  });

  const [zIndex, setZIndex] = useState(70);
  const pointerSessionRef = useRef<{
    mode: "drag" | "resize";
    pointerId: number;
    startX: number;
    startY: number;
    startRect: FloatingWindowRect;
  } | null>(null);

  const beginPointerAction = (
    mode: "drag" | "resize",
    event: ReactPointerEvent<HTMLDivElement>,
  ) => {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    event.currentTarget.setPointerCapture(event.pointerId);
    pointerSessionRef.current = {
      mode,
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      startRect: rect,
    };
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLElement>) => {
    const session = pointerSessionRef.current;
    if (!session || session.pointerId !== event.pointerId) return;

    const dx = event.clientX - session.startX;
    const dy = event.clientY - session.startY;

    if (session.mode === "drag") {
      setRect((current) => ({
        ...current,
        left: Math.max(
          8,
          Math.min(window.innerWidth - current.width - 8, session.startRect.left + dx),
        ),
        top: Math.max(
          72,
          Math.min(window.innerHeight - current.height - 8, session.startRect.top + dy),
        ),
      }));
      return;
    }

    setRect((current) => ({
      ...current,
      width: Math.max(
        300,
        Math.min(window.innerWidth - current.left - 8, session.startRect.width + dx),
      ),
      height: Math.max(
        220,
        Math.min(window.innerHeight - current.top - 8, session.startRect.height + dy),
      ),
    }));
  };

  const finishPointerAction = (event: ReactPointerEvent<HTMLElement>) => {
    if (pointerSessionRef.current?.pointerId === event.pointerId) {
      pointerSessionRef.current = null;
    }
  };

  return (
    <section
      className={className}
      aria-hidden={!visible}
      onPointerDown={() => setZIndex((current) => Math.min(current + 1, 110))}
      onPointerMove={handlePointerMove}
      onPointerUp={finishPointerAction}
      onPointerCancel={finishPointerAction}
      style={{
        display: visible ? "flex" : "none",
        position: "fixed",
        left: rect.left,
        top: rect.top,
        width: rect.width,
        height: rect.height,
        minWidth: 300,
        minHeight: 220,
        zIndex,
        flexDirection: "column",
        overflow: "hidden",
        boxSizing: "border-box",
        border: "1px solid rgba(125, 211, 252, 0.32)",
        borderRadius: 14,
        background: "rgba(9, 15, 27, 0.97)",
        boxShadow: "0 22px 70px rgba(0,0,0,0.55)",
        backdropFilter: "blur(18px)",
      }}
    >
      <div
        onPointerDown={(event) => beginPointerAction("drag", event)}
        style={{
          height: 38,
          minHeight: 38,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          padding: "0 10px 0 14px",
          background: "rgba(20, 33, 51, 0.98)",
          borderBottom: "1px solid #26384f",
          cursor: "grab",
          touchAction: "none",
          userSelect: "none",
        }}
      >
        <span style={{ color: "#dcecff", fontSize: 11, fontWeight: 750, letterSpacing: 0.5 }}>
          {title}
        </span>
        <button
          type="button"
          aria-label={`Close ${title}`}
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => {
            event.stopPropagation();
            onClose();
          }}
          style={{
            width: 26,
            height: 26,
            border: "1px solid #40516a",
            borderRadius: 7,
            background: "#1a2a40",
            color: "#dbeafe",
            cursor: "pointer",
            fontSize: 17,
            lineHeight: "20px",
          }}
        >
          ×
        </button>
      </div>

      <div
        style={{
          position: "relative",
          display: "flex",
          flex: "1 1 auto",
          minWidth: 0,
          minHeight: 0,
          overflow: "hidden",
        }}
      >
        {children}
      </div>

      <div
        aria-label="Resize floating window"
        title="Drag to resize"
        onPointerDown={(event) => beginPointerAction("resize", event)}
        style={{
          position: "absolute",
          right: 2,
          bottom: 2,
          width: 18,
          height: 18,
          zIndex: 5,
          cursor: "nwse-resize",
          touchAction: "none",
          background: "linear-gradient(135deg, transparent 45%, #7dd3fc 46%, #7dd3fc 53%, transparent 54%, transparent 65%, #7dd3fc 66%, #7dd3fc 73%, transparent 74%)",
          opacity: 0.8,
        }}
      />
    </section>
  );
}

function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const landmarkCanvasRef = useRef<HTMLCanvasElement>(null);
  // Secondary camera: DroidCam virtual webcam.
  const secondaryVideoRef = useRef<HTMLVideoElement>(null);

  const secondaryLandmarkCanvasRef =
    useRef<HTMLCanvasElement>(null);

  const secondaryLandmarkerRef =
    useRef<HandLandmarker | null>(null);

  const secondaryStreamRef = useRef<MediaStream | null>(null);

  const secondaryRafRef = useRef<number | null>(null);

  // Latest tracked fingertip in raw camera pixel coordinates.
  const primaryStereoTipRef =
    useRef<PixelObservation | null>(null);

  const secondaryStereoTipRef =
    useRef<PixelObservation | null>(null);

  // Loaded stereo calibration.
  const stereoCalibrationRef =
    useRef<StereoCalibration | null>(null);

  const stereoCalibrationFileInputRef =
    useRef<HTMLInputElement>(null);

  // Independent stereo smoothing.
  const stereoFilterRef =
    useRef(new OneEuroFilter3D());

  // Prevent processing the same frame pair repeatedly.
  const lastStereoPairKeyRef =
    useRef("");

  // Device IDs of the currently active cameras.
  const primaryActiveDeviceIdRef = useRef("");

  const primaryLatestFrameAtRef = useRef<number | null>(null);
  const secondaryLatestFrameAtRef = useRef<number | null>(null);
  const samplerCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const calibrationRef = useRef<DepthCalibration | null>(null);
  const [savedCalibration] = useState(loadSavedCalibration);

  const streamRef = useRef<MediaStream | null>(null);
  const landmarkerRef = useRef<
    Awaited<ReturnType<typeof createHandLandmarker>>["landmarker"] | null
  >(null);

  const rafRef = useRef<number | null>(null);

  const backgroundPixelsRef = useRef<Uint8ClampedArray | null>(null);
  const recentWidthsRef = useRef<WidthReading[]>([]);
  const filteredDepthRef = useRef<number | null>(null);

  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState("");

  // Available Windows webcam devices.
  const [cameraDevices, setCameraDevices] =
    useState<MediaDeviceInfo[]>([]);

  // Camera selections.
  const [primaryCameraId, setPrimaryCameraId] = useState("");
  const [secondaryCameraId, setSecondaryCameraId] = useState("");
  const [primaryActiveDeviceId, setPrimaryActiveDeviceId] = useState("");

  // Active primary camera information.
  const [primaryCameraLabel, setPrimaryCameraLabel] = useState("");
  const [primaryReportedFps, setPrimaryReportedFps] =
    useState<number | null>(null);

  // Secondary camera state.
  const [secondaryStatus, setSecondaryStatus] =
    useState<Status>("idle");

  const [secondaryCameraLabel, setSecondaryCameraLabel] =
    useState("");

  const [secondaryError, setSecondaryError] = useState("");

  const [secondaryMetrics, setSecondaryMetrics] =
    useState<CameraStreamMetrics>(INITIAL_CAMERA_METRICS);

  // Phone preview correction.
  // This only changes the visual preview, not raw video pixels.
  const [secondaryPreviewMirrored, setSecondaryPreviewMirrored] =
    useState(true);

  // Independent second-camera hand detection.
  const [secondaryHandDetected, setSecondaryHandDetected] =
    useState(false);

  const [secondaryDelegate, setSecondaryDelegate] =
    useState<InferenceDelegate | null>(null);


  const [debug, setDebug] = useState(INITIAL_DEBUG);

  const [backgroundCaptured, setBackgroundCaptured] = useState(false);
  const [backgroundDistance, setBackgroundDistance] = useState(
    savedCalibration.backgroundDistance
  );

  const [horizontalFovDeg, setHorizontalFovDeg] = useState(65);

  // Physical distance between palm landmarks 5 and 17.
  const [physicalPalmSpanCm, setPhysicalPalmSpanCm] = useState(
    savedCalibration.physicalPalmSpanCm
  );



  // Stereo calibration capture.
  const stereoFolderRef =
    useRef<StereoCaptureFolder | null>(null);

  const stereoPairIndexRef = useRef(1);

  const [stereoFolderName, setStereoFolderName] =
    useState("");

  const [stereoPairCount, setStereoPairCount] =
    useState(0);

  const [stereoCaptureBusy, setStereoCaptureBusy] =
    useState(false);

  const [stereoCaptureMessage, setStereoCaptureMessage] =
    useState("Choose a calibration output folder to begin.");

  // Checkerboard configuration.
  const [stereoBoardColumns, setStereoBoardColumns] =
    useState(9);

  const [stereoBoardRows, setStereoBoardRows] =
    useState(6);

  const [stereoSquareSizeMm, setStereoSquareSizeMm] =
    useState(22);


  // Actual camera dimensions.
  const [cameraImageWidth, setCameraImageWidth] = useState(640);
  const [cameraAspectRatio, setCameraAspectRatio] = useState(4 / 3);

  const [spatialPoint, setSpatialPoint] =
    useState<SpatialPoint | null>(null);
  // Independent XYZ positions for both tracked hands.
  const [spatialHandPositions, setSpatialHandPositions] =
    useState<SpatialHandPosition[]>([]);

  // Loaded camera calibration.
  const [stereoCalibration, setStereoCalibration] =
    useState<StereoCalibration | null>(null);

  const [stereoCalibrationFileName, setStereoCalibrationFileName] =
    useState("");

  const [stereoCalibrationError, setStereoCalibrationError] =
    useState("");

  // Independent stereo XYZ point.
  const [stereoSpatialPoint, setStereoSpatialPoint] =
    useState<SpatialPoint | null>(null);

  // Default remains the existing monocular engine.
  const [spatialInputMode, setSpatialInputMode] =
    useState<"monocular" | "stereo">("monocular");

  // Main studio overlays. Camera 2 keeps tracking when its preview is hidden.
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [showSecondaryWindow, setShowSecondaryWindow] = useState(false);
  const [showSpatialWindow, setShowSpatialWindow] = useState(false);


  // 3D Scene Manager
  const [sceneObjects, setSceneObjects] =
    useState<SpatialSceneObject[]>(() => [
      createSpatialSceneObject("cube", 0),
    ]);

  const [selectedSceneObjectId, setSelectedSceneObjectId] =
    useState<string | null>(null);

  // Each hand has an independent hover target.
  const [hoveredObjectIdsByHand, setHoveredObjectIdsByHand] =
    useState<[string | null, string | null]>([null, null]);

  const hoveredObjectIdsByHandRef =
    useRef<[string | null, string | null]>([null, null]);

  // Unique objects to highlight in the 3D renderers.
  const hoveredObjectIds = Array.from(
    new Set(
      hoveredObjectIdsByHand.filter(
        (id): id is string => id !== null
      )
    )
  );

  const selectedSceneObject =
    sceneObjects.find((object) => object.id === selectedSceneObjectId) ??
    sceneObjects[0] ??
    null;

  const hoveredSceneObjects = hoveredObjectIdsByHand.map(
    (id) =>
      id
        ? sceneObjects.find((object) => object.id === id) ?? null
        : null
  );

  const [interactionMessage, setInteractionMessage] =
    useState("Pinch near an object to grab and move it.");

  // Visible feedback for successful object grabbing.
  const [grabbedObjectInfo, setGrabbedObjectInfo] =
    useState<GrabbedObjectInfo | null>(null);

  const grabbedObjectInfoRef =
    useRef<GrabbedObjectInfo | null>(null);

  const setGrabFeedback = useCallback(
    (next: GrabbedObjectInfo | null) => {
      const previous = grabbedObjectInfoRef.current;

      if (
        previous?.objectId === next?.objectId &&
        previous?.mode === next?.mode
      ) {
        return;
      }

      grabbedObjectInfoRef.current = next;
      setGrabbedObjectInfo(next);
    },
    []
  );
  // Single-camera depth interaction.
  // Locked is the more stable default for monocular tracking.
  const [gestureDepthMode, setGestureDepthMode] =
    useState<"locked" | "tracked">("locked");

  const gestureDepthModeRef = useRef<
    "locked" | "tracked"
  >("locked");


  // Two-hand transformation state.
  const [twoHandStatus, setTwoHandStatus] = useState(
    "Select an object, then pinch with both hands."
  );
  const [twoHandActive, setTwoHandActive] = useState(false);

  const twoHandStatusRef = useRef(
    "Select an object, then pinch with both hands."
  );

  const twoHandGestureRef = useRef<{
    active: boolean;
    targetObjectId: string | null;

    startDistancePx: number;
    startScale: number;
    objectDepth: number;

    startPalmNormal: SpatialPoint | null;
    startScreenAngle: number;

    startRotation: {
      x: number;
      y: number;
      z: number;
    };

    positionOffset: SpatialPoint | null;

    lastUpdateAt: number;
    suppressSingleUntilOpen: boolean;
  }>({
    active: false,
    targetObjectId: null,

    startDistancePx: 0,
    startScale: 1,
    objectDepth: 0.6,

    startPalmNormal: null,
    startScreenAngle: 0,

    startRotation: {
      x: 0,
      y: 0,
      z: 0,
    },

    positionOffset: null,

    lastUpdateAt: 0,
    suppressSingleUntilOpen: false,
  });


  // Imported 3D model management.
  const modelFileInputRef =
    useRef<HTMLInputElement>(null);

  const [modelImportBusy, setModelImportBusy] =
    useState(false);

  const [modelImportMessage, setModelImportMessage] =
    useState("Import a GLB or self-contained GLTF model.");

  // Refs used by the real-time tracking loop.
  const sceneObjectsRef = useRef(sceneObjects);

  const selectedSceneObjectIdRef =
    useRef(selectedSceneObjectId);

  const spatialInputModeRef = useRef(spatialInputMode);

  const primaryHandLandmarksRef =
    useRef<NormalizedLandmark[] | null>(null);

  const objectGestureRefs = useRef<
    [ObjectGestureState, ObjectGestureState]
  >([
    createObjectGestureState(),
    createObjectGestureState(),
  ]);

  const updateHandHoverTargets = useCallback(
    (targets: [string | null, string | null]) => {
      const previous = hoveredObjectIdsByHandRef.current;

      if (
        previous[0] === targets[0] &&
        previous[1] === targets[1]
      ) {
        return;
      }

      hoveredObjectIdsByHandRef.current = targets;
      setHoveredObjectIdsByHand(targets);

      // Preserve the active grab feedback.
      if (
        grabbedObjectInfoRef.current ||
        twoHandGestureRef.current.active
      ) {
        return;
      }

      const messages = targets.flatMap((id, index) => {
        if (!id) return [];

        const object = sceneObjectsRef.current.find(
          (item) => item.id === id
        );

        return object
          ? [`HAND ${index + 1} · ${object.name}`]
          : [];
      });

      setInteractionMessage(
        messages.length
          ? `${messages.join("  |  ")} · PINCH TO GRAB`
          : "Move either index fingertip over an object to enter grab range."
      );
    },
    [setInteractionMessage]
  );



  // Stereo quality information.
  const [stereoDiagnostics, setStereoDiagnostics] =
    useState<StereoRuntimeDiagnostics>(
      INITIAL_STEREO_DIAGNOSTICS
    );

  const focalLengthPxRef = useRef<number | null>(null);


  const refreshCameraDevices = useCallback(async () => {
    try {
      if (!navigator.mediaDevices?.enumerateDevices) {
        throw new Error("Browser camera discovery is unavailable.");
      }

      const devices = await navigator.mediaDevices.enumerateDevices();

      const cameras = devices.filter(
        (device) =>
          device.kind === "videoinput" &&
          device.deviceId.length > 0
      );

      setCameraDevices(cameras);

      // Prefer the integrated laptop camera as Camera 1.
      const preferredPrimary =
        cameras.find(
          (device) =>
            /camera sensor|integrated|built-in|webcam/i.test(device.label) &&
            !/droidcam/i.test(device.label)
        ) ??
        cameras.find(
          (device) => !/droidcam/i.test(device.label)
        ) ??
        cameras[0];

      const selectedPrimary =
        cameras.some(
          (device) => device.deviceId === primaryCameraId
        )
          ? primaryCameraId
          : preferredPrimary?.deviceId ?? "";

      setPrimaryCameraId(selectedPrimary);

      // Prefer DroidCam as Camera 2.
      const preferredSecondary =
        cameras.find(
          (device) =>
            /droidcam/i.test(device.label) &&
            device.deviceId !== selectedPrimary
        ) ??
        cameras.find(
          (device) => device.deviceId !== selectedPrimary
        );

      setSecondaryCameraId((current) => {
        const currentExists = cameras.some(
          (device) => device.deviceId === current
        );

        if (currentExists && current !== selectedPrimary) {
          return current;
        }

        return preferredSecondary?.deviceId ?? "";
      });

    } catch (cause) {
      console.error("Camera enumeration failed:", cause);
    }
  }, [primaryCameraId]);

  useEffect(() => {
    const handleDeviceChange = () => {
      void refreshCameraDevices();
    };

    navigator.mediaDevices?.addEventListener(
      "devicechange",
      handleDeviceChange
    );

    return () => {
      navigator.mediaDevices?.removeEventListener(
        "devicechange",
        handleDeviceChange
      );
    };
  }, [refreshCameraDevices]);

  useEffect(() => {
    sceneObjectsRef.current = sceneObjects;
    selectedSceneObjectIdRef.current = selectedSceneObjectId;
    spatialInputModeRef.current = spatialInputMode;
    gestureDepthModeRef.current = gestureDepthMode;
  }, [
    sceneObjects,
    selectedSceneObjectId,
    spatialInputMode,
    gestureDepthMode,
  ]);


  const updateSceneObject = useCallback(
    (
      id: string,
      patch: Partial<SpatialSceneObject>
    ) => {
      const updated = sceneObjectsRef.current.map((object) =>
        object.id === id
          ? { ...object, ...patch }
          : object
      );

      sceneObjectsRef.current = updated;
      setSceneObjects(updated);
    },
    []
  );




  const handleSceneGesture = useCallback(
    (
      point: SpatialPoint | null,
      landmarks: NormalizedLandmark[] | null,
      timestamp: number,
      handIndex: 0 | 1 = 0
    ) => {
      const gesture = objectGestureRefs.current[handIndex];

      // Depth is no longer required for object acquisition.
      if (!landmarks || landmarks.length < 21) {
        if (gesture.pinching) {
          gesture.pinching = false;
          gesture.grabbedObjectId = null;
          gesture.offset = null;

          setInteractionMessage("Object released.");
          setGrabFeedback(null);
        }

        return;
      }

      const distance2D = (
        a: NormalizedLandmark,
        b: NormalizedLandmark
      ) => Math.hypot(
        a.x - b.x,
        a.y - b.y
      );

      const pinchDistance = distance2D(
        landmarks[4],
        landmarks[8]
      );

      const palmSpan = Math.max(
        0.001,
        distance2D(landmarks[5], landmarks[17])
      );

      const pinchRatio = pinchDistance / palmSpan;

      const pinching = gesture.pinching
        ? pinchRatio < 0.48
        : pinchRatio < 0.30;

      const video = videoRef.current;

      const width = video?.videoWidth || 640;
      const height = video?.videoHeight || 480;

      const matrix =
        stereoCalibrationRef.current?.camera1.matrix;

      const fx =
        matrix?.[0]?.[0] ??
        focalLengthPxRef.current ??
        width / (
          2 * Math.tan(
            horizontalFovDeg * Math.PI / 360
          )
        );

      const fy = matrix?.[1]?.[1] ?? fx;

      const cx = matrix?.[0]?.[2] ?? width / 2;
      const cy = matrix?.[1]?.[2] ?? height / 2;

      const indexTip = landmarks[8];

      // Continuously check projected X/Y overlap.
      // No hand-depth versus object-depth comparison occurs.
      const hit = findSpatialObjectAtImagePoint({
        objects: sceneObjectsRef.current,

        normalizedX: indexTip.x,
        normalizedY: indexTip.y,

        imageWidth: width,
        imageHeight: height,

        focalLengthPx: focalLengthPxRef.current,
        horizontalFovDeg,

        cameraMatrix: matrix ?? null,
      });

      const pointerX = (1 - indexTip.x) * width;
      const pointerY = indexTip.y * height;

      // Project the fingertip onto a chosen object depth plane.
      // This controls movement, not acquisition.
      const getPointOnDepthPlane = (
        depthMeters: number
      ): SpatialPoint => ({
        x: (
          pointerX - (width - cx)
        ) * depthMeters / fx,

        y: (
          cy - pointerY
        ) * depthMeters / fy,

        z: depthMeters,
      });

      // --------------------------------------------------
      // START PINCH: acquire the object in 2D X/Y range.
      // --------------------------------------------------

      if (!gesture.pinching && pinching) {
        gesture.pinching = true;

        const nearestObject = hit?.object ?? null;

        if (nearestObject) {
          gesture.grabbedObjectId = nearestObject.id;

          // Locked mode uses the object's depth plane.
          // Tracked mode uses hand Z only when available.
          if (
            gestureDepthModeRef.current === "tracked" &&
            point
          ) {
            gesture.offset = {
              x: nearestObject.position.x - point.x,
              y: nearestObject.position.y - point.y,
              z: nearestObject.position.z - point.z,
            };
          } else {
            const handOnObjectPlane =
              getPointOnDepthPlane(
                nearestObject.position.z
              );

            gesture.offset = {
              x: nearestObject.position.x - handOnObjectPlane.x,
              y: nearestObject.position.y - handOnObjectPlane.y,
              z: 0,
            };
          }

          selectedSceneObjectIdRef.current =
            nearestObject.id;

          setSelectedSceneObjectId(nearestObject.id);

          setInteractionMessage(
            `GRABBED · ${nearestObject.name}`
          );

          setGrabFeedback({
            objectId: nearestObject.id,
            objectName: nearestObject.name,
            mode: "one-hand",
          });
        } else {
          gesture.grabbedObjectId = null;
          gesture.offset = null;

          setInteractionMessage(
            "No object in X/Y range. Move the index fingertip over an object and pinch."
          );

          setGrabFeedback(null);
        }
      }

      // --------------------------------------------------
      // RELEASE PINCH.
      // --------------------------------------------------

      if (gesture.pinching && !pinching) {
        gesture.pinching = false;
        gesture.grabbedObjectId = null;
        gesture.offset = null;

        setInteractionMessage(
          hit
            ? `IN RANGE · ${hit.object.name} · Pinch to grab.`
            : "Object released."
        );

        setGrabFeedback(null);

        return;
      }

      // --------------------------------------------------
      // MOVE GRABBED OBJECT.
      // --------------------------------------------------

      if (
        gesture.pinching &&
        gesture.grabbedObjectId &&
        gesture.offset &&
        timestamp - gesture.lastMoveAt >= 40
      ) {
        const id = gesture.grabbedObjectId;

        const currentObject =
          sceneObjectsRef.current.find(
            (object) => object.id === id
          );

        if (!currentObject) return;

        let nextPosition: SpatialPoint;

        if (
          gestureDepthModeRef.current === "tracked" &&
          point
        ) {
          nextPosition = {
            x: point.x + gesture.offset.x,
            y: point.y + gesture.offset.y,
            z: point.z + gesture.offset.z,
          };
        } else {
          const handOnObjectPlane =
            getPointOnDepthPlane(
              currentObject.position.z
            );

          nextPosition = {
            x: handOnObjectPlane.x + gesture.offset.x,
            y: handOnObjectPlane.y + gesture.offset.y,
            z: currentObject.position.z,
          };
        }

        const updated = sceneObjectsRef.current.map(
          (object) =>
            object.id === id
              ? {
                ...object,
                position: nextPosition,
              }
              : object
        );

        sceneObjectsRef.current = updated;
        setSceneObjects(updated);

        gesture.lastMoveAt = timestamp;
      }
    },
    [
      setGrabFeedback,
      horizontalFovDeg,
    ]
  );






  const spatialFilterRef = useRef(new OneEuroFilter3D());

  // Keep the two hand tracks independent from the primary spatial filter.
  const handSpatialFiltersRef = useRef([
    new OneEuroFilter3D(),
    new OneEuroFilter3D(),
  ]);


  const handleTwoHandGesture = useCallback(
    (
      firstHand: NormalizedLandmark[] | null,
      secondHand: NormalizedLandmark[] | null,
      timestamp: number,
      firstWorldHand: WorldHandLandmark[] | null,
      secondWorldHand: WorldHandLandmark[] | null
    ): boolean => {
      const gesture = twoHandGestureRef.current;

      const reportStatus = (message: string) => {
        if (twoHandStatusRef.current !== message) {
          twoHandStatusRef.current = message;
          setTwoHandStatus(message);
        }
      };

      const resetOneHandGesture = () => {
        objectGestureRefs.current = [
          createObjectGestureState(),
          createObjectGestureState(),
        ];
      };

      const getHandMetrics = (
        hand: NormalizedLandmark[]
      ) => {
        const pinchDistance = Math.hypot(
          hand[4].x - hand[8].x,
          hand[4].y - hand[8].y
        );

        const palmWidth = Math.max(
          0.001,
          Math.hypot(
            hand[5].x - hand[17].x,
            hand[5].y - hand[17].y
          )
        );

        return {
          pinchRatio: pinchDistance / palmWidth,

          // Landmark 9 is the centre of the palm.
          center: {
            x: hand[9].x,
            y: hand[9].y,
          },
        };
      };

      const normalizeAngle = (angle: number) => {
        while (angle > Math.PI) angle -= Math.PI * 2;
        while (angle < -Math.PI) angle += Math.PI * 2;

        return angle;
      };

      // --------------------------------------------------
      // HAND LOSS / TWO-HAND RELEASE HANDLING
      // --------------------------------------------------

      if (
        !firstHand ||
        !secondHand ||
        firstHand.length < 21 ||
        secondHand.length < 21
      ) {
        if (gesture.active) {
          gesture.active = false;
          setTwoHandActive(false);
          gesture.targetObjectId = null;
          gesture.positionOffset = null;
          gesture.suppressSingleUntilOpen = true;
          setGrabFeedback(null);

          reportStatus(
            "Second hand lost. Release both hands to reset."
          );
        }

        if (gesture.suppressSingleUntilOpen) {
          const firstOpen =
            !firstHand ||
            getHandMetrics(firstHand).pinchRatio > 0.48;

          const secondOpen =
            !secondHand ||
            getHandMetrics(secondHand).pinchRatio > 0.48;

          if (firstOpen && secondOpen) {
            gesture.suppressSingleUntilOpen = false;

            reportStatus(
              "Two-hand controls ready. Pinch with both hands."
            );

            return false;
          }

          return true;
        }

        if (!firstHand && !secondHand) {
          reportStatus(
            "Show both hands to enable two-hand controls."
          );
        }

        return false;
      }

      const first = getHandMetrics(firstHand);
      const second = getHandMetrics(secondHand);

      const bothPinching =
        first.pinchRatio < 0.32 &&
        second.pinchRatio < 0.32;

      const bothReleased =
        first.pinchRatio > 0.48 &&
        second.pinchRatio > 0.48;

      // After completing a two-hand gesture, wait for both
      // hands to open before allowing one-hand grabbing again.
      if (gesture.suppressSingleUntilOpen) {
        if (bothReleased) {
          gesture.suppressSingleUntilOpen = false;

          reportStatus(
            "Two-hand controls ready. Pinch with both hands."
          );

          return false;
        }

        return true;
      }

      // --------------------------------------------------
      // RELEASE ACTIVE TWO-HAND TRANSFORMATION
      // --------------------------------------------------

      if (gesture.active && !(
        first.pinchRatio < 0.48 &&
        second.pinchRatio < 0.48
      )) {
        gesture.active = false;
        setTwoHandActive(false);
        gesture.targetObjectId = null;
        gesture.positionOffset = null;
        gesture.suppressSingleUntilOpen = true;

        reportStatus("Two-hand transformation completed.");
        setGrabFeedback(null);

        return true;
      }

      // --------------------------------------------------
      // MEASURE BOTH HANDS
      // --------------------------------------------------

      const video = videoRef.current;

      const width = video?.videoWidth || 640;
      const height = video?.videoHeight || 480;

      const centerX =
        (first.center.x + second.center.x) / 2;

      const centerY =
        (first.center.y + second.center.y) / 2;

      // Calculate separation in actual camera pixels.
      const deltaX =
        (second.center.x - first.center.x) * width;

      const deltaY =
        (second.center.y - first.center.y) * height;

      const handDistance = Math.hypot(
        deltaX,
        deltaY
      );

      const handAngle = Math.atan2(
        deltaY,
        deltaX
      );

      // --------------------------------------------------
      // START TWO-HAND TRANSFORMATION
      // --------------------------------------------------

      if (!gesture.active) {
        if (!bothPinching) {
          return false;
        }

        // Avoid unstable scaling when the hands are too close.
        if (handDistance < 45) {
          reportStatus(
            "Move your hands slightly apart before grabbing."
          );

          return true;
        }

        const objects = sceneObjectsRef.current;

        const selected =
          objects.find(
            (object) =>
              object.id === selectedSceneObjectIdRef.current &&
              object.visible
          ) ??
          objects.find((object) => object.visible) ??
          null;

        if (!selected) {
          reportStatus(
            "Create or select an object before transforming."
          );

          return true;
        }

        const matrix =
          stereoCalibrationRef.current?.camera1.matrix;

        const fx =
          matrix?.[0]?.[0] ??
          focalLengthPxRef.current ??
          width / (
            2 * Math.tan(
              horizontalFovDeg * Math.PI / 360
            )
          );

        const fy = matrix?.[1]?.[1] ?? fx;

        const cx = matrix?.[0]?.[2] ?? width / 2;
        const cy = matrix?.[1]?.[2] ?? height / 2;

        // Project the midpoint of both hands onto the
        // selected object's existing depth plane.
        const midpointOnPlane = {
          x: (
            (1 - centerX) * width -
            (width - cx)
          ) * selected.position.z / fx,

          y: (
            cy - centerY * height
          ) * selected.position.z / fy,

          z: selected.position.z,
        };

        // Maintain the original offset between the object
        // and the midpoint of the two hands.
        gesture.positionOffset = {
          x: selected.position.x - midpointOnPlane.x,
          y: selected.position.y - midpointOnPlane.y,
          z: 0,
        };

        gesture.active = true;
        setTwoHandActive(true);
        gesture.targetObjectId = selected.id;

        gesture.startDistancePx = handDistance;
        gesture.startScale = selected.scale;
        gesture.objectDepth = selected.position.z;

        // Record the initial 3D vector between the two tracked fingertips.
        gesture.startPalmNormal = averagePalmNormal(
          firstWorldHand,
          secondWorldHand
        );

        gesture.startScreenAngle = handAngle;

        // Preserve the object's initial Euler rotation.
        gesture.startRotation = {
          ...selected.rotation,
        };

        gesture.lastUpdateAt = timestamp;

        // Prevent the existing single-hand gesture controller
        // from simultaneously manipulating another object.
        resetOneHandGesture();

        selectedSceneObjectIdRef.current = selected.id;
        setSelectedSceneObjectId(selected.id);

        reportStatus(
          `Two-hand active: ${selected.name}. Spread to scale, rotate your hands, or move both together.`
        );

        setInteractionMessage(
          `Two-hand manipulation active · ${selected.name}`
        );

        setGrabFeedback({
          objectId: selected.id,
          objectName: selected.name,
          mode: "two-hand",
        });

        return true;
      }

      // --------------------------------------------------
      // UPDATE ACTIVE TRANSFORMATION
      // --------------------------------------------------

      if (
        !gesture.targetObjectId ||
        !gesture.positionOffset ||
        timestamp - gesture.lastUpdateAt < 33
      ) {
        return true;
      }

      const selectedObject =
        sceneObjectsRef.current.find(
          (object) =>
            object.id === gesture.targetObjectId
        );

      if (!selectedObject) {
        gesture.active = false;
        setTwoHandActive(false);
        gesture.targetObjectId = null;
        gesture.suppressSingleUntilOpen = true;

        reportStatus("Selected object no longer exists.");

        return true;
      }

      // SCALE:
      // The ratio between current and initial hand separation
      // controls uniform object scale.
      const scaleRatio =
        handDistance / gesture.startDistancePx;

      const targetScale = Math.max(
        0.1,
        Math.min(
          5,
          gesture.startScale * scaleRatio
        )
      );


      // --------------------------------------------------
      // ROTATION: APPROXIMATE 3D HAND-BASELINE ORIENTATION
      // --------------------------------------------------

      const rotationTarget = {
        ...gesture.startRotation,
      };

      // Z rotation: rotation of the line between hands in
      // the camera image plane.
      const screenRotationDelta = normalizeAngle(
        handAngle - gesture.startScreenAngle
      );

      rotationTarget.z =
        gesture.startRotation.z -
        THREE.MathUtils.radToDeg(screenRotationDelta);


      // --------------------------------------------------
      // X/Y ROTATION: TWO-HAND PALM ORIENTATION
      // --------------------------------------------------

      const currentPalmNormal = averagePalmNormal(
        firstWorldHand,
        secondWorldHand
      );

      if (
        gesture.startPalmNormal &&
        currentPalmNormal
      ) {
        const getPalmAngles = (normal: SpatialPoint) => ({
          // Wrist tilt forward/backward.
          pitch: Math.atan2(
            normal.y,
            Math.hypot(normal.x, normal.z)
          ),

          // Wrist tilt left/right.
          yaw: Math.atan2(
            normal.x,
            Math.max(0.15, -normal.z)
          ),
        });

        const startAngles = getPalmAngles(
          gesture.startPalmNormal
        );

        const currentAngles = getPalmAngles(
          currentPalmNormal
        );

        const pitchDelta = normalizeAngle(
          currentAngles.pitch - startAngles.pitch
        );

        const yawDelta = normalizeAngle(
          currentAngles.yaw - startAngles.yaw
        );

        // Sensitivity is deliberately moderate initially.
        const rotationSensitivity = 1.15;

        const pitchDegrees = THREE.MathUtils.radToDeg(
          pitchDelta
        ) * rotationSensitivity;

        const yawDegrees = THREE.MathUtils.radToDeg(
          yawDelta
        ) * rotationSensitivity;

        rotationTarget.x =
          gesture.startRotation.x +
          Math.max(-110, Math.min(110, pitchDegrees));

        rotationTarget.y =
          gesture.startRotation.y +
          Math.max(-110, Math.min(110, yawDegrees));
      }



      // TRANSLATION:
      // Move the midpoint onto the object's existing depth plane.
      const matrix =
        stereoCalibrationRef.current?.camera1.matrix;

      const fx =
        matrix?.[0]?.[0] ??
        focalLengthPxRef.current ??
        width / (
          2 * Math.tan(
            horizontalFovDeg * Math.PI / 360
          )
        );

      const fy = matrix?.[1]?.[1] ?? fx;

      const cx = matrix?.[0]?.[2] ?? width / 2;
      const cy = matrix?.[1]?.[2] ?? height / 2;

      const currentMidpoint = {
        x: (
          (1 - centerX) * width -
          (width - cx)
        ) * gesture.objectDepth / fx,

        y: (
          cy - centerY * height
        ) * gesture.objectDepth / fy,
      };

      const targetPosition = {
        x: currentMidpoint.x + gesture.positionOffset.x,
        y: currentMidpoint.y + gesture.positionOffset.y,
        z: gesture.objectDepth,
      };

      // Light smoothing reduces hand-jitter without making
      // the object feel excessively delayed.
      const positionAlpha = 0.65;
      const scaleAlpha = 0.45;
      const rotationAlpha = 0.65;

      const updatedObjects = sceneObjectsRef.current.map(
        (object) => {
          if (object.id !== gesture.targetObjectId) {
            return object;
          }

          return {
            ...object,

            position: {
              x:
                object.position.x +
                positionAlpha *
                (targetPosition.x - object.position.x),

              y:
                object.position.y +
                positionAlpha *
                (targetPosition.y - object.position.y),

              z: gesture.objectDepth,
            },

            scale:
              object.scale +
              scaleAlpha *
              (targetScale - object.scale),

            rotation: {
              x:
                object.rotation.x +
                rotationAlpha *
                (rotationTarget.x - object.rotation.x),

              y:
                object.rotation.y +
                rotationAlpha *
                (rotationTarget.y - object.rotation.y),

              z:
                object.rotation.z +
                rotationAlpha *
                (rotationTarget.z - object.rotation.z),
            },
          };
        }
      );

      sceneObjectsRef.current = updatedObjects;
      setSceneObjects(updatedObjects);

      gesture.lastUpdateAt = timestamp;

      return true;
    },
    [
      setGrabFeedback,
      setInteractionMessage,
      setTwoHandActive,
      horizontalFovDeg,
    ]
  );



  const updateStereoPoint = useCallback(() => {
    const calibration = stereoCalibrationRef.current;

    if (!calibration) return;

    const primary = primaryStereoTipRef.current;
    const secondary = secondaryStereoTipRef.current;

    if (!primary || !secondary) {
      setStereoSpatialPoint(null);

      setStereoDiagnostics({
        ...INITIAL_STEREO_DIAGNOSTICS,
        status: !primary
          ? "Waiting for Camera 1 hand"
          : "Waiting for Camera 2 hand",
      });

      lastStereoPairKeyRef.current = "";
      stereoFilterRef.current.reset();

      return;
    }

    // Compare the timestamps at which the latest hand observations
    // were processed by their respective video loops.
    //
    // This is a software timing approximation, not hardware exposure
    // synchronization.
    const pairSkewMs = Math.abs(
      primary.timestamp - secondary.timestamp
    );

    if (pairSkewMs > STEREO_THRESHOLDS.maxPairSkewMs) {
      setStereoDiagnostics((previous) => ({
        ...previous,
        status: "Waiting for a synchronized pair",
        pairSkewMs,
      }));

      // Keep the last valid point, but do not add a new one.
      return;
    }

    const pairKey =
      `${primary.timestamp.toFixed(2)}:` +
      `${secondary.timestamp.toFixed(2)}`;

    if (pairKey === lastStereoPairKeyRef.current) {
      return;
    }

    lastStereoPairKeyRef.current = pairKey;

    const result = triangulateStereoPoint(
      calibration,
      primary,
      secondary
    );

    if (!result) {
      setStereoSpatialPoint(null);

      setStereoDiagnostics({
        status: "Triangulation failed",
        pairSkewMs,
        rayGapMm: null,
        reprojectionErrorPx: null,
        depthCm: null,
      });

      stereoFilterRef.current.reset();

      return;
    }

    const depthMm = result.depthMm;

    const qualityAccepted =
      result.rayGapMm <=
      STEREO_THRESHOLDS.maxRayGapMm &&
      result.reprojectionErrorPx <=
      STEREO_THRESHOLDS.maxReprojectionErrorPx &&
      depthMm >= STEREO_THRESHOLDS.minDepthMm &&
      depthMm <= STEREO_THRESHOLDS.maxDepthMm;

    if (!qualityAccepted) {
      setStereoSpatialPoint(null);

      setStereoDiagnostics({
        status: "Low-confidence reconstruction rejected",
        pairSkewMs,
        rayGapMm: result.rayGapMm,
        reprojectionErrorPx: result.reprojectionErrorPx,
        depthCm: depthMm / 10,
      });

      stereoFilterRef.current.reset();

      return;
    }

    // Convert Camera 1 OpenCV coordinates (mm)
    // to the existing SpatialSketch convention (metres).
    //
    // The two sign inversions preserve the existing
    // mirrored X and upward-positive Y conventions.

    const cameraPoint: SpatialPoint = {
      x: -result.pointCamera1Mm.x / 1000,
      y: -result.pointCamera1Mm.y / 1000,
      z: result.pointCamera1Mm.z / 1000,
    };

    const pairTimestamp = Math.max(
      primary.timestamp,
      secondary.timestamp
    );

    const smoothedPoint = stereoFilterRef.current.update(
      cameraPoint,
      pairTimestamp
    );

    setStereoSpatialPoint(smoothedPoint);

    if (spatialInputModeRef.current === "stereo") {
      handleSceneGesture(
        smoothedPoint,
        primaryHandLandmarksRef.current,
        pairTimestamp,
        0
      );
    }

    setStereoDiagnostics({
      status: "Stereo reconstruction active",
      pairSkewMs,
      rayGapMm: result.rayGapMm,
      reprojectionErrorPx: result.reprojectionErrorPx,
      depthCm: depthMm / 10,
    });
  }, [handleSceneGesture]);

  const handleStereoCalibrationFile = async (
    event: ChangeEvent<HTMLInputElement>
  ) => {
    const input = event.currentTarget;
    const file = input.files?.[0];

    if (!file) return;

    try {
      setStereoCalibrationError("");

      const contents = await file.text();
      const parsed: unknown = JSON.parse(contents);

      // Validate the calibration generated by OpenCV.
      const loadedCalibration =
        parseStereoCalibration(parsed);

      // Update the runtime reference.
      stereoCalibrationRef.current = loadedCalibration;

      // Update React state for the interface.
      setStereoCalibration(loadedCalibration);
      setStereoCalibrationFileName(file.name);

      // Reset previous tracking results.
      stereoFilterRef.current.reset();
      lastStereoPairKeyRef.current = "";

      setStereoSpatialPoint(null);

      setStereoDiagnostics({
        status: "Validated calibration loaded",
        pairSkewMs: null,
        rayGapMm: null,
        reprojectionErrorPx: null,
        depthCm: null,
      });

      console.log("Stereo calibration loaded:", {
        baselineMm: loadedCalibration.baselineMm,
        stereoRmsPx: loadedCalibration.stereoRmsPx,
        camera2Transform: loadedCalibration.camera2ImageTransform,
      });

    } catch (cause) {
      const message =
        cause instanceof Error
          ? cause.message
          : String(cause);

      stereoCalibrationRef.current = null;

      setStereoCalibration(null);
      setStereoCalibrationFileName("");
      setStereoSpatialPoint(null);

      setStereoCalibrationError(message);

      setSpatialInputMode("monocular");

      setStereoDiagnostics({
        ...INITIAL_STEREO_DIAGNOSTICS,
        status: "Calibration loading failed",
      });

    } finally {
      input.value = "";
    }
  };



  const [sampleDistances, setSampleDistances] = useState<
    Record<CalibrationPointId, string>
  >({
    near: "35",
    middle: "55",
    far: "75",
  });

  const [samples, setSamples] = useState<DepthSample[]>(
    savedCalibration.calibration?.samples ?? []
  );
  const [calibration, setCalibration] =
    useState<DepthCalibration | null>(savedCalibration.calibration);

  const palmSpanValue = Number(physicalPalmSpanCm);

  const calibratedFocalLengthPx =
    calibration &&
      physicalPalmSpanCm.trim() !== "" &&
      Number.isFinite(palmSpanValue) &&
      palmSpanValue > 0
      ? estimateFocalLengthPx(
        calibration,
        palmSpanValue
      )
      : null;

  useEffect(() => {
    focalLengthPxRef.current = calibratedFocalLengthPx;
    spatialFilterRef.current.reset();
  }, [calibratedFocalLengthPx]);

  const [calibrationMessage, setCalibrationMessage] = useState(
    savedCalibration.calibration
      ? "Previous calibration restored."
      : "Capture three measured hand positions to calibrate depth."
  );

  useEffect(() => {
    calibrationRef.current = calibration;
    filteredDepthRef.current = null;
  }, [calibration]);

  const getSamplerCanvas = useCallback(() => {
    if (!samplerCanvasRef.current) {
      const canvas = document.createElement("canvas");

      canvas.width = BACKGROUND_WIDTH;
      canvas.height = BACKGROUND_HEIGHT;

      samplerCanvasRef.current = canvas;
    }

    return samplerCanvasRef.current;
  }, []);

  // Capture a low-resolution empty-scene reference.
  const captureBackground = useCallback(() => {
    const video = videoRef.current;

    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      setCalibrationMessage("Camera is not ready.");
      return;
    }

    const canvas = getSamplerCanvas();
    const ctx = canvas.getContext("2d", {
      willReadFrequently: true,
    });

    if (!ctx) {
      setCalibrationMessage("Unable to create background reference.");
      return;
    }

    ctx.drawImage(video, 0, 0, BACKGROUND_WIDTH, BACKGROUND_HEIGHT);

    const imageData = ctx.getImageData(
      0,
      0,
      BACKGROUND_WIDTH,
      BACKGROUND_HEIGHT
    );

    backgroundPixelsRef.current = new Uint8ClampedArray(imageData.data);
    setBackgroundCaptured(true);

    setCalibrationMessage(
      "Background captured. Keep the camera position and lighting stable."
    );
  }, [getSamplerCanvas]);

  // Compare the current scene against the captured background.
  // This is a foreground-change indicator, not a depth sensor.
  const calculateBackgroundDifference = useCallback(
    (video: HTMLVideoElement): number | null => {
      const reference = backgroundPixelsRef.current;

      if (!reference) return null;

      const canvas = getSamplerCanvas();
      const ctx = canvas.getContext("2d", {
        willReadFrequently: true,
      });

      if (!ctx) return null;

      ctx.drawImage(video, 0, 0, BACKGROUND_WIDTH, BACKGROUND_HEIGHT);

      const current = ctx.getImageData(
        0,
        0,
        BACKGROUND_WIDTH,
        BACKGROUND_HEIGHT
      ).data;

      let changedPixels = 0;
      const totalPixels = BACKGROUND_WIDTH * BACKGROUND_HEIGHT;

      for (let i = 0; i < current.length; i += 4) {
        const difference =
          (
            Math.abs(current[i] - reference[i]) +
            Math.abs(current[i + 1] - reference[i + 1]) +
            Math.abs(current[i + 2] - reference[i + 2])
          ) / 3;

        if (difference > 32) {
          changedPixels++;
        }
      }

      return (changedPixels / totalPixels) * 100;
    },
    [getSamplerCanvas]
  );

  const stopCamera = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    landmarkerRef.current?.close();
    landmarkerRef.current = null;

    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    primaryActiveDeviceIdRef.current = "";
    setPrimaryActiveDeviceId("");
    primaryLatestFrameAtRef.current = null;

    setPrimaryCameraLabel("");
    setPrimaryReportedFps(null);

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    recentWidthsRef.current = [];
    filteredDepthRef.current = null;
    backgroundPixelsRef.current = null;
    spatialFilterRef.current.reset();

    primaryStereoTipRef.current = null;

    // Reset both independent single-hand controllers.
    objectGestureRefs.current = [
      createObjectGestureState(),
      createObjectGestureState(),
    ];

    twoHandGestureRef.current = {
      active: false,
      targetObjectId: null,

      startDistancePx: 0,
      startScale: 1,
      objectDepth: 0.6,

      startPalmNormal: null,
      startScreenAngle: 0,

      startRotation: {
        x: 0,
        y: 0,
        z: 0,
      },

      positionOffset: null,

      lastUpdateAt: 0,
      suppressSingleUntilOpen: false,
    };

    setTwoHandActive(false);
    setGrabFeedback(null);
    hoveredObjectIdsByHandRef.current = [null, null];
    setHoveredObjectIdsByHand([null, null]);
    setSpatialHandPositions([]);
    handSpatialFiltersRef.current.forEach(
      (filter) => filter.reset()
    );

    twoHandStatusRef.current =
      "Select an object, then pinch with both hands.";

    setTwoHandStatus(twoHandStatusRef.current);

    stereoFilterRef.current.reset();

    lastStereoPairKeyRef.current = "";

    setStereoSpatialPoint(null);

    setBackgroundCaptured(false);
    setSpatialPoint(null);
    setDebug(INITIAL_DEBUG);
    setStatus("idle");
  },
    [setGrabFeedback, setTwoHandActive]
  );



  const stopSecondaryCamera = useCallback(() => {
    if (secondaryRafRef.current !== null) {
      cancelAnimationFrame(secondaryRafRef.current);
      secondaryRafRef.current = null;
    }

    const previousStream = secondaryStreamRef.current;
    secondaryStreamRef.current = null;

    secondaryLandmarkerRef.current?.close();
    secondaryLandmarkerRef.current = null;

    previousStream?.getTracks().forEach((track) => track.stop());

    if (secondaryVideoRef.current) {
      secondaryVideoRef.current.pause();
      secondaryVideoRef.current.srcObject = null;
    }

    if (secondaryLandmarkCanvasRef.current) {
      const ctx = secondaryLandmarkCanvasRef.current.getContext("2d");
      const canvas = secondaryLandmarkCanvasRef.current;

      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    }

    secondaryLatestFrameAtRef.current = null;

    secondaryStereoTipRef.current = null;

    stereoFilterRef.current.reset();

    lastStereoPairKeyRef.current = "";

    setStereoSpatialPoint(null);

    setSecondaryCameraLabel("");
    setSecondaryMetrics(INITIAL_CAMERA_METRICS);
    setSecondaryDelegate(null);
    setSecondaryHandDetected(false);
    setSecondaryError("");
    setSecondaryStatus("idle");
  }, []);




  const startSecondaryCamera = useCallback(async () => {
    if (
      secondaryStatus === "starting" ||
      secondaryStatus === "running"
    ) {
      return;
    }

    try {
      setSecondaryError("");

      if (!secondaryCameraId) {
        throw new Error("Select the secondary camera first.");
      }

      if (
        secondaryCameraId === primaryCameraId ||
        secondaryCameraId === primaryActiveDeviceIdRef.current
      ) {
        throw new Error(
          "Primary and secondary cameras must be different devices."
        );
      }

      setSecondaryStatus("starting");

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          deviceId: { exact: secondaryCameraId },
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30, max: 30 },
        },
      });

      secondaryStreamRef.current = stream;

      const video = secondaryVideoRef.current;

      if (!video) {
        throw new Error("Secondary video element not found.");
      }

      video.srcObject = stream;
      await video.play();

      const track = stream.getVideoTracks()[0];
      const settings = track.getSettings();

      // Camera 2 prefers CPU to avoid competing with Camera 1 GPU inference.
      const initialized = await createHandLandmarker("CPU");

      secondaryLandmarkerRef.current = initialized.landmarker;
      setSecondaryDelegate(initialized.delegate);

      const width = video.videoWidth || settings.width || 640;
      const height = video.videoHeight || settings.height || 480;

      const canvas = secondaryLandmarkCanvasRef.current;

      if (canvas) {
        canvas.width = width;
        canvas.height = height;
      }

      setSecondaryCameraLabel(track.label || "Secondary camera");

      setSecondaryMetrics({
        width,
        height,
        reportedFps: settings.frameRate ?? null,
        observedFps: 0,
        inferenceFps: 0,
        frameArrivalGapMs: null,
      });

      setSecondaryStatus("running");

      let lastVideoTime = -1;
      let lastInferenceAt = 0;
      let lastUiUpdate = 0;

      let frameCount = 0;
      let inferenceCount = 0;

      let metricsWindowStart = performance.now();

      const inferenceInterval = 100; // 10 FPS initially.

      const processSecondaryFrame = () => {
        if (secondaryStreamRef.current !== stream) return;

        const now = performance.now();

        if (
          video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
          video.currentTime !== lastVideoTime
        ) {
          lastVideoTime = video.currentTime;

          secondaryLatestFrameAtRef.current = now;
          frameCount++;

          if (now - lastInferenceAt >= inferenceInterval) {
            const result = secondaryLandmarkerRef.current?.detectForVideo(
              video,
              now
            );

            lastInferenceAt = now;

            if (result) {
              inferenceCount++;

              const hand = result.landmarks?.[0];
              const overlay = secondaryLandmarkCanvasRef.current;


              // Store Camera 2 index-fingertip observation.
              const secondaryTip = hand?.[8];

              secondaryStereoTipRef.current = secondaryTip
                ? {
                  x: secondaryTip.x * video.videoWidth,
                  y: secondaryTip.y * video.videoHeight,
                  width: video.videoWidth,
                  height: video.videoHeight,
                  timestamp: now,
                }
                : null;

              // Attempt reconstruction with the latest Camera 1 observation.
              updateStereoPoint();


              if (overlay) {
                if (
                  overlay.width !== video.videoWidth ||
                  overlay.height !== video.videoHeight
                ) {
                  overlay.width = video.videoWidth;
                  overlay.height = video.videoHeight;
                }

                const ctx = overlay.getContext("2d");

                if (hand) {
                  drawHand(overlay, hand);
                } else {
                  ctx?.clearRect(
                    0,
                    0,
                    overlay.width,
                    overlay.height
                  );
                }
              }

              if (now - lastUiUpdate >= 250) {
                setSecondaryHandDetected(Boolean(hand));
                lastUiUpdate = now;
              }
            }
          }
        }

        const elapsed = now - metricsWindowStart;

        if (elapsed >= 1000) {
          const observedFps = frameCount * 1000 / elapsed;
          const inferenceFps = inferenceCount * 1000 / elapsed;

          const primaryFrameAt = primaryLatestFrameAtRef.current;
          const secondaryFrameAt = secondaryLatestFrameAtRef.current;

          const frameArrivalGapMs =
            primaryFrameAt !== null &&
              secondaryFrameAt !== null &&
              now - primaryFrameAt < 750
              ? Math.abs(primaryFrameAt - secondaryFrameAt)
              : null;

          setSecondaryMetrics((previous) => ({
            ...previous,
            observedFps,
            inferenceFps,
            frameArrivalGapMs,
          }));

          frameCount = 0;
          inferenceCount = 0;
          metricsWindowStart = now;
        }

        secondaryRafRef.current = requestAnimationFrame(
          processSecondaryFrame
        );
      };

      processSecondaryFrame();

      track.addEventListener(
        "ended",
        () => {
          if (secondaryStreamRef.current === stream) {
            stopSecondaryCamera();
            setSecondaryError("Secondary camera disconnected.");
          }
        },
        { once: true }
      );

      console.log("Secondary camera:", track.label);
      console.log("Secondary settings:", settings);
      console.log("Secondary inference delegate:", initialized.delegate);

    } catch (cause) {
      stopSecondaryCamera();

      const message =
        cause instanceof Error
          ? cause.message
          : String(cause);

      setSecondaryError(message);
      setSecondaryStatus("error");
    }
  }, [
    secondaryStatus,
    secondaryCameraId,
    primaryCameraId,
    stopSecondaryCamera,
    updateStereoPoint,
  ]);




  const startCamera = useCallback(async () => {
    if (status === "starting" || status === "running") return;

    try {
      setError("");
      setStatus("starting");

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access requires localhost or HTTPS.");
      }

      const videoConstraints = {
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30, max: 30 },

        deviceId: primaryCameraId
          ? { exact: primaryCameraId }
          : undefined,

        facingMode: primaryCameraId
          ? undefined
          : "user",

        resizeMode: { ideal: "none" },
      } satisfies MediaTrackConstraints & {
        resizeMode: ConstrainDOMString;
      };

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: videoConstraints,
      });

      // Inspect the actual camera stream.
      const videoTrack = stream.getVideoTracks()[0];

      const primarySettings = videoTrack.getSettings();

      setPrimaryCameraLabel(
        videoTrack.label || "Primary camera"
      );

      setPrimaryReportedFps(
        primarySettings.frameRate ?? null
      );

      primaryActiveDeviceIdRef.current =
        primarySettings.deviceId ?? primaryCameraId;
      setPrimaryActiveDeviceId(primaryActiveDeviceIdRef.current);

      void refreshCameraDevices();

      console.log("Selected camera:", videoTrack.label);
      console.log("Actual camera settings:", videoTrack.getSettings());
      console.log("Camera capabilities:", videoTrack.getCapabilities());

      streamRef.current = stream;

      const video = videoRef.current;

      if (!video) {
        throw new Error("Video element not found.");
      }

      video.srcObject = stream;

      await video.play();

      const actualWidth = video.videoWidth || 640;
      const actualHeight = video.videoHeight || 480;

      setCameraImageWidth(actualWidth);

      setCameraAspectRatio(
        actualWidth / actualHeight
      );

      const initialized = await createHandLandmarker("GPU", 2);

      landmarkerRef.current = initialized.landmarker;

      setStatus("running");

      let lastVideoTime = -1;
      let lastDetectionAt = 0;
      let lastUiUpdate = 0;
      let lastSpatialUiUpdate = 0;
      let lastHandPreviewUpdate = 0;

      let fpsWindowStart = performance.now();
      let processedFrames = 0;
      let measuredFps = 0;

      const targetInterval = 1000 / 30;

      const processFrame = () => {
        const now = performance.now();

        if (
          video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
          video.currentTime !== lastVideoTime &&
          now - lastDetectionAt >= targetInterval
        ) {
          lastVideoTime = video.currentTime;
          lastDetectionAt = now;
          primaryLatestFrameAtRef.current = now;

          const result = landmarkerRef.current?.detectForVideo(
            video,
            now
          );

          processedFrames++;

          if (now - fpsWindowStart >= 1000) {
            measuredFps =
              (processedFrames * 1000) / (now - fpsWindowStart);

            processedFrames = 0;
            fpsWindowStart = now;
          }

          const canvas = landmarkCanvasRef.current;

          if (
            canvas &&
            (canvas.width !== video.videoWidth ||
              canvas.height !== video.videoHeight)
          ) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }


          // Detect up to two hands.
          // Sort by palm position so the left/right ordering stays
          // consistent for the two-hand rotation calculation.
          const detectedHandEntries = [
            ...(result?.landmarks ?? []),
          ]
            .map((landmarks, originalIndex) => ({
              landmarks,
              worldLandmarks:
                result?.worldLandmarks?.[originalIndex] ?? null,
            }))
            .slice(0, 2)
            .sort(
              (a, b) => a.landmarks[9].x - b.landmarks[9].x
            );

          const detectedHands = detectedHandEntries.map(
            (entry) => entry.landmarks
          );

          const detectedWorldHands = detectedHandEntries.map(
            (entry) => entry.worldLandmarks
          );

          // --------------------------------------------------
          // INDEPENDENT TWO-HAND OBJECT PROXIMITY
          // --------------------------------------------------

          const cameraMatrix =
            stereoCalibrationRef.current?.camera1.matrix ?? null;

          const handHoverTargets: [string | null, string | null] = [
            null,
            null,
          ];

          detectedHands.forEach((hand, index) => {
            const hit = findSpatialObjectAtImagePoint({
              objects: sceneObjectsRef.current,

              normalizedX: hand[8].x,
              normalizedY: hand[8].y,

              imageWidth: video.videoWidth,
              imageHeight: video.videoHeight,

              focalLengthPx: focalLengthPxRef.current,
              horizontalFovDeg,

              cameraMatrix,
            });

            handHoverTargets[index] =
              hit?.object.id ?? null;
          });

          // Updates both hands even if only one hand is detected.
          updateHandHoverTargets(handHoverTargets);


          const imageHand = detectedHands[0] ?? null;

          primaryHandLandmarksRef.current = imageHand;

          // Estimate an independent camera-relative XYZ point
          // for each detected hand.
          const handSpatialPoints: Array<SpatialPoint | null> =
            detectedHands.map((hand, index) =>
              estimateTrackedHandPoint(
                hand,
                video.videoWidth,
                video.videoHeight,
                calibrationRef.current,
                focalLengthPxRef.current,
                horizontalFovDeg,
                handSpatialFiltersRef.current[index],
                now
              )
            );

          // Reset filters when the corresponding hand disappears.
          if (!detectedHands[0]) {
            handSpatialFiltersRef.current[0].reset();
          }

          if (!detectedHands[1]) {
            handSpatialFiltersRef.current[1].reset();
          }

          // Process two-hand transformation before one-hand grabbing.
          const twoHandGestureActive = handleTwoHandGesture(
            detectedHands[0] ?? null,
            detectedHands[1] ?? null,
            now,
            detectedWorldHands[0] ?? null,
            detectedWorldHands[1] ?? null
          );

          // --------------------------------------------------
          // INDEPENDENT SINGLE-HAND OBJECT INTERACTION
          // --------------------------------------------------

          if (
            spatialInputModeRef.current === "monocular" &&
            !twoHandGestureActive
          ) {
            const handIndices = [0, 1] as const;

            handIndices.forEach((handIndex) => {
              handleSceneGesture(
                handSpatialPoints[handIndex] ?? null,
                detectedHands[handIndex] ?? null,
                now,
                handIndex
              );
            });
          }

          // Publish both hand coordinates at approximately 15 FPS.
          if (now - lastHandPreviewUpdate >= 66) {
            const previewHands = handSpatialPoints.flatMap(
              (handPoint, index) => {
                if (!handPoint) return [];

                const isGrabActive =
                  twoHandGestureRef.current.active ||
                  Boolean(
                    objectGestureRefs.current[
                      index as 0 | 1
                    ].grabbedObjectId
                  );

                const isInRange =
                  hoveredObjectIdsByHandRef.current[index] !== null;

                return [{
                  id: `hand-${index + 1}`,
                  label: `Hand ${index + 1}`,
                  point: handPoint,
                  color: isGrabActive
                    ? "#22c55e"
                    : isInRange
                      ? "#a3e635"
                      : index === 0
                        ? "#38bdf8"
                        : "#a78bfa",
                }];
              }
            );

            setSpatialHandPositions(previewHands);

            lastHandPreviewUpdate = now;
          }



          const primaryTip = imageHand?.[8];
          primaryStereoTipRef.current = primaryTip
            ? {
              x: primaryTip.x * video.videoWidth,
              y: primaryTip.y * video.videoHeight,
              width: video.videoWidth,
              height: video.videoHeight,
              timestamp: now,
            }
            : null;
          updateStereoPoint();

          let palmWidth: number | null;
          let rawDepth: number | null = null;
          let filteredDepth: number | null = null;

          const backgroundDifference =
            calculateBackgroundDifference(video);


          if (imageHand && canvas) {

            const twoHandGrabActive =
              twoHandGestureRef.current.active;


            const handHoverTargets =
              hoveredObjectIdsByHandRef.current;

            detectedHands.forEach((hand, index) => {
              const isGrabbing =
                twoHandGrabActive ||
                Boolean(
                  objectGestureRefs.current[
                    index as 0 | 1
                  ].grabbedObjectId
                );

              const isInRange =
                handHoverTargets[index] !== null;

              const handColor = isGrabbing
                ? "#22c55e"
                : isInRange
                  ? "#a3e635"
                  : index === 0
                    ? "#38bdf8"
                    : "#a78bfa";

              const tipState =
                isGrabbing
                  ? "grabbed"
                  : isInRange
                    ? "in-range"
                    : "idle";

              drawHand(
                canvas,
                hand,
                index === 0,
                handColor,
                tipState
              );
            });


            const indexTip = imageHand[8];

            palmWidth = getPalmWidthPx(
              imageHand,
              video.videoWidth,
              video.videoHeight
            );

            const palmLength = getPalmLengthPx(
              imageHand,
              video.videoWidth,
              video.videoHeight
            );

            let palmPoseConfidence: number | null = null;

            if (palmWidth !== null && palmLength !== null) {
              recentWidthsRef.current.push({
                timestamp: now,
                width: palmWidth,
                length: palmLength,
              });

              recentWidthsRef.current =
                recentWidthsRef.current.filter(
                  (item) => now - item.timestamp <= 1500
                );

              const activeCalibration = calibrationRef.current;

              if (activeCalibration) {
                rawDepth = estimateDepthCm(
                  palmWidth,
                  activeCalibration,
                  palmLength
                );

                palmPoseConfidence = estimatePalmPoseConfidence(
                  palmWidth,
                  palmLength,
                  activeCalibration
                );

                if (
                  rawDepth !== null &&
                  palmPoseConfidence >= 0.45
                ) {
                  // More confidence permits faster depth updates.
                  // Poorly matched palm orientation produces less
                  // influence on the filtered depth.
                  const alpha =
                    0.18 + 0.22 * palmPoseConfidence;

                  filteredDepth =
                    filteredDepthRef.current === null
                      ? rawDepth
                      : filteredDepthRef.current +
                      alpha *
                      (rawDepth - filteredDepthRef.current);

                  filteredDepthRef.current = filteredDepth;
                } else {
                  // Hold the last trustworthy depth instead of
                  // converting a palm rotation into false Z motion.
                  filteredDepth = filteredDepthRef.current;
                }
              }
            }


            // Use calibrated palm depth as the camera-relative reference.
            // Do not add hand-relative MediaPipe world Z directly to it.
            const depthForProjection = filteredDepth;

            if (depthForProjection !== null) {
              const candidate = projectToCameraSpace({
                normalizedX: indexTip.x,
                normalizedY: indexTip.y,

                depthCm: depthForProjection,

                imageWidth: video.videoWidth,
                imageHeight: video.videoHeight,

                // Use measured focal length when available.
                focalLengthPx: focalLengthPxRef.current,

                // Fallback only when physical palm span is unavailable.
                horizontalFovDeg,

                // Match the mirrored camera preview.
                mirrorX: true,
              });

              if (candidate) {
                const smoothed = spatialFilterRef.current.update(
                  candidate,
                  now
                );

                // Update at up to 30 Hz instead of 15 Hz.
                if (now - lastSpatialUiUpdate >= 33) {
                  setSpatialPoint(smoothed);
                  lastSpatialUiUpdate = now;
                }
              } else {
                spatialFilterRef.current.reset();
                setSpatialPoint(null);
              }
            } else {
              spatialFilterRef.current.reset();
              setSpatialPoint(null);
            }


            if (now - lastUiUpdate >= 200) {
              setDebug({
                detected: true,
                fps: measuredFps,
                x: indexTip.x,
                y: indexTip.y,
                imageZ: indexTip.z,
                worldZ: result?.worldLandmarks?.[0]?.[8]?.z ?? null,
                palmWidth,
                rawDepth,
                filteredDepth,
                backgroundDifference,
                tipDepthCm: filteredDepth,
                palmPoseConfidence,
              });

              lastUiUpdate = now;
            }
          } else {
            primaryHandLandmarksRef.current = null;

            if (canvas) {
              const ctx = canvas.getContext("2d");
              ctx?.clearRect(0, 0, canvas.width, canvas.height);
            }

            filteredDepthRef.current = null;
            spatialFilterRef.current.reset();
            setSpatialPoint(null);

            if (now - lastUiUpdate >= 200) {
              setDebug({
                ...INITIAL_DEBUG,
                fps: measuredFps,
                backgroundDifference,
              });

              lastUiUpdate = now;
            }
          }
        }

        rafRef.current = requestAnimationFrame(processFrame);
      };

      processFrame();
    } catch (cause) {
      stopCamera();

      const message =
        cause instanceof Error ? cause.message : String(cause);

      setError(message);
      setStatus("error");
    }
  }, [
    status,
    stopCamera,
    calculateBackgroundDifference,
    primaryCameraId,
    refreshCameraDevices,
    updateStereoPoint,
    handleSceneGesture,
    handleTwoHandGesture,
    updateHandHoverTargets,
    horizontalFovDeg,
  ]);

  const updateSampleDistance = (
    id: CalibrationPointId,
    value: string
  ) => {
    setSampleDistances((previous) => ({
      ...previous,
      [id]: value,
    }));
  };


  const captureCalibrationSample = (id: CalibrationPointId) => {
    if (status !== "running" || !debug.detected) {
      setCalibrationMessage(
        "Start the camera and show your hand first."
      );
      return;
    }

    const distanceCm = Number(sampleDistances[id]);

    if (
      !Number.isFinite(distanceCm) ||
      distanceCm < 10 ||
      distanceCm > 300
    ) {
      setCalibrationMessage(
        "Enter a valid measured distance between 10 and 300 cm."
      );
      return;
    }

    const now = performance.now();

    // Retrieve paired width and length measurements.
    const recent = recentWidthsRef.current
      .filter(
        (reading) => now - reading.timestamp <= 1200
      )
      .slice(-20);

    if (recent.length < 5) {
      setCalibrationMessage(
        "Hold your palm steadily in view for at least one second."
      );
      return;
    }

    // Calculate both measurements from the same frames.
    const palmWidthPx = median(
      recent.map((reading) => reading.width)
    );

    const palmLengthPx = median(
      recent.map((reading) => reading.length)
    );

    if (
      !Number.isFinite(palmWidthPx) ||
      !Number.isFinite(palmLengthPx) ||
      palmWidthPx <= 5 ||
      palmLengthPx <= 5
    ) {
      setCalibrationMessage(
        "Unable to measure palm width and length. Face your palm towards the camera."
      );
      return;
    }

    // Save both measurements.
    const newSample: DepthSample = {
      id,
      distanceCm,
      palmWidthPx,
      palmLengthPx,
    };

    const nextSamples = [
      ...samples.filter(
        (sample) => sample.id !== id
      ),
      newSample,
    ];

    const orderedSamples = SAMPLE_DEFINITIONS
      .map((definition) =>
        nextSamples.find(
          (sample) => sample.id === definition.id
        )
      )
      .filter(
        (sample): sample is DepthSample =>
          sample !== undefined
      );

    setSamples(orderedSamples);

    const nextCalibration =
      orderedSamples.length === 3
        ? buildDepthCalibration(orderedSamples)
        : null;

    // Update the active calibration immediately.
    calibrationRef.current = nextCalibration;
    setCalibration(nextCalibration);

    filteredDepthRef.current = null;
    spatialFilterRef.current.reset();
    setSpatialPoint(null);

    if (nextCalibration) {
      const orientationAware =
        nextCalibration.scaleAreaPxCm !== undefined &&
        nextCalibration.referencePalmAspectRatio !== undefined;

      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          samples: orderedSamples,
          backgroundDistance,
        })
      );

      setCalibrationMessage(
        orientationAware
          ? `Orientation-aware calibration complete. Error: ${nextCalibration.meanAbsolutePercentError.toFixed(2)}%.`
          : "Calibration is still using width-only estimation. Recapture all three positions with palm width and length."
      );
    } else {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          samples: orderedSamples,
          backgroundDistance,
        })
      );

      setCalibrationMessage(
        `${orderedSamples.length}/3 positions captured. Width and length recorded.`
      );
    }
  };


  const saveBackgroundDistance = (value: string) => {
    setBackgroundDistance(value);

    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        samples,
        backgroundDistance: value,
      })
    );
  };

  const resetCalibration = () => {
    setSamples([]);
    setCalibration(null);
    calibrationRef.current = null;
    setCalibrationMessage("Calibration cleared. Capture three new positions.");
    filteredDepthRef.current = null;
    spatialFilterRef.current.reset();
    setSpatialPoint(null);
    localStorage.removeItem(STORAGE_KEY);
  };

  const validBackgroundDistance =
    Number(backgroundDistance) > 0
      ? Number(backgroundDistance)
      : null;

  const backgroundBoundaryWarning =
    backgroundCaptured &&
    validBackgroundDistance !== null &&
    debug.filteredDepth !== null &&
    debug.filteredDepth >= validBackgroundDistance - 5;

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
      }

      if (secondaryRafRef.current !== null) {
        cancelAnimationFrame(secondaryRafRef.current);
      }

      landmarkerRef.current?.close();
      secondaryLandmarkerRef.current?.close();
      secondaryLandmarkerRef.current = null;

      streamRef.current
        ?.getTracks()
        .forEach((track) => track.stop());

      secondaryStreamRef.current
        ?.getTracks()
        .forEach((track) => track.stop());
    };
  }, []);

  const qualityLabel = calibration
    ? calibration.quality.toUpperCase()
    : "NOT CALIBRATED";

  const activeSpatialPoint =
    spatialInputMode === "stereo"
      ? stereoSpatialPoint
      : spatialPoint;

  const spatialSourceLabel =
    spatialInputMode === "stereo"
      ? "STEREO · CAMERA 1 + 2"
      : "MONOCULAR · CAMERA 1";

  const downloadStereoCheckerboard = () => {
    const columns = Math.max(3, Math.floor(stereoBoardColumns));
    const rows = Math.max(3, Math.floor(stereoBoardRows));
    const square = Number(stereoSquareSizeMm);

    if (!Number.isFinite(square) || square <= 0) {
      setStereoCaptureMessage("Enter a valid square size.");
      return;
    }

    const margin = square / 2;

    const width = (columns + 2) * square;
    const height = (rows + 2) * square;

    let squares = "";

    // A 9 x 6 inner-corner board needs 10 x 7 squares.
    for (let row = 0; row <= rows; row++) {
      for (let col = 0; col <= columns; col++) {
        if ((row + col) % 2 === 0) {
          const x = margin + col * square;
          const y = margin + row * square;

          squares += `<rect x="${x}" y="${y}" width="${square}" height="${square}" fill="#000"/>`;
        }
      }
    }

    const svg = `
    <svg xmlns="http://www.w3.org/2000/svg"
         width="${width}mm"
         height="${height}mm"
         viewBox="0 0 ${width} ${height}">
      <rect width="${width}" height="${height}" fill="white"/>
      ${squares}
    </svg>
  `;

    const blob = new Blob([svg], {
      type: "image/svg+xml",
    });

    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");

    anchor.href = url;
    anchor.download = "spatial-sketch-stereo-checkerboard.svg";

    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();

    URL.revokeObjectURL(url);
  };


  const selectStereoCaptureFolder = async () => {
    try {
      const folder = await chooseStereoCaptureFolder();

      stereoFolderRef.current = folder;
      stereoPairIndexRef.current = 1;

      setStereoFolderName(folder.name);
      setStereoPairCount(0);

      setStereoCaptureMessage(
        `Output folder selected: ${folder.name}. Ready to capture calibration pairs.`
      );
    } catch (cause) {
      const message =
        cause instanceof Error
          ? cause.message
          : String(cause);

      if (
        cause instanceof DOMException &&
        cause.name === "AbortError"
      ) {
        return;
      }

      setStereoCaptureMessage(message);
    }
  };


  const captureStereoCalibrationPair = async () => {
    const primaryVideo = videoRef.current;
    const secondaryVideo = secondaryVideoRef.current;
    const folder = stereoFolderRef.current;

    if (
      status !== "running" ||
      secondaryStatus !== "running"
    ) {
      setStereoCaptureMessage(
        "Both cameras must be running before capturing a stereo pair."
      );
      return;
    }

    if (!primaryVideo || !secondaryVideo || !folder) {
      setStereoCaptureMessage(
        "Select an output folder and connect both cameras first."
      );
      return;
    }

    setStereoCaptureBusy(true);

    try {
      const pairIndex = stereoPairIndexRef.current;

      await captureStereoPairFiles(
        primaryVideo,
        secondaryVideo,
        folder,
        pairIndex,
        {
          innerCornersColumns: stereoBoardColumns,
          innerCornersRows: stereoBoardRows,
          squareSizeMm: stereoSquareSizeMm,
          nominalBaselineMm: Math.hypot(160, 15),
        }
      );

      stereoPairIndexRef.current++;

      setStereoPairCount((count) => count + 1);

      setStereoCaptureMessage(
        `Pair ${pairIndex} saved successfully. Move the checkerboard to another position and capture the next pair.`
      );
    } catch (cause) {
      const message =
        cause instanceof Error
          ? cause.message
          : String(cause);

      setStereoCaptureMessage(message);
    } finally {
      setStereoCaptureBusy(false);
    }
  };


  const handleModelImport = async (
    event: ChangeEvent<HTMLInputElement>
  ) => {
    const input = event.currentTarget;
    const file = input.files?.[0];

    if (!file) return;

    try {
      setModelImportBusy(true);
      setModelImportMessage(`Importing ${file.name}...`);

      const extension = file.name
        .split(".")
        .pop()
        ?.toLowerCase();

      if (extension !== "glb" && extension !== "gltf") {
        throw new Error(
          "Unsupported model format. Select a .glb or .gltf file."
        );
      }

      // Avoid unexpectedly large uploads on the local laptop.
      const maximumFileSize = 100 * 1024 * 1024;

      if (file.size > maximumFileSize) {
        throw new Error(
          "The model exceeds the 100 MB import limit."
        );
      }

      let sourceData: ArrayBuffer | string;

      if (extension === "glb") {
        // GLB contains its geometry and embedded resources
        // in a single binary file.
        sourceData = await file.arrayBuffer();
      } else {
        // Only self-contained GLTF files are supported in
        // this import pass.
        const text = await file.text();

        const document = JSON.parse(text) as {
          buffers?: Array<{ uri?: string }>;
          images?: Array<{ uri?: string }>;
        };

        const externalUris = [
          ...(document.buffers ?? []),
          ...(document.images ?? []),
        ]
          .map((resource) => resource.uri)
          .filter(
            (uri): uri is string =>
              typeof uri === "string" &&
              !uri.startsWith("data:")
          );

        if (externalUris.length > 0) {
          throw new Error(
            "This GLTF references separate texture or binary files. " +
            "Please export it as a self-contained GLB, or use a GLTF " +
            "with embedded data resources."
          );
        }

        sourceData = text;
      }

      const loader = new GLTFLoader();

      // Parse locally. No model is uploaded to a server.
      const importedScene =
        await new Promise<THREE.Object3D>(
          (resolve, reject) => {
            loader.parse(
              sourceData,
              "",
              (gltf) => {
                const root =
                  gltf.scene ?? gltf.scenes[0];

                if (!root) {
                  reject(
                    new Error(
                      "The imported file does not contain a 3D scene."
                    )
                  );

                  return;
                }

                resolve(root);
              },
              (error) => {
                reject(
                  error instanceof Error
                    ? error
                    : new Error(String(error))
                );
              }
            );
          }
        );

      const modelObject = createSpatialModelObject(
        file.name,
        importedScene,
        sceneObjectsRef.current.length
      );

      const next = [
        ...sceneObjectsRef.current,
        modelObject,
      ];

      // Update runtime references and UI.
      sceneObjectsRef.current = next;
      setSceneObjects(next);

      selectedSceneObjectIdRef.current =
        modelObject.id;

      setSelectedSceneObjectId(modelObject.id);

      setModelImportMessage(
        `${file.name} imported successfully. ` +
        "Largest dimension normalized to 20 cm at scale 1."
      );

      setInteractionMessage(
        `${modelObject.name} is ready. Select it or use pinch-to-grab.`
      );

    } catch (cause) {
      const message =
        cause instanceof Error
          ? cause.message
          : String(cause);

      setModelImportMessage(
        `Import failed: ${message}`
      );

      console.error("SpatialSketch model import:", cause);

    } finally {
      setModelImportBusy(false);

      // Reset so the same file can be selected again.
      input.value = "";
    }
  };



  const addSceneObject = (
    type: SpatialPrimitiveType
  ) => {
    const object = createSpatialSceneObject(
      type,
      sceneObjectsRef.current.length
    );

    const next = [
      ...sceneObjectsRef.current,
      object,
    ];

    sceneObjectsRef.current = next;
    setSceneObjects(next);

    selectedSceneObjectIdRef.current = object.id;
    setSelectedSceneObjectId(object.id);
  };

  const duplicateSceneObject = () => {
    const selected = sceneObjectsRef.current.find(
      (object) =>
        object.id === selectedSceneObjectIdRef.current
    );

    if (!selected) return;

    const duplicate: SpatialSceneObject = {
      ...selected,

      id: createSpatialObjectId(),

      name: `${selected.name} Copy`,

      position: {
        x: selected.position.x + 0.10,
        y: selected.position.y,
        z: selected.position.z,
      },

      rotation: { ...selected.rotation },
    };

    const next = [
      ...sceneObjectsRef.current,
      duplicate,
    ];

    sceneObjectsRef.current = next;
    setSceneObjects(next);

    selectedSceneObjectIdRef.current = duplicate.id;
    setSelectedSceneObjectId(duplicate.id);
  };

  const deleteSelectedSceneObject = () => {
    const selectedId = selectedSceneObjectIdRef.current;

    if (!selectedId) return;

    const next = sceneObjectsRef.current.filter(
      (object) => object.id !== selectedId
    );

    sceneObjectsRef.current = next;
    setSceneObjects(next);

    const nextSelectedId = next[0]?.id ?? null;

    selectedSceneObjectIdRef.current = nextSelectedId;
    setSelectedSceneObjectId(nextSelectedId);
  };

  const clearSceneObjects = () => {
    sceneObjectsRef.current = [];
    setSceneObjects([]);

    selectedSceneObjectIdRef.current = null;
    setSelectedSceneObjectId(null);
    hoveredObjectIdsByHandRef.current = [null, null];
    setHoveredObjectIdsByHand([null, null]);

    setGrabFeedback(null);

    objectGestureRefs.current = [
      createObjectGestureState(),
      createObjectGestureState(),
    ];

    setInteractionMessage("Scene cleared. Create a new object to begin.");
  };





  return (
    <main
      className="app spatial-app-shell"
      style={{
        width: "100vw",
        maxWidth: "none",
        height: "100dvh",
        minHeight: "100vh",
        margin: 0,
        padding: 0,
        display: "flex",
        flexDirection: "column",
        overflow: "hidden",
        position: "relative",
        background: "#070c14",
        color: "#e8f2ff",
        boxSizing: "border-box",
      }}
    >
      {/* Minimal studio bar: camera remains the main workspace. */}
      <header
        style={{
          height: 64,
          minHeight: 64,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          padding: "0 18px",
          background: "#0b1220",
          borderBottom: "1px solid #1d2a3d",
          zIndex: 120,
          boxSizing: "border-box",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 11, minWidth: 0 }}>
          <div
            style={{
              width: 38,
              height: 38,
              display: "grid",
              placeItems: "center",
              borderRadius: 10,
              background: "#12304a",
              color: "#7dd3fc",
              fontSize: 22,
              fontWeight: 850,
              flexShrink: 0,
            }}
          >
            S
          </div>
          <div style={{ minWidth: 0 }}>
            <div style={{ fontSize: 17, fontWeight: 800, lineHeight: 1.2 }}>
              SpatialSketch
            </div>
            <div style={{ color: "#8295ad", fontSize: 11, marginTop: 3 }}>
              3D interaction studio
            </div>
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
          <span
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 7,
              color: status === "running" ? "#86efac" : "#91a1b6",
              fontSize: 10,
              letterSpacing: 0.8,
              marginRight: 5,
            }}
          >
            <span
              style={{
                width: 7,
                height: 7,
                borderRadius: "50%",
                background: status === "running" ? "#22c55e" : "#64748b",
                boxShadow: status === "running" ? "0 0 10px #22c55e88" : "none",
              }}
            />
            {status === "running" ? "CAMERA ACTIVE" : status === "starting" ? "CONNECTING" : "CAMERA OFFLINE"}
          </span>

          <button
            type="button"
            className="secondary-button"
            aria-pressed={showSecondaryWindow}
            onClick={() => setShowSecondaryWindow((value) => !value)}
            style={{ padding: "8px 10px", fontSize: 11, whiteSpace: "nowrap" }}
          >
            {showSecondaryWindow ? "Hide phone" : "Phone view"}
          </button>

          <button
            type="button"
            className="secondary-button"
            aria-pressed={showSpatialWindow}
            onClick={() => setShowSpatialWindow((value) => !value)}
            style={{ padding: "8px 10px", fontSize: 11, whiteSpace: "nowrap" }}
          >
            {showSpatialWindow ? "Hide 3D" : "3D workspace"}
          </button>

          <button
            type="button"
            aria-label={settingsOpen ? "Close settings" : "Open settings"}
            aria-expanded={settingsOpen}
            onClick={() => setSettingsOpen((value) => !value)}
            style={{
              width: 36,
              height: 36,
              border: "1px solid #34465e",
              borderRadius: 9,
              background: settingsOpen ? "#16415c" : "#172438",
              color: "#dbeafe",
              cursor: "pointer",
              fontSize: 19,
              lineHeight: 1,
            }}
          >
            ⋯
          </button>
        </div>
      </header>

      {/* Main camera workspace fills the entire remaining viewport. */}
      <section
        onClick={() => {
          if (settingsOpen) setSettingsOpen(false);
        }}
        style={{
          position: "relative",
          flex: "1 1 auto",
          minWidth: 0,
          minHeight: 0,
          overflow: "hidden",
          background: "#03070d",
        }}
      >
        <section
          className="camera-panel primary-camera-panel"
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            flexDirection: "column",
            minWidth: 0,
            minHeight: 0,
            padding: 0,
            border: 0,
            borderRadius: 0,
            background: "#03070d",
            overflow: "hidden",
          }}
        >
          <div
            onClick={(event) => event.stopPropagation()}
            style={{
              position: "absolute",
              top: 14,
              left: 16,
              right: 16,
              zIndex: 5,
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              pointerEvents: "none",
            }}
          >
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 10,
                padding: "8px 11px",
                borderRadius: 10,
                background: "rgba(5, 12, 22, 0.72)",
                border: "1px solid rgba(100, 130, 160, 0.24)",
                backdropFilter: "blur(10px)",
              }}
            >
              <span className="eyebrow">CAM 01</span>
              <strong style={{ fontSize: 12 }}>Laptop camera</strong>
              <span style={{ color: "#8ea2bb", fontSize: 10 }}>
                {cameraImageWidth} × {Math.round(cameraImageWidth / cameraAspectRatio)}
              </span>
            </div>

            <div
              style={{ display: "flex", alignItems: "center", gap: 8, pointerEvents: "auto" }}
            >
              <span className={`detection-pill ${status === "running" ? "active" : ""}`}>
                {status === "running" ? (debug.detected ? "HAND DETECTED" : "TRACKING") : status === "starting" ? "CONNECTING" : status === "error" ? "ERROR" : "OFFLINE"}
              </span>

              {!grabbedObjectInfo &&
                hoveredSceneObjects.map((object, index) =>
                  object ? (
                    <div
                      key={`hand-range-${index}`}
                      role="status"
                      style={{
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 7,
                        padding: "9px 12px",
                        borderRadius: 9,
                        background: "rgba(54, 83, 20, 0.94)",
                        border: "1px solid #a3e635",
                        color: "#d9f99d",
                        fontSize: 10,
                        fontWeight: 850,
                        whiteSpace: "nowrap",
                      }}
                    >
                      <span
                        style={{
                          width: 8,
                          height: 8,
                          borderRadius: "50%",
                          background: "#a3e635",
                        }}
                      />
                      HAND {index + 1} · IN RANGE · {object.name}
                    </div>
                  ) : null
                )}


              {grabbedObjectInfo && (
                <div
                  role="status"
                  aria-live="polite"
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 8,
                    padding: "9px 13px",
                    borderRadius: 9,
                    background: "rgba(20, 83, 45, 0.92)",
                    border: "1px solid #22c55e",
                    color: "#bbf7d0",
                    fontSize: 11,
                    fontWeight: 800,
                    boxShadow: "0 0 18px rgba(34,197,94,0.18)",
                    maxWidth: 260,
                  }}
                >
                  <span
                    style={{
                      width: 8,
                      height: 8,
                      borderRadius: "50%",
                      background: "#4ade80",
                      boxShadow: "0 0 10px #4ade80",
                      flexShrink: 0,
                    }}
                  />

                  <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                    GRABBED · {grabbedObjectInfo.objectName}
                  </span>

                  <span style={{ fontSize: 9, whiteSpace: "nowrap" }}>
                    {grabbedObjectInfo.mode === "two-hand"
                      ? "2 HANDS"
                      : "1 HAND"}
                  </span>
                </div>
              )}

              <button
                type="button"
                className="primary-button"
                onClick={(event) => {
                  event.stopPropagation();
                  void startCamera();
                }}
                disabled={status === "starting" || status === "running"}
                style={{ padding: "9px 13px" }}
              >
                {status === "starting" ? "Connecting..." : "Start camera"}
              </button>
              <button
                type="button"
                className="secondary-button"
                onClick={(event) => {
                  event.stopPropagation();
                  stopCamera();
                }}
                disabled={status !== "running" && status !== "starting"}
                style={{ padding: "9px 13px" }}
              >
                Stop
              </button>
            </div>
          </div>

          <div
            className="camera-stage"
            onClick={() => {
              if (settingsOpen) setSettingsOpen(false);
            }}
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              minHeight: 0,
              aspectRatio: "auto",
              border: 0,
              borderRadius: 0,
              background: "#03070d",
              overflow: "hidden",
            }}
          >

            {/* Layer 1: Original camera image */}
            <video
              ref={videoRef}
              autoPlay
              muted
              playsInline
              className="camera-video"
              style={{
                position: "absolute",
                inset: 0,
                display: "block",
                width: "100%",
                height: "100%",
                objectFit: "contain",
                opacity: 1,
                visibility: "visible",
                zIndex: 0,
                background: "transparent",
                backfaceVisibility: "hidden",
              }}
            />

            {/* Layer 2: Transparent hand landmark overlay */}
            <canvas
              ref={landmarkCanvasRef}
              className="landmark-canvas"
              style={{
                position: "absolute",
                inset: 0,
                display: "block",
                width: "100%",
                height: "100%",
                objectFit: "contain",
                background: "transparent",
                opacity: 1,
                zIndex: 3,
                pointerEvents: "none",
              }}
            />


            {/* Layer 3: Live camera-registered 3D scene */}
            <SpatialAROverlay
              point={activeSpatialPoint}
              enabled={status === "running"}
              imageWidth={cameraImageWidth}
              imageHeight={Math.max(
                1,
                Math.round(cameraImageWidth / cameraAspectRatio)
              )}
              focalLengthPx={calibratedFocalLengthPx}
              cameraMatrix={stereoCalibration?.camera1.matrix ?? null}
              calibrationImageWidth={
                stereoCalibration?.imageWidth ?? cameraImageWidth
              }
              calibrationImageHeight={
                stereoCalibration?.imageHeight ??
                Math.round(cameraImageWidth / cameraAspectRatio)
              }
              objects={sceneObjects}
              selectedObjectId={selectedSceneObject?.id ?? null}

              hoveredObjectIds={hoveredObjectIds}
              grabbedObjectId={grabbedObjectInfo?.objectId ?? null}
            />
            {status !== "running" && (
              <div className="camera-placeholder" style={{ background: "#050a12" }}>
                <div className="camera-placeholder-icon">◎</div>
                <strong>
                  {status === "starting" ? "Initializing laptop camera..." : "Camera is offline"}
                </strong>
                <span>
                  {status === "idle" ? "Select your laptop camera in Settings, then start tracking." : error}
                </span>
                {status === "idle" && (
                  <button
                    type="button"
                    className="primary-button"
                    onClick={(event) => {
                      event.stopPropagation();
                      void startCamera();
                    }}
                  >
                    Start camera
                  </button>
                )}
              </div>
            )}
          </div>
          {status === "error" && (
            <p className="error-message" style={{ position: "absolute", left: 18, bottom: 10, zIndex: 6 }}>
              {error}
            </p>
          )}
        </section>

        {/* Optional Camera 2 preview. Its stream and inference keep running when hidden. */}
        <FloatingWindow
          title="Phone camera · Moto G62"
          visible={showSecondaryWindow}
          onClose={() => setShowSecondaryWindow(false)}
          defaultWidth={410}
          defaultHeight={310}
          placement="top-right"
          className="phone-floating-window"
        >
          <div style={{ display: "flex", flexDirection: "column", width: "100%", height: "100%", minHeight: 0, padding: 8, gap: 7, boxSizing: "border-box" }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexShrink: 0 }}>
              <span style={{ color: "#9bb0c8", fontSize: 10 }}>
                {secondaryMetrics.width > 0 ? `${secondaryMetrics.width} × ${secondaryMetrics.height}` : "640 × 480"}
                {` · ${secondaryMetrics.inferenceFps.toFixed(1)} FPS`}
              </span>
              <span className={`detection-pill ${secondaryStatus === "running" ? "active" : ""}`}>
                {secondaryStatus === "running" ? (secondaryHandDetected ? "HAND DETECTED" : "TRACKING") : secondaryStatus === "starting" ? "CONNECTING" : "OFFLINE"}
              </span>
            </div>
            <div
              className="secondary-camera-stage"
              style={{
                position: "relative",
                flex: "1 1 auto",
                width: "100%",
                height: "100%",
                minHeight: 0,
                aspectRatio: "auto",
                overflow: "hidden",
                border: "1px solid #2b4058",
                borderRadius: 8,
                background: "#050a12",
              }}
            >

              {/* Original Motorola camera image */}
              <video
                ref={secondaryVideoRef}
                autoPlay
                muted
                playsInline
                className="secondary-camera-video"
                style={{
                  position: "absolute",
                  inset: 0,
                  display: "block",
                  width: "100%",
                  height: "100%",
                  objectFit: "contain",
                  opacity: 1,
                  visibility: "visible",
                  zIndex: 0,
                  background: "transparent",
                  backfaceVisibility: "hidden",
                  transform: secondaryPreviewMirrored
                    ? "scaleX(-1)"
                    : "none",
                }}
              />

              {/* Transparent Motorola hand tracking */}
              <canvas
                ref={secondaryLandmarkCanvasRef}
                className="secondary-landmark-canvas"
                style={{
                  position: "absolute",
                  inset: 0,
                  display: "block",
                  width: "100%",
                  height: "100%",
                  background: "transparent",
                  opacity: 1,
                  zIndex: 1,
                  pointerEvents: "none",
                  transform: secondaryPreviewMirrored
                    ? "scaleX(-1)"
                    : "none",
                }}
              />

              {secondaryStatus !== "running" && (
                <div className="secondary-camera-placeholder" style={{ position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 8, color: "#b6c7dc", background: "#080f1b" }}>
                  <span style={{ fontSize: 28 }}>▣</span>
                  <strong style={{ fontSize: 12 }}>{secondaryStatus === "starting" ? "Connecting to Moto G62..." : "Phone camera offline"}</strong>
                  <span style={{ fontSize: 10, color: "#8799b0", textAlign: "center", padding: "0 16px" }}>
                    {secondaryError || "Start Camera 2 from Settings."}
                  </span>
                </div>
              )}
            </div>
          </div>
        </FloatingWindow>

        {/* Optional draggable 3D viewport. Hidden without unmounting, so its trail is retained. */}
        <FloatingWindow
          title="3D spatial workspace"
          visible={showSpatialWindow}
          onClose={() => setShowSpatialWindow(false)}
          defaultWidth={560}
          defaultHeight={500}
          placement="bottom-right"
          className="spatial-floating-window"
        >
          <div style={{ display: "flex", width: "100%", height: "100%", minWidth: 0, minHeight: 0, overflow: "auto" }}>
            <SpatialPreview
              key={spatialInputMode}
              point={activeSpatialPoint}
              sourceLabel={spatialSourceLabel}
              workspaceDepthCm={validBackgroundDistance ?? 270}
              horizontalFovDeg={horizontalFovDeg}
              focalLengthPx={calibratedFocalLengthPx}
              imageWidth={cameraImageWidth}
              imageAspectRatio={cameraAspectRatio}
              sceneObjects={sceneObjects}
              selectedObjectId={selectedSceneObject?.id ?? null}
              hoveredObjectIds={hoveredObjectIds}
              grabbedObjectId={grabbedObjectInfo?.objectId ?? null}
              handPoints={spatialHandPositions}
            />
          </div>
        </FloatingWindow>

        {/* Settings drawer: all calibration and diagnostics stay here, hidden by default. */}
        {settingsOpen && (
          <div
            onClick={() => setSettingsOpen(false)}
            style={{
              position: "absolute",
              inset: 0,
              zIndex: 90,
              background: "rgba(2, 6, 12, 0.34)",
              backdropFilter: "blur(2px)",
            }}
          />
        )}

        <aside
          aria-hidden={!settingsOpen}
          onClick={(event) => event.stopPropagation()}
          style={{
            position: "absolute",
            top: 0,
            right: 0,
            bottom: 0,
            width: "min(480px, 94vw)",
            zIndex: 100,
            display: "flex",
            flexDirection: "column",
            minHeight: 0,
            background: "#0c1422",
            borderLeft: "1px solid #2a3b52",
            boxShadow: settingsOpen ? "-20px 0 55px rgba(0,0,0,0.38)" : "none",
            transform: settingsOpen ? "translateX(0)" : "translateX(102%)",
            transition: "transform 220ms ease",
            pointerEvents: settingsOpen ? "auto" : "none",
            boxSizing: "border-box",
          }}
        >
          <div style={{ height: 54, minHeight: 54, display: "flex", alignItems: "center", justifyContent: "space-between", padding: "0 16px", borderBottom: "1px solid #26364b", background: "#101c2c" }}>
            <div>
              <div style={{ fontSize: 13, fontWeight: 800 }}>Studio Settings</div>
              <div style={{ color: "#8498b2", fontSize: 10, marginTop: 3 }}>Cameras · Calibration · Tracking</div>
            </div>
            <button
              type="button"
              className="secondary-button"
              onClick={() => setSettingsOpen(false)}
              style={{ padding: "7px 10px" }}
            >
              Close
            </button>
          </div>
          <div
            className="studio-settings-column"
            style={{
              flex: "1 1 auto",
              height: "auto",
              minHeight: 0,
              overflowY: "auto",
              overflowX: "hidden",
              padding: 12,
              boxSizing: "border-box",
            }}
          >

            {/* =====================================================
    STAGE 3B: 3D SCENE MANAGER
   ===================================================== */}

            <section
              className="scene-manager-panel"
              style={{
                padding: 14,
                marginBottom: 14,
                background: "#101827",
                border: "1px solid #293a50",
                borderRadius: 12,
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 10,
                  marginBottom: 13,
                }}
              >
                <div>
                  <span className="eyebrow">
                    STAGE 03B / OBJECT CREATION
                  </span>

                  <h3 style={{ margin: "5px 0", fontSize: 16 }}>
                    3D Scene Manager
                  </h3>

                  <p
                    style={{
                      color: "#91a1b6",
                      fontSize: 10,
                      lineHeight: 1.5,
                      margin: 0,
                    }}
                  >
                    Create and manipulate objects in your live camera space.
                  </p>
                </div>

                <span className="detection-pill active">
                  {sceneObjects.length} OBJECTS
                </span>
              </div>

              {/* Primitive creation */}
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
                  gap: 7,
                }}
              >
                {(
                  [
                    ["cube", "Cube", "⬡"],
                    ["sphere", "Sphere", "●"],
                    ["cylinder", "Cylinder", "▤"],
                    ["cone", "Cone", "△"],
                    ["torus", "Torus", "◎"],
                  ] as const
                ).map(([type, label, icon]) => (
                  <button
                    key={type}
                    type="button"
                    onClick={() => addSceneObject(type)}
                    className="secondary-button"
                    style={{
                      minWidth: 0,
                      padding: "11px 7px",
                      display: "flex",
                      flexDirection: "column",
                      alignItems: "center",
                      gap: 5,
                      fontSize: 10,
                    }}
                  >
                    <span style={{ fontSize: 19 }}>{icon}</span>
                    {label}
                  </button>
                ))}
              </div>


              {/* Local GLB / GLTF model import */}
              <input
                ref={modelFileInputRef}
                type="file"
                accept=".glb,.gltf,model/gltf-binary,model/gltf+json"
                hidden
                onChange={(event) => void handleModelImport(event)}
              />

              <button
                type="button"
                className="primary-button"
                disabled={modelImportBusy}
                onClick={() => modelFileInputRef.current?.click()}
                style={{
                  width: "100%",
                  marginTop: 12,
                  padding: 12,
                  fontSize: 11,
                  opacity: modelImportBusy ? 0.6 : 1,
                }}
              >
                {modelImportBusy
                  ? "Importing 3D model..."
                  : "＋ Import GLB / GLTF Model"}
              </button>

              <p
                role="status"
                aria-live="polite"
                style={{
                  margin: "7px 0 0",
                  color: "#91a1b6",
                  fontSize: 10,
                  lineHeight: 1.6,
                  overflowWrap: "anywhere",
                }}
              >
                {modelImportMessage}
              </p>

              <small
                style={{
                  display: "block",
                  marginTop: 5,
                  color: "#71849c",
                  fontSize: 9,
                }}
              >
                GLB recommended. Self-contained GLTF supported.
                Imported models are normalized to 20 cm at scale 1.
              </small>


              {/* Object list */}
              <div style={{ marginTop: 17 }}>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    marginBottom: 9,
                  }}
                >
                  <strong style={{ fontSize: 11 }}>
                    Scene Objects
                  </strong>

                  <button
                    type="button"
                    className="secondary-button"
                    onClick={clearSceneObjects}
                    disabled={sceneObjects.length === 0}
                    style={{ padding: "6px 9px", fontSize: 9 }}
                  >
                    Clear scene
                  </button>
                </div>

                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    maxHeight: 190,
                    overflowY: "auto",
                  }}
                >
                  {sceneObjects.map((object) => {
                    const selected =
                      object.id === selectedSceneObject?.id;

                    return (
                      <div
                        key={object.id}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 7,
                          padding: 7,
                          borderRadius: 8,
                          background: selected
                            ? "#19344b"
                            : "#151f30",
                          border: `1px solid ${selected ? "#38bdf8" : "#293a50"
                            }`,
                        }}
                      >
                        <button
                          type="button"
                          onClick={() => {
                            selectedSceneObjectIdRef.current = object.id;
                            setSelectedSceneObjectId(object.id);
                          }}
                          style={{
                            flex: 1,
                            minWidth: 0,
                            display: "flex",
                            alignItems: "center",
                            gap: 9,
                            border: 0,
                            background: "transparent",
                            color: "#e2e8f0",
                            textAlign: "left",
                            cursor: "pointer",
                            padding: 3,
                          }}
                        >
                          <span
                            style={{
                              width: 10,
                              height: 10,
                              flexShrink: 0,
                              borderRadius: 3,
                              background: object.color,
                            }}
                          />

                          <span
                            style={{
                              display: "flex",
                              flexDirection: "column",
                              gap: 3,
                              minWidth: 0,
                            }}
                          >
                            <strong style={{ fontSize: 11 }}>
                              {object.name}
                            </strong>

                            <small style={{ color: "#91a1b6", fontSize: 9 }}>
                              {object.type === "model"
                                ? `MODEL · ${object.modelFileName ?? "Imported asset"} · Z ${(object.position.z * 100).toFixed(0)} cm`
                                : `${object.type.toUpperCase()} · Z ${(object.position.z * 100).toFixed(0)} cm`}
                            </small>
                          </span>
                        </button>

                        <button
                          type="button"
                          aria-label={
                            object.visible
                              ? `Hide ${object.name}`
                              : `Show ${object.name}`
                          }
                          title={
                            object.visible ? "Hide object" : "Show object"
                          }
                          onClick={() =>
                            updateSceneObject(object.id, {
                              visible: !object.visible,
                            })
                          }
                          style={{
                            width: 30,
                            height: 30,
                            flexShrink: 0,
                            border: "1px solid #35455c",
                            borderRadius: 7,
                            background: "#0b1220",
                            color: object.visible ? "#7dd3fc" : "#64748b",
                            cursor: "pointer",
                          }}
                        >
                          {object.visible ? "◉" : "○"}
                        </button>
                      </div>
                    );
                  })}

                  {sceneObjects.length === 0 && (
                    <p
                      style={{
                        padding: 13,
                        color: "#8495ab",
                        background: "#151f30",
                        borderRadius: 8,
                        textAlign: "center",
                        fontSize: 10,
                      }}
                    >
                      Your scene is empty. Create a primitive to begin.
                    </p>
                  )}
                </div>
              </div>

              {/* Selected object properties */}
              {selectedSceneObject && (
                <div style={{ marginTop: 17 }}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                      marginBottom: 10,
                    }}
                  >
                    <strong style={{ fontSize: 12 }}>
                      Object Properties
                    </strong>

                    <span
                      style={{
                        color: "#7dd3fc",
                        fontSize: 9,
                        textTransform: "uppercase",
                      }}
                    >
                      {selectedSceneObject.type}
                    </span>
                  </div>

                  {/* Position */}
                  <div style={{ marginBottom: 13 }}>
                    <span className="eyebrow">POSITION · METRES</span>

                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
                        gap: 8,
                        marginTop: 7,
                      }}
                    >
                      {(["x", "y", "z"] as const).map((axis) => (
                        <label
                          key={axis}
                          style={{
                            display: "flex",
                            flexDirection: "column",
                            gap: 5,
                            color: "#aabbd0",
                            fontSize: 10,
                          }}
                        >
                          {axis.toUpperCase()}

                          <input
                            type="number"
                            step="0.01"
                            min={axis === "z" ? 0.05 : -3}
                            max={3}
                            value={selectedSceneObject.position[axis]}
                            onChange={(event) => {
                              const value = Number(event.target.value);

                              if (!Number.isFinite(value)) return;

                              updateSceneObject(
                                selectedSceneObject.id,
                                {
                                  position: {
                                    ...selectedSceneObject.position,
                                    [axis]: value,
                                  },
                                }
                              );
                            }}
                          />
                        </label>
                      ))}
                    </div>
                  </div>


                  {/* Dedicated camera-relative depth placement */}
                  <div
                    style={{
                      marginTop: 13,
                      padding: 12,
                      background: "#151f30",
                      border: "1px solid #293a50",
                      borderRadius: 9,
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
                        Distance from camera
                      </strong>

                      <strong
                        style={{
                          color: "#7dd3fc",
                          fontSize: 14,
                          fontVariantNumeric: "tabular-nums",
                        }}
                      >
                        {(selectedSceneObject.position.z * 100).toFixed(0)} cm
                      </strong>
                    </div>

                    <input
                      type="range"
                      min={15}
                      max={300}
                      step={1}
                      value={Math.max(
                        15,
                        Math.min(
                          300,
                          selectedSceneObject.position.z * 100
                        )
                      )}
                      onChange={(event) => {
                        const depthCm = Number(event.target.value);

                        updateSceneObject(
                          selectedSceneObject.id,
                          {
                            position: {
                              ...selectedSceneObject.position,
                              z: depthCm / 100,
                            },
                          }
                        );
                      }}
                      style={{
                        width: "100%",
                        marginTop: 13,
                        accentColor: "#0ea5e9",
                        cursor: "pointer",
                      }}
                    />

                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        color: "#71849c",
                        fontSize: 9,
                      }}
                    >
                      <span>15 cm · Near</span>
                      <span>300 cm · Far</span>
                    </div>

                    <button
                      type="button"
                      className="secondary-button"
                      disabled={!spatialPoint}
                      onClick={() => {
                        if (!spatialPoint) {
                          setInteractionMessage(
                            "Show your hand to measure its current depth."
                          );
                          return;
                        }

                        updateSceneObject(
                          selectedSceneObject.id,
                          {
                            position: {
                              ...selectedSceneObject.position,
                              z: spatialPoint.z,
                            },
                          }
                        );

                        setInteractionMessage(
                          `Object depth matched to the tracked hand: ${(spatialPoint.z * 100).toFixed(1)} cm.`
                        );
                      }}
                      style={{
                        width: "100%",
                        marginTop: 12,
                        padding: 9,
                        fontSize: 10,
                      }}
                    >
                      Match current hand depth
                    </button>

                    <p
                      style={{
                        color: "#91a1b6",
                        fontSize: 9,
                        lineHeight: 1.6,
                        margin: "9px 0 0",
                      }}
                    >
                      Z represents the object's centre distance from Camera 1.
                      The hand-depth measurement is approximate and should not
                      be treated as a direct measurement of a physical surface.
                    </p>
                  </div>


                  {/* Rotation */}
                  <div style={{ marginBottom: 13 }}>
                    <span className="eyebrow">ROTATION · DEGREES</span>

                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
                        gap: 8,
                        marginTop: 7,
                      }}
                    >
                      {(["x", "y", "z"] as const).map((axis) => (
                        <label
                          key={axis}
                          style={{
                            display: "flex",
                            flexDirection: "column",
                            gap: 5,
                            color: "#aabbd0",
                            fontSize: 10,
                          }}
                        >
                          {axis.toUpperCase()}

                          <input
                            type="number"
                            min={-360}
                            max={360}
                            step="5"
                            value={selectedSceneObject.rotation[axis]}
                            onChange={(event) => {
                              const value = Number(event.target.value);

                              if (!Number.isFinite(value)) return;

                              updateSceneObject(
                                selectedSceneObject.id,
                                {
                                  rotation: {
                                    ...selectedSceneObject.rotation,
                                    [axis]: value,
                                  },
                                }
                              );
                            }}
                          />
                        </label>
                      ))}
                    </div>
                  </div>


                  {/* Model and primitive properties */}
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns:
                        selectedSceneObject.type === "model"
                          ? "1fr"
                          : "1fr 1fr",
                      gap: 12,
                    }}
                  >
                    <label
                      style={{
                        display: "flex",
                        flexDirection: "column",
                        gap: 7,
                        fontSize: 10,
                        color: "#aabbd0",
                      }}
                    >
                      Uniform Scale

                      <input
                        type="number"
                        min="0.1"
                        max="5"
                        step="0.1"
                        value={selectedSceneObject.scale}
                        onChange={(event) => {
                          const value = Number(event.target.value);

                          if (
                            !Number.isFinite(value) ||
                            value <= 0
                          ) {
                            return;
                          }

                          updateSceneObject(
                            selectedSceneObject.id,
                            { scale: Math.min(5, value) }
                          );
                        }}
                      />

                      {selectedSceneObject.type === "model" && (
                        <small style={{ color: "#71849c", lineHeight: 1.5 }}>
                          Scale 1 represents a 20 cm maximum model dimension.
                        </small>
                      )}
                    </label>

                    {selectedSceneObject.type !== "model" && (
                      <label
                        style={{
                          display: "flex",
                          flexDirection: "column",
                          gap: 7,
                          fontSize: 10,
                          color: "#aabbd0",
                        }}
                      >
                        Object Color

                        <input
                          type="color"
                          value={selectedSceneObject.color}
                          onChange={(event) =>
                            updateSceneObject(
                              selectedSceneObject.id,
                              { color: event.target.value }
                            )
                          }
                          style={{
                            width: "100%",
                            height: 34,
                            padding: 3,
                            cursor: "pointer",
                          }}
                        />
                      </label>
                    )}
                  </div>


                  {/* Object actions */}
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "1fr 1fr",
                      gap: 8,
                      marginTop: 15,
                    }}
                  >
                    <button
                      type="button"
                      className="secondary-button"
                      onClick={duplicateSceneObject}
                    >
                      Duplicate object
                    </button>

                    <button
                      type="button"
                      className="secondary-button"
                      onClick={deleteSelectedSceneObject}
                      style={{
                        color: "#fca5a5",
                        borderColor: "#7f3434",
                      }}
                    >
                      Delete object
                    </button>
                  </div>
                </div>
              )}

              {/* Gesture interaction status */}
              <div
                style={{
                  marginTop: 13,
                  padding: 10,
                  borderRadius: 8,
                  background: "#151f30",
                  color: "#9bb0c8",
                  fontSize: 10,
                  lineHeight: 1.6,
                }}
              >
                <strong style={{ color: "#7dd3fc" }}>
                  Gesture interaction
                </strong>

                <p style={{ margin: "5px 0 0" }}>
                  {interactionMessage}
                </p>


                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 7,
                    marginTop: 9,
                  }}
                >
                  <label
                    htmlFor="gesture-depth-mode"
                    style={{
                      color: "#aabbd0",
                      fontSize: 10,
                    }}
                  >
                    Z-axis movement during dragging
                  </label>

                  <select
                    id="gesture-depth-mode"
                    value={gestureDepthMode}
                    onChange={(event) => {
                      const mode = event.target.value as "locked" | "tracked";

                      setGestureDepthMode(mode);

                      objectGestureRefs.current = [
                        createObjectGestureState(),
                        createObjectGestureState(),
                      ];

                      setInteractionMessage(
                        mode === "locked"
                          ? "Depth locked. Objects move on their existing Z plane."
                          : "Hand depth enabled. Object Z follows monocular estimation."
                      );
                    }}
                    style={{
                      width: "100%",
                      padding: 9,
                      color: "#e2e8f0",
                      background: "#0b1220",
                      border: "1px solid #35455c",
                      borderRadius: 7,
                      fontSize: 10,
                    }}
                  >
                    <option value="locked">
                      Lock depth · Recommended
                    </option>

                    <option value="tracked">
                      Follow estimated hand depth
                    </option>
                  </select>

                  <small style={{ color: "#91a1b6", fontSize: 9, lineHeight: 1.6 }}>
                    Locked mode moves objects horizontally and vertically
                    while preserving their Z position. Tracked mode also
                    follows the approximate monocular hand-depth estimate.
                  </small>
                </div>


                {/* Two-hand manipulation instructions */}
                <div
                  style={{
                    marginTop: 12,
                    padding: 12,
                    background: "#13243a",
                    border: "1px solid #28506b",
                    borderRadius: 9,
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
                    <strong
                      style={{
                        fontSize: 11,
                        color: "#7dd3fc",
                      }}
                    >
                      Two-Hand Transform
                    </strong>

                    <span
                      className={`detection-pill ${twoHandActive ? "active" : ""
                        }`}
                    >
                      {twoHandActive
                        ? "ACTIVE"
                        : "READY"}
                    </span>
                  </div>

                  <p
                    style={{
                      color: "#e2e8f0",
                      fontSize: 10,
                      lineHeight: 1.6,
                      margin: "9px 0 5px",
                    }}
                  >
                    {twoHandStatus}
                  </p>

                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "1fr 1fr",
                      gap: 7,
                      marginTop: 9,
                    }}
                  >
                    {[
                      ["↻", "Rotate hand line", "Z axis"],
                      ["↔", "Tilt palms left/right", "Y axis"],
                      ["↕", "Tilt palms forward/back", "X axis"],
                      ["◎", "Move both hands", "Translate / scale"],
                    ].map(([symbol, label, description]) => (
                      <div
                        key={label}
                        style={{
                          padding: 9,
                          background: "#101827",
                          border: "1px solid #293a50",
                          borderRadius: 7,
                        }}
                      >
                        <strong
                          style={{
                            display: "block",
                            color: "#7dd3fc",
                            fontSize: 16,
                          }}
                        >
                          {symbol}
                        </strong>

                        <span
                          style={{
                            display: "block",
                            marginTop: 4,
                            fontSize: 10,
                            color: "#e2e8f0",
                          }}
                        >
                          {label}
                        </span>

                        <small
                          style={{
                            display: "block",
                            marginTop: 3,
                            fontSize: 9,
                            color: "#8498b2",
                          }}
                        >
                          {description}
                        </small>
                      </div>
                    ))}
                  </div>

                  <small
                    style={{
                      display: "block",
                      color: "#91a1b6",
                      fontSize: 9,
                      lineHeight: 1.6,
                      marginTop: 10,
                    }}
                  >
                    Select an object in the Scene Manager before starting.
                    Two-hand translation preserves its original Z depth.
                    Z rotation follows the image-plane hand angle.
                    X/Y rotations use the estimated 3D direction between both hands.
                    These estimates are less reliable than manual axis controls.
                  </small>
                </div>


              </div>

            </section>

            <section className="dual-camera-panel">
              <div className="dual-camera-heading">
                <div>
                  <span className="eyebrow">
                    STAGE 02A / DUAL CAMERA INPUT
                  </span>

                  <h3>Camera Configuration</h3>

                  <p>
                    Select your laptop webcam and Motorola DroidCam
                    stream independently.
                  </p>
                </div>

                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => void refreshCameraDevices()}
                >
                  Refresh devices
                </button>
              </div>

              <div className="camera-device-grid">

                {/* Primary camera selection */}
                <div className="camera-device-card">
                  <div className="camera-device-title">
                    <strong>Camera 1 · Primary</strong>

                    <span className={`detection-pill ${status === "running" ? "active" : ""
                      }`}>
                      {status === "running" ? "ACTIVE" : "OFFLINE"}
                    </span>
                  </div>

                  <label htmlFor="primary-camera-select">
                    Laptop camera
                  </label>

                  <select
                    id="primary-camera-select"
                    value={primaryCameraId}
                    disabled={status === "running" || status === "starting"}
                    onChange={(event) =>
                      setPrimaryCameraId(event.target.value)
                    }
                  >
                    <option value="">Choose primary camera</option>

                    {cameraDevices.map((device, index) => (
                      <option
                        key={device.deviceId}
                        value={device.deviceId}
                      >
                        {device.label || `Camera ${index + 1}`}
                      </option>
                    ))}
                  </select>

                  <small>
                    Active source: {primaryCameraLabel || "Not started"}
                  </small>

                  <small>
                    Reported FPS: {primaryReportedFps !== null
                      ? primaryReportedFps.toFixed(1)
                      : "--"}
                  </small>

                  <small>
                    Select a different camera after stopping the primary stream.
                  </small>
                </div>

                {/* Secondary camera selection */}
                <div className="camera-device-card">
                  <div className="camera-device-title">
                    <strong>Camera 2 · Secondary</strong>

                    <span className={`detection-pill ${secondaryStatus === "running" ? "active" : ""
                      }`}>
                      {secondaryStatus === "running"
                        ? "ACTIVE"
                        : secondaryStatus === "starting"
                          ? "CONNECTING"
                          : "OFFLINE"}
                    </span>
                  </div>

                  <label htmlFor="secondary-camera-select">
                    Smartphone camera
                  </label>

                  <select
                    id="secondary-camera-select"
                    value={secondaryCameraId}
                    disabled={
                      secondaryStatus === "running" ||
                      secondaryStatus === "starting"
                    }
                    onChange={(event) =>
                      setSecondaryCameraId(event.target.value)
                    }
                  >
                    <option value="">Choose secondary camera</option>

                    {cameraDevices.map((device, index) => (
                      <option
                        key={device.deviceId}
                        value={device.deviceId}
                      >
                        {device.label || `Camera ${index + 1}`}
                      </option>
                    ))}
                  </select>

                  <label className="camera-mirror-toggle">
                    <input
                      type="checkbox"
                      checked={secondaryPreviewMirrored}
                      onChange={(event) =>
                        setSecondaryPreviewMirrored(event.target.checked)
                      }
                    />

                    Mirror phone preview horizontally
                  </label>

                  <small>
                    Display correction only. Does not modify raw stereo input frames.
                  </small>

                  <small>
                    Active source: {secondaryCameraLabel || "Not started"}
                  </small>

                  <div className="camera-device-controls">
                    <button
                      type="button"
                      className="primary-button"
                      onClick={() => void startSecondaryCamera()}
                      disabled={
                        secondaryStatus === "starting" ||
                        secondaryStatus === "running" ||
                        !secondaryCameraId ||
                        secondaryCameraId === primaryCameraId ||
                        secondaryCameraId === primaryActiveDeviceId
                      }
                    >
                      {secondaryStatus === "starting"
                        ? "Connecting..."
                        : "Start phone camera"}
                    </button>

                    <button
                      type="button"
                      className="secondary-button"
                      onClick={stopSecondaryCamera}
                      disabled={secondaryStatus !== "running"}
                    >
                      Stop
                    </button>
                  </div>
                </div>
              </div>

              {/* Secondary stream diagnostics */}
              <div className="secondary-metrics-grid">
                <Metric
                  label="Phone Resolution"
                  value={
                    secondaryMetrics.width > 0
                      ? `${secondaryMetrics.width} × ${secondaryMetrics.height}`
                      : "--"
                  }
                  description="Actual video dimensions"
                />

                <Metric
                  label="Reported FPS"
                  value={
                    secondaryMetrics.reportedFps !== null
                      ? secondaryMetrics.reportedFps.toFixed(1)
                      : "--"
                  }
                  description="Camera track setting"
                />

                <Metric
                  label="Observed FPS"
                  value={secondaryMetrics.observedFps.toFixed(1)}
                  description="Browser video frame updates"
                />

                <Metric
                  label="Frame Arrival Gap"
                  value={
                    secondaryMetrics.frameArrivalGapMs !== null
                      ? `${secondaryMetrics.frameArrivalGapMs.toFixed(1)} ms`
                      : "--"
                  }
                  description="Approximate browser update-time difference"
                />
                <Metric
                  label="Secondary Hand"
                  value={secondaryHandDetected ? "Detected" : "Not detected"}
                  description="MediaPipe detection on Camera 2"
                />

                <Metric
                  label="Secondary Inference FPS"
                  value={secondaryMetrics.inferenceFps.toFixed(1)}
                  description={`MediaPipe ${secondaryDelegate ?? "Not initialized"}`}
                />
              </div>

              <div className="technical-note">
                <strong>Synchronization status</strong>

                <p>
                  Both cameras are currently streamed independently.
                  Frame arrival timing is only a browser-side diagnostic;
                  it does not represent the actual difference between
                  camera exposure timestamps. Stereo synchronization
                  and triangulation will be implemented in the next stage.
                </p>
              </div>
            </section>


            <section className="calibration-panel stereo-calibration-panel">
              <div className="calibration-heading">
                <div>
                  <span className="eyebrow">STAGE 02C / STEREO CALIBRATION</span>

                  <h3>Capture Stereo Calibration Pairs</h3>

                  <p>
                    Capture the same stationary checkerboard position
                    through both cameras. Images are saved locally as
                    unmirrored PNG files.
                  </p>
                </div>

                <span className={`detection-pill ${stereoFolderName ? "active" : ""
                  }`}>
                  {stereoFolderName ? "FOLDER READY" : "NOT CONFIGURED"}
                </span>
              </div>

              <div className="stereo-board-settings">
                <div className="calibration-field">
                  <label htmlFor="board-columns">
                    Inner corner columns
                  </label>

                  <input
                    id="board-columns"
                    type="number"
                    min="3"
                    max="20"
                    value={stereoBoardColumns}
                    disabled={stereoPairCount > 0}
                    onChange={(event) =>
                      setStereoBoardColumns(
                        Math.max(3, Math.min(20, Number(event.target.value) || 9))
                      )
                    }
                  />
                </div>

                <div className="calibration-field">
                  <label htmlFor="board-rows">
                    Inner corner rows
                  </label>

                  <input
                    id="board-rows"
                    type="number"
                    min="3"
                    max="20"
                    value={stereoBoardRows}
                    disabled={stereoPairCount > 0}
                    onChange={(event) =>
                      setStereoBoardRows(
                        Math.max(3, Math.min(20, Number(event.target.value) || 6))
                      )
                    }
                  />
                </div>

                <div className="calibration-field">
                  <label htmlFor="board-square-size">
                    Square size (mm)
                  </label>

                  <input
                    id="board-square-size"
                    type="number"
                    min="5"
                    max="100"
                    step="0.5"
                    value={stereoSquareSizeMm}
                    disabled={stereoPairCount > 0}
                    onChange={(event) =>
                      setStereoSquareSizeMm(
                        Math.max(5, Math.min(100, Number(event.target.value) || 25))
                      )
                    }
                  />
                </div>
              </div>

              <div className="stereo-capture-actions">
                <button
                  type="button"
                  className="secondary-button"
                  onClick={downloadStereoCheckerboard}
                >
                  Download checkerboard
                </button>

                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => void selectStereoCaptureFolder()}
                >
                  Choose output folder
                </button>
              </div>

              <div className="stereo-pair-status">
                <div>
                  <span className="eyebrow">CAPTURED IMAGE PAIRS</span>
                  <strong className="metric-value">
                    {stereoPairCount}
                  </strong>
                  <small className="calibration-status-message">
                    Recommended: 15–25 diverse pairs
                  </small>
                </div>

                <button
                  type="button"
                  className="primary-button"
                  onClick={() => void captureStereoCalibrationPair()}
                  disabled={
                    stereoCaptureBusy ||
                    status !== "running" ||
                    secondaryStatus !== "running" ||
                    !stereoFolderName
                  }
                >
                  {stereoCaptureBusy
                    ? "Saving pair..."
                    : "Capture stereo pair"}
                </button>
              </div>

              <div className="technical-note">
                <strong>Capture instructions</strong>

                <p>
                  Hold the checkerboard stationary and make sure all
                  internal corners are clearly visible in both camera
                  feeds. Capture one pair, then move and rotate the
                  board before capturing another. Use different depths,
                  tilts and positions across the workspace.
                </p>
              </div>

              <p className="calibration-status-message">
                {stereoFolderName
                  ? `Saving to: ${stereoFolderName}`
                  : "Choose an empty output folder first."}
              </p>

              <p className="calibration-status-message">
                {stereoCaptureMessage}
              </p>
            </section>


            {/* STAGE 02D: LIVE STEREO RECONSTRUCTION */}

            <section className="stereo-runtime-panel">

              <div className="stereo-runtime-heading">
                <div>
                  <span className="eyebrow">
                    STAGE 02D / STEREO RECONSTRUCTION
                  </span>

                  <h3>3D Spatial Input</h3>

                  <p>
                    Choose between your existing monocular tracking
                    and calibrated dual-camera reconstruction.
                  </p>
                </div>

                <span className={`detection-pill ${stereoCalibration ? "active" : ""
                  }`}>
                  {stereoCalibration ? "CALIBRATED" : "NOT LOADED"}
                </span>
              </div>

              {/* Calibration JSON loader */}
              <input
                ref={stereoCalibrationFileInputRef}
                type="file"
                accept=".json,application/json"
                hidden
                onChange={(event) =>
                  void handleStereoCalibrationFile(event)
                }
              />

              <div className="stereo-calibration-file">
                <div>
                  <strong>Stereo Calibration</strong>

                  <small>
                    {stereoCalibrationFileName ||
                      "No calibration file selected"}
                  </small>
                </div>

                <button
                  type="button"
                  className="secondary-button"
                  onClick={() =>
                    stereoCalibrationFileInputRef.current?.click()
                  }
                >
                  {stereoCalibration
                    ? "Replace JSON"
                    : "Load Calibration JSON"}
                </button>
              </div>

              {stereoCalibrationError && (
                <p className="error-message">
                  {stereoCalibrationError}
                </p>
              )}

              {/* Loaded calibration information */}
              {stereoCalibration && (
                <div className="stereo-calibration-summary">
                  <Metric
                    label="Stereo Baseline"
                    value={`${stereoCalibration.baselineMm.toFixed(2)} mm`}
                    description="Camera separation"
                  />

                  <Metric
                    label="Stereo RMS"
                    value={`${stereoCalibration.stereoRmsPx.toFixed(3)} px`}
                    description="Calibration reprojection error"
                  />

                  <Metric
                    label="Camera 2 Transform"
                    value={stereoCalibration.camera2ImageTransform}
                    description="Raw image orientation"
                  />

                  <Metric
                    label="Resolution"
                    value={`${stereoCalibration.imageWidth} × ${stereoCalibration.imageHeight}`}
                    description="Calibration reference"
                  />
                </div>
              )}

              {/* Tracking source selection */}
              <div className="stereo-mode-control">

                <label htmlFor="spatial-input-mode">
                  Active 3D Tracking Source
                </label>

                <select
                  id="spatial-input-mode"
                  value={spatialInputMode}
                  onChange={(event) => {
                    const mode =
                      event.target.value as "monocular" | "stereo";

                    setSpatialInputMode(mode);

                    stereoFilterRef.current.reset();
                    spatialFilterRef.current.reset();

                    lastStereoPairKeyRef.current = "";

                    setStereoSpatialPoint(null);
                  }}
                >
                  <option value="monocular">
                    Single Camera · Laptop
                  </option>

                  <option value="stereo" disabled>
                    Dual Camera · Reserved for a later stage
                  </option>
                </select>

                <small>
                  {spatialInputMode === "monocular"
                    ? "Using the existing monocular depth reconstruction."
                    : "Using calibrated stereo triangulation."}
                </small>

              </div>

              {/* Live reconstruction status */}
              <div className="stereo-live-status">

                <div className="stereo-live-status-heading">
                  <strong>Stereo Diagnostics</strong>

                  <span className={`detection-pill ${stereoSpatialPoint ? "active" : ""
                    }`}>
                    {stereoSpatialPoint
                      ? "3D POINT VALID"
                      : "WAITING"}
                  </span>
                </div>

                <p className="stereo-status-message">
                  {stereoDiagnostics.status}
                </p>

                <div className="stereo-calibration-summary">

                  <Metric
                    label="Frame Pair Skew"
                    value={
                      stereoDiagnostics.pairSkewMs === null
                        ? "--"
                        : `${stereoDiagnostics.pairSkewMs.toFixed(1)} ms`
                    }
                    description="Processing timestamp difference"
                  />

                  <Metric
                    label="Ray Separation"
                    value={
                      stereoDiagnostics.rayGapMm === null
                        ? "--"
                        : `${stereoDiagnostics.rayGapMm.toFixed(1)} mm`
                    }
                    description="Closest ray-point distance"
                  />

                  <Metric
                    label="Reprojection Error"
                    value={
                      stereoDiagnostics.reprojectionErrorPx === null
                        ? "--"
                        : `${stereoDiagnostics.reprojectionErrorPx.toFixed(2)} px`
                    }
                    description="Current reconstruction error"
                  />

                  <Metric
                    label="Stereo Depth"
                    value={
                      stereoDiagnostics.depthCm === null
                        ? "--"
                        : `${stereoDiagnostics.depthCm.toFixed(1)} cm`
                    }
                    description="Camera-relative depth"
                  />

                </div>
              </div>

              <div className="technical-note">
                <strong>Tracking information</strong>

                <p>
                  Stereo mode requires both cameras to detect the same
                  hand. Frame pairing uses browser processing timestamps,
                  not hardware-synchronized camera exposure timestamps.
                  Begin testing with slow hand movements.
                </p>
              </div>

            </section>



            <div className="diagnostics-panel">
              <div className="panel-heading">
                <div>
                  <span className="eyebrow">TRACKING OUTPUT</span>
                  <h3>Depth Diagnostics</h3>
                </div>

                <span className={`detection-pill ${debug.detected ? "active" : ""}`}>
                  {debug.detected ? "HAND DETECTED" : "NO HAND"}
                </span>
              </div>

              <div className="metrics-grid">
                <Metric
                  label="Inference FPS"
                  value={format(debug.fps, 1)}
                  description="Hand detection frequency"
                />

                <Metric
                  label="Palm Width"
                  value={format(debug.palmWidth)}
                  description="Pixels between palm landmarks"
                />

                <Metric
                  label="Index X"
                  value={format(debug.x, 3)}
                  description="Normalized image coordinate"
                />

                <Metric
                  label="Index Y"
                  value={format(debug.y, 3)}
                  description="Normalized image coordinate"
                />

                <Metric
                  label="Raw Depth"
                  value={
                    debug.rawDepth === null
                      ? "--"
                      : `${format(debug.rawDepth, 1)} cm`
                  }
                  description="Unfiltered estimate"
                />

                <Metric
                  label="Filtered Depth"
                  value={
                    debug.filteredDepth === null
                      ? "--"
                      : `${format(debug.filteredDepth, 1)} cm`
                  }
                  description="Smoothed camera-relative estimate"
                />

                <Metric
                  label="Image Z"
                  value={format(debug.imageZ, 3)}
                  description="Relative landmark depth"
                />

                <Metric
                  label="Hand-relative Z"
                  value={format(debug.worldZ, 3)}
                  description="Hand-centred depth in metres"
                />

                <Metric
                  label="Background Difference"
                  value={
                    debug.backgroundDifference === null
                      ? "--"
                      : `${format(debug.backgroundDifference, 1)}%`
                  }
                  description="Changed pixels vs. empty scene"
                />

                <Metric
                  label="Calibration Error"
                  value={
                    calibration
                      ? `${format(calibration.meanAbsolutePercentError, 1)}%`
                      : "--"
                  }
                  description={`Quality: ${qualityLabel}`}
                />


                <Metric
                  label="Palm Pose Confidence"
                  value={
                    debug.palmPoseConfidence === null
                      ? "--"
                      : `${(debug.palmPoseConfidence * 100).toFixed(0)}%`
                  }
                  description="Similarity to calibrated palm orientation"
                />

                <Metric
                  label="Depth Model"
                  value={
                    calibration?.scaleAreaPxCm !== undefined
                      ? "Width + Length"
                      : "Width Only"
                  }
                  description="Active monocular depth algorithm"
                />

                <Metric
                  label="Fingertip Depth"
                  value={
                    debug.tipDepthCm === null
                      ? "--"
                      : `${format(debug.tipDepthCm, 1)} cm`
                  }
                  description="Camera-relative palm depth used for projection"
                />
              </div>

              <div className="technical-note">
                <strong>
                  {backgroundBoundaryWarning
                    ? "Depth boundary warning"
                    : "Depth measurement status"}
                </strong>

                <p>
                  {backgroundBoundaryWarning
                    ? "The estimated hand distance is approaching the configured background plane. Check the calibration and physical workspace."
                    : calibration
                      ? "Camera-relative depth estimation is active. Keep your palm facing the camera for consistent measurements."
                      : "Complete all three calibration positions to enable camera-relative depth estimation."}
                </p>
              </div>

              <div className="pipeline-card">
                <span className="eyebrow">LIVE MEASUREMENTS</span>

                <div className="pipeline-step">
                  <span className={`pipeline-indicator ${debug.detected ? "active" : ""}`} />
                  Hand detection
                  <span>{debug.detected ? "Active" : "Waiting"}</span>
                </div>

                <div className="pipeline-step">
                  <span className={`pipeline-indicator ${backgroundCaptured ? "active" : ""}`} />
                  Background reference
                  <span>{backgroundCaptured ? "Captured" : "Not captured"}</span>
                </div>

                <div className="pipeline-step">
                  <span className={`pipeline-indicator ${calibration ? "active" : ""}`} />
                  Monocular depth
                  <span>{calibration ? "Calibrated" : "Pending"}</span>
                </div>
              </div>
            </div>

            <section className="calibration-panel">
              <div className="calibration-heading">
                <div>
                  <span className="eyebrow">SPATIAL CONFIGURATION</span>
                  <h3>Camera Projection Settings</h3>
                  <p>
                    Configure the approximate horizontal field of view
                    used to convert image coordinates into 3D positions.
                  </p>
                </div>
              </div>


              <div className="calibration-field">
                <label htmlFor="physical-palm-span">
                  Physical palm landmark span (cm)
                </label>

                <input
                  id="physical-palm-span"
                  type="number"
                  min="3"
                  max="15"
                  step="0.1"
                  value={physicalPalmSpanCm}
                  onChange={(event) => {
                    const value = event.target.value;

                    setPhysicalPalmSpanCm(value);

                    if (value.trim()) {
                      localStorage.setItem(
                        PALM_SPAN_STORAGE_KEY,
                        value
                      );
                    } else {
                      localStorage.removeItem(
                        PALM_SPAN_STORAGE_KEY
                      );
                    }
                  }}
                  placeholder="Measure between landmarks 5 and 17"
                />

                <small>
                  Measure the distance between the centres of the index
                  MCP and pinky MCP joints. Do not measure the entire hand.
                </small>

                <small>
                  {calibratedFocalLengthPx !== null
                    ? `Calibrated focal length: ${calibratedFocalLengthPx.toFixed(1)} pixels`
                    : "Using the approximate FOV setting until physical span is entered."}
                </small>
              </div>


              <div className="calibration-field">
                <label htmlFor="camera-fov">
                  Estimated horizontal FOV (degrees)
                </label>

                <input
                  id="camera-fov"
                  type="number"
                  min="30"
                  max="110"
                  step="1"
                  value={horizontalFovDeg}
                  onChange={(event) => {
                    const value = Number(event.target.value);

                    if (
                      Number.isFinite(value) &&
                      value >= 30 &&
                      value <= 110
                    ) {
                      setHorizontalFovDeg(value);
                    }
                  }}
                />

                <small>
                  Initial estimate: 65° is approximate, not measured for this
                  camera. This affects lateral and vertical spatial scaling,
                  not the calibrated depth estimate.
                </small>
              </div>
            </section>



            <section className="calibration-panel">
              <div className="calibration-heading">
                <div>
                  <span className="eyebrow">CALIBRATION STEP 01</span>
                  <h3>Map Your Workspace Background</h3>

                  <p>
                    Keep your camera fixed. Move yourself and your hands out
                    of the camera view before capturing the empty background.
                  </p>
                </div>

                <span className={`detection-pill ${backgroundCaptured ? "active" : ""}`}>
                  {backgroundCaptured ? "REFERENCE SAVED" : "NOT MAPPED"}
                </span>
              </div>

              <div className="background-row">
                <div className="calibration-field">
                  <label htmlFor="background-distance">
                    Camera-to-background distance (cm)
                  </label>

                  <input
                    id="background-distance"
                    type="number"
                    min="10"
                    max="500"
                    value={backgroundDistance}
                    onChange={(event) => saveBackgroundDistance(event.target.value)}
                    placeholder="Example: 150"
                  />

                  <small>
                    Measure from the camera lens to the background wall or reference plane.
                  </small>
                </div>

                <div className="background-actions">
                  <button
                    className="primary-button"
                    onClick={captureBackground}
                    disabled={status !== "running"}
                  >
                    Capture empty background
                  </button>

                  <span className="calibration-hint">
                    {backgroundCaptured
                      ? "Reference captured for this camera session."
                      : "Start the camera first."}
                  </span>
                </div>
              </div>

              <div className="technical-note">
                <strong>Background reference explanation</strong>

                <p>
                  The system compares the current image against the captured
                  empty scene to measure foreground changes. Background distance
                  defines the far workspace boundary. Neither measurement alone
                  provides hand depth; that comes from the measured hand-scale
                  calibration below.
                </p>
              </div>
            </section>

            <section className="calibration-panel">
              <div className="calibration-heading">
                <div>
                  <span className="eyebrow">CALIBRATION STEP 02</span>
                  <h3>Three-Point Hand Depth Calibration</h3>

                  <p>
                    Measure from the camera lens to the centre of your palm.
                    Keep your palm facing directly towards the camera, with
                    fingers spread naturally and wrist straight at all three positions.
                  </p>
                </div>

                <span className={`detection-pill ${calibration ? "active" : ""}`}>
                  {samples.length}/3 POSITIONS
                </span>
              </div>

              <div className="calibration-grid">
                {SAMPLE_DEFINITIONS.map((definition) => {
                  const saved = samples.find(
                    (sample) => sample.id === definition.id
                  );

                  return (
                    <div className="calibration-card" key={definition.id}>
                      <div className="calibration-card-heading">
                        <strong>{definition.label}</strong>

                        <span className={saved ? "sample-complete" : ""}>
                          {saved ? "Captured" : "Pending"}
                        </span>
                      </div>

                      <label htmlFor={`distance-${definition.id}`}>
                        Measured distance (cm)
                      </label>

                      <input
                        id={`distance-${definition.id}`}
                        type="number"
                        min="10"
                        max="300"
                        value={sampleDistances[definition.id]}
                        onChange={(event) =>
                          updateSampleDistance(
                            definition.id,
                            event.target.value
                          )
                        }
                      />

                      <div className="sample-measurement">
                        <span>Recorded palm width</span>

                        <strong>
                          {saved
                            ? `${saved.palmWidthPx.toFixed(1)} px`
                            : "--"}
                        </strong>
                      </div>
                      <div className="sample-measurement">
                        <span>Recorded palm length</span>

                        <strong>
                          {saved?.palmLengthPx
                            ? `${saved.palmLengthPx.toFixed(1)} px`
                            : "Not captured"}
                        </strong>
                      </div>

                      <button
                        className="secondary-button sample-button"
                        onClick={() =>
                          captureCalibrationSample(definition.id)
                        }
                        disabled={status !== "running" || !debug.detected}
                      >
                        {saved ? "Recapture position" : "Capture position"}
                      </button>
                    </div>
                  );
                })}
              </div>

              <div className="calibration-result">
                <div>
                  <span className="eyebrow">CALIBRATION RESULT</span>

                  <h3>
                    {calibration
                      ? `Calibration ${calibration.quality}`
                      : "Awaiting three measurements"}
                  </h3>

                  <p>{calibrationMessage}</p>

                  {calibration && (
                    <p>
                      Calibration error:{" "}
                      {calibration.meanAbsolutePercentError.toFixed(2)}%
                    </p>
                  )}
                </div>

                <button
                  className="secondary-button"
                  onClick={resetCalibration}
                  disabled={samples.length === 0}
                >
                  Reset calibration
                </button>
              </div>

              {backgroundCaptured &&
                validBackgroundDistance !== null &&
                samples.length === 3 &&
                samples.some(
                  (sample) => sample.distanceCm >= validBackgroundDistance
                ) && (
                  <div className="technical-note">
                    <strong>Check your workspace measurements</strong>

                    <p>
                      One of the calibration distances reaches or exceeds
                      the background distance. Make sure all calibration
                      positions are in front of the background plane.
                    </p>
                  </div>
                )}
            </section>
          </div>
        </aside>
      </section>
    </main>
  );
}

export default App;