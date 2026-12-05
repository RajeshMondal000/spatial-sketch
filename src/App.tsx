import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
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

import SpatialPreview from "./vision/SpatialPreview";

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

type Status = "idle" | "starting" | "running" | "error";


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
  points: NormalizedLandmark[]
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const width = canvas.width;
  const height = canvas.height;

  ctx.clearRect(0, 0, width, height);

  const toX = (index: number) => points[index].x * width;
  const toY = (index: number) => points[index].y * height;

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = Math.max(2, width / 320);
  ctx.lineCap = "round";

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

    ctx.fillStyle = i === 8 ? "#facc15" : "#f8fafc";
    ctx.fill();
  }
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
  const [delegate, setDelegate] = useState<InferenceDelegate | null>(null);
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


  // Adjustable camera preview dimensions (fitted for a single laptop viewport).
  const [primaryPreviewHeight, setPrimaryPreviewHeight] =
    useState(235);

  const [secondaryPreviewHeight, setSecondaryPreviewHeight] =
    useState(225);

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


  const fovRef = useRef(65);

  const spatialFilterRef = useRef(new OneEuroFilter3D());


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

    setStereoDiagnostics({
      status: "Stereo reconstruction active",
      pairSkewMs,
      rayGapMm: result.rayGapMm,
      reprojectionErrorPx: result.reprojectionErrorPx,
      depthCm: depthMm / 10,
    });
  }, []);


  useEffect(() => {
    fovRef.current = horizontalFovDeg;
  }, [horizontalFovDeg]);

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

    setBackgroundCaptured(false);
    setSpatialPoint(null);
    setDelegate(null);
    setDebug(INITIAL_DEBUG);
    setStatus("idle");
  }, []);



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

      const initialized = await createHandLandmarker();

      landmarkerRef.current = initialized.landmarker;

      setDelegate(initialized.delegate);
      setStatus("running");

      let lastVideoTime = -1;
      let lastDetectionAt = 0;
      let lastUiUpdate = 0;
      let lastSpatialUiUpdate = 0;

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

          const imageHand = result?.landmarks?.[0];

          let palmWidth: number | null;
          let rawDepth: number | null = null;
          let filteredDepth: number | null = null;

          const backgroundDifference =
            calculateBackgroundDifference(video);

          if (imageHand && canvas) {
            drawHand(canvas, imageHand);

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
                horizontalFovDeg: fovRef.current,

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




  return (
    <main className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">S</div>

          <div>
            <h1>SpatialSketch</h1>
            <p>3D Spatial Drawing Laboratory</p>
          </div>
        </div>

        <div className="system-status">
          <span className={`status-dot ${status}`} />

          {status === "running"
            ? "TRACKING ACTIVE"
            : status === "starting"
              ? "INITIALIZING"
              : status === "error"
                ? "ERROR"
                : "CAMERA OFFLINE"}
        </div>
      </header>

      <section className="intro">
        <div>
          <span className="eyebrow">STAGE 01 / MONOCULAR DEPTH</span>
          <h2>Workspace Calibration</h2>

          <p>
            Map the background, record three measured hand positions
            and establish camera-relative depth estimation.
          </p>
        </div>

        <div className="runtime">
          <span>Inference runtime</span>
          <strong>{delegate ?? "Not initialized"}</strong>
        </div>
      </section>

      <section className="studio-layout">

        {/* LEFT: Both persistent camera feeds */}
        <aside className="studio-camera-column">
          <div className="studio-camera-stack">

            {/* CAMERA 1: Infinix laptop webcam */}
            <section className="camera-panel primary-camera-panel">
              {/* Compact HUD writing & controls on top of the camera field */}
              <div className="camera-hud-bar">
                <div className="camera-hud-title">
                  <span className="eyebrow">CAM 01</span>
                  <h3>Laptop Camera</h3>
                  <span className="resolution">
                    {cameraImageWidth} ×{" "}
                    {Math.round(cameraImageWidth / cameraAspectRatio)}
                  </span>
                </div>

                <div className="camera-hud-actions">
                  <button
                    className="primary-button"
                    onClick={startCamera}
                    disabled={status === "starting" || status === "running"}
                  >
                    {status === "starting" ? "Connecting..." : "Start tracking"}
                  </button>

                  <button
                    className="secondary-button"
                    onClick={stopCamera}
                    disabled={status !== "running" && status !== "starting"}
                  >
                    Stop
                  </button>

                  <span
                    className={`detection-pill ${status === "running" ? "active" : ""
                      }`}
                  >
                    {status === "running"
                      ? debug.detected
                        ? "HAND DETECTED"
                        : "TRACKING"
                      : status === "starting"
                        ? "CONNECTING"
                        : status === "error"
                          ? "ERROR"
                          : "OFFLINE"}
                  </span>
                </div>
              </div>

              <div
                className="camera-stage"
                style={{
                  height: `${primaryPreviewHeight}px`,
                  aspectRatio: `${cameraAspectRatio || 4 / 3}`,
                }}
              >
                <video
                  ref={videoRef}
                  autoPlay
                  muted
                  playsInline
                  className="camera-video"
                />

                <canvas
                  ref={landmarkCanvasRef}
                  className="landmark-canvas"
                />

                {status !== "running" && (
                  <div className="camera-placeholder">
                    <div className="camera-placeholder-icon">◎</div>
                    <strong>
                      {status === "starting"
                        ? "Initializing laptop camera..."
                        : "Laptop camera offline"}
                    </strong>
                    <span>
                      {status === "idle"
                        ? "Start Camera 1 from the top bar."
                        : error}
                    </span>
                  </div>
                )}
              </div>

              {status === "error" && (
                <p className="error-message camera-hud-error">{error}</p>
              )}
            </section>

            {/* CAMERA 2: Motorola DroidCam */}
            <section className="camera-panel secondary-camera-panel">
              {/* Compact HUD writing & telemetry on top of the camera field */}
              <div className="camera-hud-bar">
                <div className="camera-hud-title">
                  <span className="eyebrow">CAM 02</span>
                  <h3>Motorola · DroidCam</h3>
                  <span className="resolution">
                    {secondaryMetrics.width > 0
                      ? `${secondaryMetrics.width} × ${secondaryMetrics.height}`
                      : "640 × 480 target"}
                  </span>
                </div>

                <div className="camera-hud-actions">
                  <span className="hud-fps">
                    {secondaryMetrics.inferenceFps.toFixed(1)} FPS
                  </span>

                  <span
                    className={`detection-pill ${secondaryStatus === "running" ? "active" : ""
                      }`}
                  >
                    {secondaryStatus === "running"
                      ? secondaryHandDetected
                        ? "HAND DETECTED"
                        : "TRACKING"
                      : secondaryStatus === "starting"
                        ? "CONNECTING"
                        : "OFFLINE"}
                  </span>
                </div>
              </div>

              <div
                className="secondary-camera-stage"
                style={{
                  height: `${secondaryPreviewHeight}px`,
                  aspectRatio: `${secondaryMetrics.width > 0 && secondaryMetrics.height > 0
                    ? secondaryMetrics.width / secondaryMetrics.height
                    : 4 / 3
                    }`,
                }}
              >
                <video
                  ref={secondaryVideoRef}
                  autoPlay
                  muted
                  playsInline
                  className="secondary-camera-video"
                  style={{
                    transform: secondaryPreviewMirrored ? "scaleX(-1)" : "none",
                  }}
                />

                <canvas
                  ref={secondaryLandmarkCanvasRef}
                  className="secondary-landmark-canvas"
                  style={{
                    transform: secondaryPreviewMirrored ? "scaleX(-1)" : "none",
                  }}
                />

                {secondaryStatus !== "running" && (
                  <div className="secondary-camera-placeholder">
                    <span className="camera-placeholder-icon">📱</span>
                    <strong>
                      {secondaryStatus === "starting"
                        ? "Connecting to Moto G62..."
                        : "Phone camera offline"}
                    </strong>
                    <span>
                      {secondaryError ||
                        "Start Camera 2 from Camera Configuration."}
                    </span>
                  </div>
                )}
              </div>
            </section>

          </div>
        </aside>


        {/* RIGHT: Independently scrollable settings */}
        <div className="studio-settings-column">


          <section className="camera-layout-settings">
            <div className="camera-layout-heading">
              <div>
                <span className="eyebrow">WORKSPACE DISPLAY</span>
                <h3>Camera Preview Sizing</h3>
              </div>
              <button
                type="button"
                className="secondary-button"
                onClick={() => {
                  setPrimaryPreviewHeight(235);
                  setSecondaryPreviewHeight(225);
                }}
              >
                Reset sizes
              </button>
            </div>

            <div className="preview-size-control">
              <div className="preview-size-label">
                <label htmlFor="primary-preview-size">
                  Camera 1 · Laptop
                </label>
                <strong>{primaryPreviewHeight}px</strong>
              </div>

              <input
                id="primary-preview-size"
                type="range"
                min="160"
                max="450"
                step="5"
                value={primaryPreviewHeight}
                onChange={(event) =>
                  setPrimaryPreviewHeight(Number(event.target.value))
                }
              />
            </div>

            <div className="preview-size-control">
              <div className="preview-size-label">
                <label htmlFor="secondary-preview-size">
                  Camera 2 · Motorola
                </label>
                <strong>{secondaryPreviewHeight}px</strong>
              </div>

              <input
                id="secondary-preview-size"
                type="range"
                min="160"
                max="450"
                step="5"
                value={secondaryPreviewHeight}
                onChange={(event) =>
                  setSecondaryPreviewHeight(Number(event.target.value))
                }
              />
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

          <SpatialPreview
            key={spatialInputMode}
            point={activeSpatialPoint}
            sourceLabel={spatialSourceLabel}
            workspaceDepthCm={validBackgroundDistance ?? 270}
            horizontalFovDeg={horizontalFovDeg}
            focalLengthPx={calibratedFocalLengthPx}
            imageWidth={cameraImageWidth}
            imageAspectRatio={cameraAspectRatio}
          />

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
      </section>

      <footer className="footer">
        SPATIALSKETCH · DUAL CAMERA STREAM DIAGNOSTICS · LOCAL PROCESSING
      </footer>
    </main >
  );
}

export default App;