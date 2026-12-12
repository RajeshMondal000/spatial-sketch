import type { HandRing } from "./vision/spatialDrawing";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
} from "react";
import { FloatingWindow, Metric } from "./components/UtilityWindows";
import { MonocularCalibrationCapture } from "./components/MonocularCalibrationCapture";
import type {
  NormalizedLandmark,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

import {
  buildDepthCalibration,
  type DepthCalibration,
  type DepthSample,
} from "./vision/depthCalibration";

import SpatialPreview, {
  type SpatialHandPosition,
} from "./vision/SpatialPreview";

import {
  OneEuroFilter3D,
  estimateFocalLengthPx,
  type SpatialPoint,
} from "./vision/spatialMapping";

import {
  parseStereoCalibration,
  type PixelObservation,
  type StereoCalibration,
} from "./vision/stereoReconstruction";

import {
  chooseStereoCaptureFolder,
  captureStereoPairFiles,
  type StereoCaptureFolder,
} from "./vision/stereoCapture";

import type {
  DepthFrame,
  PersonDepthEstimate,
} from "./vision/depthEstimation";

import { createHandLandmarker, type InferenceDelegate } from "./vision/handLandmarker";
import "./App.css";

import { ExperimentalDepthPreview } from "./components/ExperimentalDepthPreview";
import {
  DEFAULT_EXPERIMENTAL_FEATURES,
  loadExperimentalFeatures,
  saveExperimentalFeatures,
  type ExperimentalFeatures,
} from "./config/experimentalFeatures";
import { PersonLayerSettings } from "./components/PersonLayerSettings";

import {

  createSpatialSceneObject,

  type SpatialSceneObject,
} from "./vision/spatialScene";

import type {
  Status,
  ObjectGestureState,
  WidthReading,
  GrabbedObjectInfo,
  CameraStreamMetrics,
  StereoRuntimeDiagnostics,
} from "./types/app.types";
import type { HandDebug } from "./types/app.types";
import { createObjectGestureState, type WorkspaceMode } from "./types/app.types";
import { constrainObjectsToRoom } from "./vision/virtualSpace";
import { useObjectLock } from "./hooks/useObjectLock";
import {
  STORAGE_KEY,
  PALM_SPAN_STORAGE_KEY,
  BACKGROUND_WIDTH,
  BACKGROUND_HEIGHT,
  INITIAL_STEREO_DIAGNOSTICS,
  INITIAL_CAMERA_METRICS,
  INITIAL_DEBUG,
} from "./config/appConfig";
import { format } from "./utils/format";
import { loadSavedCalibration } from "./utils/calibrationStorage";
import { createStereoCheckerboardSvg } from "./utils/stereoCheckerboard";
import { useCameraDevices } from "./hooks/useCameraDevices";
import { useSecondaryCamera } from "./hooks/useSecondaryCamera";
import { useSceneObjects } from "./hooks/useSceneObjects";
import { useStereoVision } from "./hooks/useStereoVision";
import {
  useSpatialInteraction,
  type TwoHandGestureState,
} from "./hooks/useSpatialInteraction";
import { usePrimaryCamera } from "./hooks/usePrimaryCamera";
import { useSpatialDrawing } from "./hooks/useSpatialDrawing";
import { SceneManagerPanel } from "./components/SceneManagerPanel";
import { PrimaryCameraWorkspace } from "./components/PrimaryCameraWorkspace";
import { StereoRuntimePanel } from "./components/StereoRuntimePanel";
import { DualCameraPanel } from "./components/DualCameraPanel";

import { MonocularCalibrationManager } from "./components/MonocularCalibrationManager";

import {
  loadMonocularCalibration,
  saveMonocularCalibration,
  clearMonocularCalibration,
  type MonocularCalibration,
} from "./vision/monocularCalibration";

import { PalmCalibrationWizard } from "./components/PalmCalibrationWizard";

function App() {
  const videoRef = useRef<HTMLVideoElement>(null);

  const depthFrameRef = useRef<DepthFrame | null>(null);

  const personDepthRef =
    useRef<PersonDepthEstimate | null>(null);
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

  const [monocularCalibration, setMonocularCalibration] =
    useState<MonocularCalibration | null>(
      loadMonocularCalibration
    );

  const [monocularCalibrationFileName, setMonocularCalibrationFileName] =
    useState("camera_intrinsics.json");

  const monocularCalibrationRef =
    useRef<MonocularCalibration | null>(monocularCalibration);

  useEffect(() => {
    monocularCalibrationRef.current = monocularCalibration;
  }, [monocularCalibration]);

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
  const [handRings, setHandRings] = useState<HandRing[]>([]);
  const [error, setError] = useState("");

  // Camera discovery and device selection are isolated from the render loop.
  const {
    cameraDevices,
    primaryCameraId,
    setPrimaryCameraId,
    secondaryCameraId,
    setSecondaryCameraId,
    refreshCameraDevices,
  } = useCameraDevices();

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

  // Rendering environment, independent of spatialInputMode (tracking source).
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>("camera");
  const handSkeletonsRef = useRef<Array<SpatialPoint[] | null>>([null, null]);
  const workspaceModeRef = useRef(workspaceMode);
  workspaceModeRef.current = workspaceMode;

  // Main studio overlays. Camera 2 keeps tracking when its preview is hidden.
  const [settingsOpen, setSettingsOpen] = useState(true);
  const [showSecondaryWindow, setShowSecondaryWindow] = useState(false);
  const [showSpatialWindow, setShowSpatialWindow] = useState(false);

  const [experimentalFeatures, setExperimentalFeatures] =
    useState<ExperimentalFeatures>(loadExperimentalFeatures);

  // Runtime flag read directly by the camera processing loop.
  const calibratedTrackingRef = useRef(
    experimentalFeatures.calibratedTracking
  );

  useEffect(() => {
    calibratedTrackingRef.current =
      experimentalFeatures.calibratedTracking;
  }, [experimentalFeatures.calibratedTracking]);

  useEffect(() => {
    saveExperimentalFeatures(experimentalFeatures);
  }, [experimentalFeatures]);

  const updateExperimentalFeature = useCallback(
    (updates: Partial<ExperimentalFeatures>) => {
      setExperimentalFeatures((current) => ({
        ...current,
        ...updates,
      }));
    },
    []
  );

  const handleMonocularCalibrationImport = useCallback(
    (calibration: MonocularCalibration, fileName: string) => {
      saveMonocularCalibration(calibration);

      setMonocularCalibration(calibration);
      setMonocularCalibrationFileName(fileName);

      // Reset spatial filters so old measurements don't mix
      // with the newly calibrated camera projection.
      spatialFilterRef.current.reset();
      handSpatialFiltersRef.current.forEach((filter) => filter.reset());

      setSpatialPoint(null);
      setStereoSpatialPoint(null);

      console.info("Monocular camera calibration loaded:", {
        resolution: `${calibration.imageWidth}x${calibration.imageHeight}`,
        fx: calibration.focalLengthPx.fx,
        fy: calibration.focalLengthPx.fy,
        cx: calibration.principalPointPx.cx,
        cy: calibration.principalPointPx.cy,
        rms: calibration.rmsReprojectionErrorPx,
      });
    },
    []
  );

  const handleMonocularCalibrationClear = useCallback(() => {
    clearMonocularCalibration();
    setMonocularCalibration(null);
    setMonocularCalibrationFileName("");

    spatialFilterRef.current.reset();
    handSpatialFiltersRef.current.forEach((filter) => filter.reset());
    setSpatialPoint(null);
  }, []);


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

  const twoHandGestureRef = useRef<TwoHandGestureState>({
    active: false,
    targetObjectId: null,

    startDistancePx: 0,
    startScale: 1,
    objectDepth: 0.6,

    startPalmNormal: null,

    startFirstPalmYaw: null,
    startSecondPalmYaw: null,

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

  // Virtual Space: pull anything outside the room (new drawings, imports,
  // objects placed in Camera Mode) back inside.
  useEffect(() => {
    if (workspaceMode !== "virtual") return;
    const contained = constrainObjectsToRoom(sceneObjectsRef.current);
    if (contained !== sceneObjectsRef.current) {
      sceneObjectsRef.current = contained;
      setSceneObjects(contained);
    }
  }, [workspaceMode, sceneObjects]);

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


  // FIX: sceneObjectsRef is deliberately NOT mirrored from React state here.
  // Every writer (gestures, scene panel, import, delete...) updates the ref
  // and the state together. Copying the (possibly one render old) state back
  // into the ref from an effect could overwrite a newer gesture frame and
  // make a moving object jitter backwards for one frame.
  useEffect(() => {
    selectedSceneObjectIdRef.current = selectedSceneObjectId;
    spatialInputModeRef.current = spatialInputMode;
    gestureDepthModeRef.current = gestureDepthMode;
  }, [
    selectedSceneObjectId,
    spatialInputMode,
    gestureDepthMode,
  ]);


  const {
    addSceneObject,
    addDrawingObjects,
    groupDrawingObjects,
    groupObjects,
    ungroupObjects,
    eraseDrawingSegment,
    duplicateSceneObject,
    deleteSelectedSceneObject,
    clearSceneObjects,
    handleModelImport,
    updateSceneObject,
    canUndo: canUndoScene,
    undoSceneChange,
    redoSceneChange,
    recordUndoSnapshot,
  } = useSceneObjects({
    objectsRef: sceneObjectsRef,
    selectedIdRef: selectedSceneObjectIdRef,
    hoveredIdsByHandRef: hoveredObjectIdsByHandRef,
    gestureStateRef: objectGestureRefs,
    setObjects: setSceneObjects,
    setSelectedId: setSelectedSceneObjectId,
    setHoveredIdsByHand: setHoveredObjectIdsByHand,
    setGrabFeedback,
    setInteractionMessage,
    setModelImportBusy,
    setModelImportMessage,
  });











  const spatialFilterRef = useRef(new OneEuroFilter3D());

  // Keep the two hand tracks independent from the primary spatial filter.
  const handSpatialFiltersRef = useRef([
    new OneEuroFilter3D(),
    new OneEuroFilter3D(),
  ]);






  useObjectLock({
    sceneObjectsRef,
    setSceneObjects,
    selectedSceneObjectId,
    setInteractionMessage,
    recordUndoSnapshot,
  });

  const { handleSceneGesture, handleTwoHandGesture } = useSpatialInteraction({
    focalLengthPxRef,
    gestureDepthModeRef,
    horizontalFovDeg,
    objectGestureRef: objectGestureRefs,
    sceneObjectsRef,
    selectedSceneObjectIdRef,
    setGrabFeedback,
    setInteractionMessage,
    setSceneObjects,
    workspaceModeRef,
    setSelectedSceneObjectId,
    setTwoHandActive,
    setTwoHandStatus,
    stereoCalibrationRef,
    twoHandGestureRef,
    twoHandStatusRef,
    recordUndoSnapshot,
    videoRef,
  });

  // --------------------------------------------------
  // 3D DRAWING SYSTEM
  // --------------------------------------------------

  const {
    drawingMode: drawingModeActive,
    guidedSnap,
    selectedTool: drawingTool,
    paletteOpen: drawingPaletteOpen,
    isDrawing: drawingActive,
    pointer: drawingPointer,

    drawingRuntimeRef,
    undoLastDrawing,

    handleDrawingFrame,
    groupMode,
    groupSelection,
  } = useSpatialDrawing(
    addDrawingObjects,
    sceneObjectsRef,
    { group: groupObjects, ungroup: ungroupObjects, erase: eraseDrawingSegment, undo: undoSceneChange, redo: redoSceneChange, addPrimitive: addSceneObject }
  );

  const handleUndo = useCallback(() => {
    if (
      drawingModeActive &&
      undoLastDrawing()
    ) {
      setInteractionMessage(
        "Undid the last drawing stroke."
      );

      return;
    }

    undoSceneChange();
  }, [
    drawingModeActive,
    undoLastDrawing,
    undoSceneChange,
    setInteractionMessage,
  ]);

  const updateStereoPoint = useStereoVision({
    calibrationRef: stereoCalibrationRef,
    primaryTipRef: primaryStereoTipRef,
    secondaryTipRef: secondaryStereoTipRef,
    pairKeyRef: lastStereoPairKeyRef,
    filterRef: stereoFilterRef,
    spatialInputModeRef,
    primaryHandLandmarksRef,
    setPoint: setStereoSpatialPoint,
    setDiagnostics: setStereoDiagnostics,
    handleSceneGesture,
  });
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
      return;
    }

    const canvas = getSamplerCanvas();
    const ctx = canvas.getContext("2d", {
      willReadFrequently: true,
    });

    if (!ctx) {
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

  const { startSecondaryCamera, stopSecondaryCamera } = useSecondaryCamera({
    secondaryVideoRef,
    secondaryLandmarkCanvasRef,
    secondaryLandmarkerRef,
    secondaryStreamRef,
    secondaryRafRef,
    secondaryLatestFrameAtRef,
    secondaryStereoTipRef,
    primaryLatestFrameAtRef,
    stereoFilterRef,
    lastStereoPairKeyRef,
    secondaryCameraId,
    primaryCameraId,
    primaryActiveDeviceIdRef,
    secondaryStatus,
    setSecondaryStatus,
    setSecondaryError,
    setSecondaryCameraLabel,
    setSecondaryMetrics,
    setSecondaryDelegate,
    setSecondaryHandDetected,
    setStereoSpatialPoint,
    updateStereoPoint,
    initialCameraMetrics: INITIAL_CAMERA_METRICS,
  });







  const { startCamera, stopCamera } = usePrimaryCamera({
    setHandRings,
    handSkeletonsRef,
    backgroundPixelsRef, calculateBackgroundDifference, calibrationRef, filteredDepthRef,
    focalLengthPxRef,
    handSpatialFiltersRef,
    handleDrawingFrame,
    handleSceneGesture,
    handleTwoHandGesture,
    horizontalFovDeg, hoveredObjectIdsByHandRef, landmarkCanvasRef, landmarkerRef,
    objectGestureRef: objectGestureRefs, primaryActiveDeviceIdRef, primaryCameraId,
    primaryHandLandmarksRef, primaryLatestFrameAtRef, primaryStereoTipRef, lastStereoPairKeyRef, rafRef,
    recentWidthsRef, refreshCameraDevices, sceneObjectsRef, setBackgroundCaptured,
    setCameraAspectRatio, setCameraImageWidth, setDebug, setError, setGrabFeedback,
    setHoveredObjectIdsByHand, setPrimaryActiveDeviceId, setPrimaryCameraLabel,
    setPrimaryReportedFps, setSpatialHandPositions, setSpatialPoint, setStatus,
    setStereoSpatialPoint, setTwoHandActive, setTwoHandStatus, spatialFilterRef,
    spatialInputModeRef, status, stereoCalibrationRef, stereoFilterRef, streamRef,
    twoHandGestureRef, twoHandStatusRef, updateHandHoverTargets, updateStereoPoint,
    videoRef, monocularCalibrationRef, calibratedTrackingRef,
  });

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


  const handleAutomaticCalibrationComplete = (
    completedSamples: DepthSample[],
    palmSpanCm: number
  ) => {
    const nextCalibration = buildDepthCalibration(completedSamples);

    if (!nextCalibration) {
      return false;
    }

    setSamples(completedSamples);
    setCalibration(nextCalibration);
    calibrationRef.current = nextCalibration;

    setPhysicalPalmSpanCm(String(palmSpanCm));

    localStorage.setItem(
      PALM_SPAN_STORAGE_KEY,
      String(palmSpanCm)
    );

    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        samples: completedSamples,
        backgroundDistance,
      })
    );

    filteredDepthRef.current = null;
    spatialFilterRef.current.reset();
    handSpatialFiltersRef.current.forEach(
      filter => filter.reset()
    );

    setSpatialPoint(null);
    setStereoSpatialPoint(null);

    return true;
  };


  const resetCalibration = () => {
    setSamples([]);
    setCalibration(null);
    calibrationRef.current = null;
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

  // "L … · R …" value for per-hand diagnostics.
  const pair = (fn: (h: HandDebug) => string) =>
    [0, 1].map((i) => `${i === 0 ? "L" : "R"} ${debug.hands[i] ? fn(debug.hands[i]!) : "--"}`).join("  ·  ");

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
    const square = Number(stereoSquareSizeMm);

    if (!Number.isFinite(square) || square <= 0) {
      setStereoCaptureMessage("Enter a valid square size.");
      return;
    }

    const svg = createStereoCheckerboardSvg({
      columns: stereoBoardColumns,
      rows: stereoBoardRows,
      squareSizeMm: square,
    });

    const blob = new Blob([svg], { type: "image/svg+xml" });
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
              overflow: "hidden",
              flexShrink: 0,
            }}
          >
            <img
              src="/logo.webp"
              alt="SpatialSketch logo"
              style={{
                width: "100%",
                height: "100%",
                objectFit: "contain", // use "cover" if you want it to fill the square edge-to-edge
              }}
            />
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

        <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: "1 1 auto", justifyContent: "center" }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8, padding: "6px 10px", borderRadius: 9, background: "#111c2e", border: "1px solid #1d2a3d", whiteSpace: "nowrap" }}>
            <span className="eyebrow">CAM 01</span>
            <strong style={{ fontSize: 12 }}>Laptop camera</strong>
            <span style={{ color: "#8ea2bb", fontSize: 10 }}>{cameraImageWidth} × {Math.round(cameraImageWidth / cameraAspectRatio)}</span>
          </span>
          <span className={`detection-pill ${status === "running" ? "active" : ""}`}>
            {status === "running" ? (debug.detected ? "HAND DETECTED" : "TRACKING") : status === "starting" ? "CONNECTING" : status === "error" ? "ERROR" : "OFFLINE"}
          </span>
          <button type="button" className="secondary-button" aria-pressed={workspaceMode === "virtual"} title="Switch between the webcam view and a virtual room"
            onClick={() => setWorkspaceMode(workspaceMode === "virtual" ? "camera" : "virtual")} style={{ padding: "8px 10px", fontSize: 11, whiteSpace: "nowrap" }}>
            {workspaceMode === "virtual" ? "Camera Mode" : "Virtual Space"}
          </button>
          <button type="button" className="primary-button" onClick={() => void startCamera()} disabled={status === "starting" || status === "running"} style={{ padding: "8px 10px", fontSize: 11, whiteSpace: "nowrap" }}>
            {status === "starting" ? "Connecting..." : "Start camera"}
          </button>
          <button type="button" className="secondary-button" onClick={() => stopCamera()} disabled={status !== "running" && status !== "starting"} style={{ padding: "8px 10px", fontSize: 11, whiteSpace: "nowrap" }}>
            Stop
          </button>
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
        style={{
          position: "relative",
          flex: "1 1 auto",
          minWidth: 0,
          minHeight: 0,
          overflow: "hidden",
          background: "#03070d",
        }}
      >
        <PrimaryCameraWorkspace
          cameraImageWidth={cameraImageWidth}
          drawingMode={drawingModeActive}
          guidedSnap={guidedSnap}
          drawingRuntimeRef={drawingRuntimeRef}
          drawingTool={drawingTool}
          drawingPaletteOpen={drawingPaletteOpen}
          drawingActive={drawingActive}
          drawingPointer={drawingPointer}
          handRings={handRings}
          groupMode={groupMode}
          groupSelection={groupSelection}
          cameraAspectRatio={cameraAspectRatio}
          status={status} debug={debug} grabbedObjectInfo={grabbedObjectInfo}
          hoveredSceneObjects={hoveredSceneObjects} startCamera={startCamera}
          stopCamera={stopCamera} settingsOpen={settingsOpen}
          videoRef={videoRef} landmarkCanvasRef={landmarkCanvasRef} activeSpatialPoint={activeSpatialPoint}
          calibratedFocalLengthPx={calibratedFocalLengthPx}
          stereoCalibration={stereoCalibration} sceneObjects={sceneObjects}
          selectedSceneObject={selectedSceneObject} hoveredObjectIds={hoveredObjectIds}
          error={error} experimentalFeatures={experimentalFeatures}
          depthFrameRef={depthFrameRef}
          monocularCalibration={monocularCalibration}
          primaryActiveDeviceId={primaryActiveDeviceId}
          personDepthRef={personDepthRef}
          workspaceMode={workspaceMode}
          setWorkspaceMode={setWorkspaceMode}
          handSkeletonsRef={handSkeletonsRef} />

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
              personDepthRef={personDepthRef}
              active={showSpatialWindow}
            />
          </div>
        </FloatingWindow>

        {/* Settings drawer: all calibration and diagnostics stay here, hidden by default. */}


        <aside
          aria-hidden={!settingsOpen}
          onClick={(event) => event.stopPropagation()}

          style={{
            position: "absolute",
            top: 0,
            right: 0,
            bottom: 0,
            width: "30%",
            minWidth: 360,
            zIndex: 100,
            display: "flex",
            flexDirection: "column",
            minHeight: 0,

            // Fully transparent drawer.
            background: "#0b1220",
            borderLeft: "1px solid #1d2a3d",

            // No opaque shadow over the camera.
            boxShadow: "none",

            transform: settingsOpen
              ? "translateX(0)"
              : "translateX(102%)",

            transition: "transform 220ms ease",
            pointerEvents: settingsOpen ? "auto" : "none",
            boxSizing: "border-box",
          }}
        >
          <div style={{
            height: 54,
            minHeight: 54,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "0 16px",

            background: "#0b1220",
            borderBottom: "1px solid #1d2a3d",

            backdropFilter: "none",
          }}>
            <div>
              <div style={{ fontSize: 13, fontWeight: 800, color: "#f8fafc", textShadow: "0 1px 2px rgba(0, 0, 0, 0.9)" }}>Studio Settings</div>
              <div style={{ color: "#dbeafe", fontSize: 10, marginTop: 3, textShadow: "0 1px 2px rgba(0, 0, 0, 0.9)" }}>Cameras · Calibration · Tracking</div>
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



            {/* STAGE 3B: 3D SCENE MANAGER */}

            <SceneManagerPanel sceneObjects={sceneObjects} addSceneObject={addSceneObject} groupDrawingObjects={groupDrawingObjects}
              modelFileInputRef={modelFileInputRef}
              handleModelImport={handleModelImport}
              modelImportBusy={modelImportBusy}
              modelImportMessage={modelImportMessage}
              clearSceneObjects={clearSceneObjects}
              selectedSceneObject={selectedSceneObject}
              selectedSceneObjectIdRef={selectedSceneObjectIdRef}
              setSelectedSceneObjectId={setSelectedSceneObjectId}
              updateSceneObject={updateSceneObject}
              spatialPoint={spatialPoint} setInteractionMessage={setInteractionMessage}
              duplicateSceneObject={duplicateSceneObject}
              deleteSelectedSceneObject={deleteSelectedSceneObject} interactionMessage={interactionMessage}
              gestureDepthMode={gestureDepthMode}
              setGestureDepthMode={setGestureDepthMode} objectGestureRef={objectGestureRefs}
              twoHandActive={twoHandActive} twoHandStatus={twoHandStatus} undoSceneChange={handleUndo}
              canUndo={canUndoScene}
              drawingModeActive={drawingModeActive} />

            <div className="settings-group-heading">
              <span className="eyebrow">BACKGROUND</span>
              <h3>Background Calibration</h3>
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
                    const numericValue = Number(value);

                    if (
                      value.trim() !== "" &&
                      (!Number.isFinite(numericValue) ||
                        numericValue < 3 ||
                        numericValue > 15)
                    ) {
                      return;
                    }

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
            <MonocularCalibrationCapture
              videoRef={videoRef}
              cameraActive={status === "running"}
              cameraDeviceId={primaryActiveDeviceId}
              cameraLabel={primaryCameraLabel}
              onCalibrationComplete={handleMonocularCalibrationImport}
            />

            <MonocularCalibrationManager
              calibration={monocularCalibration}
              fileName={monocularCalibrationFileName}
              cameraDeviceId={primaryActiveDeviceId}
              cameraLabel={primaryCameraLabel}
              cameraWidth={cameraImageWidth}
              cameraHeight={Math.round(cameraImageWidth / cameraAspectRatio)}
              onImport={handleMonocularCalibrationImport}
              onClear={handleMonocularCalibrationClear}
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


            <div className="settings-group-heading">
              <span className="eyebrow">
                PALM DEPTH
              </span>
              <h3>Palm Distance &amp; Depth Settings</h3>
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
                    const numericValue = Number(value);

                    if (
                      value.trim() !== "" &&
                      (!Number.isFinite(numericValue) ||
                        numericValue < 3 ||
                        numericValue > 15)
                    ) {
                      return;
                    }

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
            <MonocularCalibrationCapture
              videoRef={videoRef}
              cameraActive={status === "running"}
              cameraDeviceId={primaryActiveDeviceId}
              cameraLabel={primaryCameraLabel}
              onCalibrationComplete={handleMonocularCalibrationImport}
            />

            <MonocularCalibrationManager
              calibration={monocularCalibration}
              fileName={monocularCalibrationFileName}
              cameraDeviceId={primaryActiveDeviceId}
              cameraLabel={primaryCameraLabel}
              cameraWidth={cameraImageWidth}
              cameraHeight={Math.round(cameraImageWidth / cameraAspectRatio)}
              onImport={handleMonocularCalibrationImport}
              onClear={handleMonocularCalibrationClear}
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


            <div className="settings-group-heading">
              <span className="eyebrow">
                PALM DEPTH
              </span>
              <h3>Palm Distance &amp; Depth Settings</h3>
            </div>

            <div className="diagnostics-panel">
              <div className="panel-heading">
                <div>
                  <span className="eyebrow">TRACKING OUTPUT</span>
                  <h3>Depth Diagnostics · Left / Right hand</h3>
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
                  value={pair((h) => format(h.palmWidth))}
                  description="Pixels between palm landmarks"
                />

                <Metric
                  label="Index X"
                  value={pair((h) => format(h.x, 3))}
                  description="Normalized image coordinate"
                />

                <Metric
                  label="Index Y"
                  value={pair((h) => format(h.y, 3))}
                  description="Normalized image coordinate"
                />

                <Metric
                  label="Raw Depth"
                  value={pair((h) => h.rawDepth === null ? "--" : `${format(h.rawDepth, 1)} cm`)}
                  description="Unfiltered estimate"
                />

                <Metric
                  label="Filtered Depth"
                  value={pair((h) => h.filteredDepth === null ? "--" : `${format(h.filteredDepth, 1)} cm`)}
                  description="Smoothed camera-relative estimate"
                />

                <Metric
                  label="Image Z"
                  value={pair((h) => format(h.imageZ, 3))}
                  description="Relative landmark depth"
                />

                <Metric
                  label="Hand-relative Z"
                  value={pair((h) => format(h.worldZ, 3))}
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
                  value={pair((h) => h.palmPoseConfidence === null ? "--" : `${(h.palmPoseConfidence * 100).toFixed(0)}%`)}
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
                  value={pair((h) => h.filteredDepth === null ? "--" : `${format(h.filteredDepth, 1)} cm`)}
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

            <PalmCalibrationWizard
              cameraActive={status === "running"}
              handDetected={debug.detected}
              recentWidthsRef={recentWidthsRef}
              initialSamples={samples}
              initialPalmSpanCm={physicalPalmSpanCm}
              onComplete={handleAutomaticCalibrationComplete}
              onReset={resetCalibration}
            />


            <div className="settings-group-heading">
              <span className="eyebrow">
                STEREO VISION
              </span>
              <h3>Dual Camera Configuration</h3>
              <p>
                Stereo calibration and dual-camera reconstruction settings.
              </p>
            </div>

            <DualCameraPanel refreshCameraDevices={refreshCameraDevices}
              status={status} primaryCameraId={primaryCameraId} setPrimaryCameraId={setPrimaryCameraId}
              cameraDevices={cameraDevices}
              primaryCameraLabel={primaryCameraLabel} primaryReportedFps={primaryReportedFps}
              secondaryStatus={secondaryStatus} secondaryCameraId={secondaryCameraId}
              setSecondaryCameraId={setSecondaryCameraId}
              secondaryPreviewMirrored={secondaryPreviewMirrored}
              setSecondaryPreviewMirrored={setSecondaryPreviewMirrored}
              secondaryCameraLabel={secondaryCameraLabel}
              startSecondaryCamera={startSecondaryCamera}
              primaryActiveDeviceId={primaryActiveDeviceId}
              stopSecondaryCamera={stopSecondaryCamera} secondaryMetrics={secondaryMetrics}
              secondaryHandDetected={secondaryHandDetected}
              secondaryDelegate={secondaryDelegate} />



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

            <StereoRuntimePanel
              stereoCalibration={stereoCalibration}
              stereoCalibrationFileInputRef={stereoCalibrationFileInputRef}
              handleStereoCalibrationFile={handleStereoCalibrationFile}
              stereoCalibrationFileName={stereoCalibrationFileName}
              stereoCalibrationError={stereoCalibrationError}
              spatialInputMode={spatialInputMode}
              setSpatialInputMode={setSpatialInputMode}
              stereoFilterRef={stereoFilterRef}
              spatialFilterRef={spatialFilterRef}
              lastStereoPairKeyRef={lastStereoPairKeyRef}
              setStereoSpatialPoint={setStereoSpatialPoint}
              stereoSpatialPoint={stereoSpatialPoint}
              stereoDiagnostics={stereoDiagnostics}
            />

            <section
              className="calibration-panel"
              style={{
                marginBottom: 14,
                border: "1px solid rgba(168, 85, 247, 0.35)",
                background: "linear-gradient(145deg, #17152b, #101827)",
              }}
            >
              <div className="calibration-heading">
                <div>
                  <span className="eyebrow" style={{ color: "#c4b5fd" }}>
                    ADVANCED / OPT-IN
                  </span>
                  <h3>Experimental Features</h3>
                  <p>
                    Optional features that are still being tested. They may have
                    performance limitations or inconsistent results.
                  </p>
                </div>
                <span className="detection-pill">EXPERIMENTAL</span>
              </div>

              <label
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  padding: 12,
                  marginTop: 12,
                  background: "#111d30",
                  border: "1px solid #35445d",
                  borderRadius: 9,
                }}
              >
                <span>
                  <strong style={{ display: "block", fontSize: 12 }}>
                    Enable experimental features
                  </strong>
                  <small style={{ color: "#91a1b6", fontSize: 10 }}>
                    Master switch for all experimental functionality
                  </small>
                </span>

                <input
                  type="checkbox"
                  checked={experimentalFeatures.enabled}
                  onChange={(event) =>
                    updateExperimentalFeature({
                      enabled: event.target.checked,
                    })
                  }
                  style={{ width: 18, height: 18, accentColor: "#a78bfa" }}
                />
              </label>


              <label
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  padding: 12,
                  marginTop: 9,
                  background: "#111d30",
                  border: "1px solid #a78bfa",
                  borderRadius: 9,
                }}
              >
                <span>
                  <strong style={{ display: "block", fontSize: 11 }}>
                    Calibrated camera tracking
                  </strong>

                  <small style={{ color: "#91a1b6", fontSize: 9 }}>
                    Apply monocular camera intrinsics and lens-distortion correction
                    during runtime tracking.
                  </small>

                  <small
                    style={{
                      display: "block",
                      color: "#c4b5fd",
                      fontSize: 9,
                      marginTop: 4,
                    }}
                  >
                    Experimental · May affect tracking accuracy
                  </small>
                </span>

                <input
                  type="checkbox"
                  checked={experimentalFeatures.calibratedTracking}
                  onChange={(event) =>
                    updateExperimentalFeature({
                      calibratedTracking: event.target.checked,
                    })
                  }
                  style={{
                    width: 18,
                    height: 18,
                    accentColor: "#a78bfa",
                    flexShrink: 0,
                  }}
                />
              </label>


              <div style={{ opacity: experimentalFeatures.enabled ? 1 : 0.48 }}>
                <label
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 12,
                    padding: 12,
                    marginTop: 9,
                    background: "#111d30",
                    border: "1px solid #293a50",
                    borderRadius: 9,
                  }}
                >
                  <span>
                    <strong style={{ display: "block", fontSize: 11 }}>
                      Person-aware occlusion
                    </strong>
                    <small style={{ color: "#91a1b6", fontSize: 9 }}>
                      Hide virtual objects behind detected people
                    </small>
                    <small style={{ display: "block", color: "#c4b5fd", fontSize: 9, marginTop: 4 }}>
                      Experimental · May affect performance
                    </small>
                  </span>

                  <input
                    type="checkbox"
                    checked={experimentalFeatures.personOcclusion}
                    disabled={!experimentalFeatures.enabled}
                    onChange={(event) =>
                      updateExperimentalFeature({
                        personOcclusion: event.target.checked,
                      })
                    }
                    style={{ width: 18, height: 18, accentColor: "#a78bfa" }}
                  />
                </label>

                <div
                  style={{
                    padding: 12,
                    marginTop: 9,
                    background: "#111d30",
                    border: "1px solid #293a50",
                    borderRadius: 9,
                    opacity: 0.65,
                  }}
                >

                  <label
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 12,
                      padding: 12,
                      marginTop: 9,
                      background: "#111d30",
                      border: "1px solid #293a50",
                      borderRadius: 9,
                    }}
                  >
                    <span>
                      <strong style={{ display: "block", fontSize: 11 }}>
                        Depth estimation preview
                      </strong>
                      <small style={{ color: "#91a1b6", fontSize: 9 }}>
                        Generate a live relative-depth map from the camera
                      </small>
                      <small
                        style={{
                          display: "block",
                          color: "#c4b5fd",
                          fontSize: 9,
                          marginTop: 4,
                        }}
                      >
                        Experimental · Requires model download
                      </small>
                    </span>

                    <input
                      type="checkbox"
                      checked={experimentalFeatures.depthPreview}
                      disabled={!experimentalFeatures.enabled}
                      onChange={(event) =>
                        updateExperimentalFeature({
                          depthPreview: event.target.checked,
                        })
                      }
                      style={{
                        width: 18,
                        height: 18,
                        accentColor: "#a78bfa",
                      }}
                    />
                  </label>

                  <ExperimentalDepthPreview
                    videoRef={videoRef}
                    depthFrameRef={depthFrameRef}
                    enabled={
                      experimentalFeatures.enabled &&
                      experimentalFeatures.depthPreview &&
                      status === "running"
                    }
                  />

                  <div
                    style={{
                      padding: 12,
                      marginTop: 9,
                      background: "#111d30",
                      border: "1px solid #293a50",
                      borderRadius: 9,
                      opacity: 0.65,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        gap: 8,
                      }}
                    >
                      <strong style={{ fontSize: 11 }}>
                        Depth-aware occlusion
                      </strong>
                      <span className="detection-pill">COMING SOON</span>
                    </div>

                    <small
                      style={{
                        display: "block",
                        color: "#91a1b6",
                        fontSize: 9,
                        marginTop: 5,
                      }}
                    >
                      Use depth estimates to hide virtual objects behind real-world
                      surfaces. This will be implemented after depth-map validation.
                    </small>
                  </div>

                  <small style={{ display: "block", color: "#91a1b6", fontSize: 9, marginTop: 5 }}>
                    Estimate real-world scene depth to hide virtual objects behind
                    desks, chairs, walls, and other surfaces.
                  </small>
                </div>
              </div>

              <div
                style={{
                  marginTop: 12,
                  paddingTop: 12,
                  borderTop: "1px solid #35455c",
                  opacity: experimentalFeatures.enabled ? 1 : 0.45,
                  pointerEvents: experimentalFeatures.enabled
                    ? "auto"
                    : "none",
                }}
              >
                <PersonLayerSettings
                  selectedSceneObject={selectedSceneObject}
                  updateSceneObject={updateSceneObject}
                />
              </div>

              <button
                type="button"
                className="secondary-button"
                onClick={() =>
                  setExperimentalFeatures({ ...DEFAULT_EXPERIMENTAL_FEATURES })
                }
                style={{ width: "100%", marginTop: 12, fontSize: 10 }}
              >
                Reset experimental preferences
              </button>
            </section>

          </div>
        </aside>
      </section>
    </main>
  );
}

export default App;
