import { useCallback, useRef, type Dispatch, type MutableRefObject, type RefObject, type SetStateAction } from "react";
import type { HandLandmarker, NormalizedLandmark } from "@mediapipe/tasks-vision";
import type { DebugData, GrabbedObjectInfo, ObjectGestureState, Status, WidthReading } from "../types/app.types";
import { createObjectGestureState } from "../types/app.types";
import { INITIAL_DEBUG } from "../config/appConfig";
import { drawHand, estimateTrackedHandPoint, type WorldHandLandmark } from "../utils/handGeometry";
import { detachCameraVideo, attachCameraStream, requestCameraStream, stopCameraStream } from "../utils/cameraResources";
import {
  estimateDepthCm,
  estimatePalmPoseConfidence,
  getPalmLengthPx,
  getPalmWidthPx,
  median,
  type DepthCalibration,
} from "../vision/depthCalibration";
import { createHandLandmarker } from "../vision/handLandmarker";
import {
  projectToCameraSpace,
  estimateFingertipDepthCm,
  OneEuroFilter3D,
  type SpatialPoint,
} from "../vision/spatialMapping";
import { findSpatialObjectAtImagePoint } from "../vision/spatialHitTest";
import type { PixelObservation, StereoCalibration } from "../vision/stereoReconstruction";
import type { SpatialSceneObject } from "../vision/spatialScene";
import type { SpatialHandPosition } from "../vision/SpatialPreview";
import type { TwoHandGestureState } from "./useSpatialInteraction";

import type { MonocularCalibration } from "../vision/monocularCalibration";

import {
  scaleCameraIntrinsics,
  type CameraIntrinsics,
} from "../vision/cameraGeometry";

type PrimaryCameraOptions = {
  backgroundPixelsRef: MutableRefObject<Uint8ClampedArray | null>;
  calculateBackgroundDifference: (video: HTMLVideoElement) => number | null;
  calibrationRef: MutableRefObject<DepthCalibration | null>;
  filteredDepthRef: MutableRefObject<number | null>;
  focalLengthPxRef: MutableRefObject<number | null>;
  handSpatialFiltersRef: MutableRefObject<OneEuroFilter3D[]>;
  monocularCalibrationRef: MutableRefObject<MonocularCalibration | null>;
  calibratedTrackingRef: MutableRefObject<boolean>;
  handleDrawingFrame: (
    hand: NormalizedLandmark[] | null,
    point: SpatialPoint | null,
    timestamp: number
  ) => boolean;
  handleSceneGesture: (
    point: SpatialPoint | null,
    landmarks: NormalizedLandmark[] | null,
    timestamp: number,
    handIndex?: 0 | 1,
    cameraIntrinsics?: CameraIntrinsics | null
  ) => void;
  handleTwoHandGesture: (first: NormalizedLandmark[] | null, second: NormalizedLandmark[] | null, timestamp: number, firstWorld: WorldHandLandmark[] | null, secondWorld: WorldHandLandmark[] | null, cameraIntrinsics?: CameraIntrinsics | null) => boolean;
  horizontalFovDeg: number;
  hoveredObjectIdsByHandRef: MutableRefObject<[string | null, string | null]>;
  landmarkCanvasRef: RefObject<HTMLCanvasElement | null>;
  lastStereoPairKeyRef: MutableRefObject<string>;
  landmarkerRef: MutableRefObject<HandLandmarker | null>;
  objectGestureRef: MutableRefObject<[ObjectGestureState, ObjectGestureState]>;
  primaryActiveDeviceIdRef: MutableRefObject<string>;
  primaryCameraId: string;
  primaryHandLandmarksRef: MutableRefObject<NormalizedLandmark[] | null>;
  primaryLatestFrameAtRef: MutableRefObject<number | null>;
  primaryStereoTipRef: MutableRefObject<PixelObservation | null>;
  rafRef: MutableRefObject<number | null>;
  recentWidthsRef: MutableRefObject<WidthReading[]>;
  refreshCameraDevices: () => Promise<void>;
  sceneObjectsRef: MutableRefObject<SpatialSceneObject[]>;
  setBackgroundCaptured: Dispatch<SetStateAction<boolean>>;
  setCameraAspectRatio: Dispatch<SetStateAction<number>>;
  setCameraImageWidth: Dispatch<SetStateAction<number>>;
  setDebug: Dispatch<SetStateAction<DebugData>>;
  setError: Dispatch<SetStateAction<string>>;
  setGrabFeedback: (next: GrabbedObjectInfo | null) => void;
  setHoveredObjectIdsByHand: Dispatch<SetStateAction<[string | null, string | null]>>;
  setPrimaryActiveDeviceId: Dispatch<SetStateAction<string>>;
  setPrimaryCameraLabel: Dispatch<SetStateAction<string>>;
  setPrimaryReportedFps: Dispatch<SetStateAction<number | null>>;
  setSpatialHandPositions: Dispatch<SetStateAction<SpatialHandPosition[]>>;
  setSpatialPoint: Dispatch<SetStateAction<SpatialPoint | null>>;
  setStatus: Dispatch<SetStateAction<Status>>;
  setStereoSpatialPoint: Dispatch<SetStateAction<SpatialPoint | null>>;
  setTwoHandActive: Dispatch<SetStateAction<boolean>>;
  setTwoHandStatus: Dispatch<SetStateAction<string>>;
  spatialFilterRef: MutableRefObject<OneEuroFilter3D>;
  spatialInputModeRef: MutableRefObject<"monocular" | "stereo">;
  status: Status;
  stereoCalibrationRef: MutableRefObject<StereoCalibration | null>;
  stereoFilterRef: MutableRefObject<OneEuroFilter3D>;
  streamRef: MutableRefObject<MediaStream | null>;
  twoHandGestureRef: MutableRefObject<TwoHandGestureState>;
  twoHandStatusRef: MutableRefObject<string>;
  updateHandHoverTargets: (targets: [string | null, string | null]) => void;
  updateStereoPoint: () => void;
  videoRef: RefObject<HTMLVideoElement | null>;
};

/** Owns primary camera streaming, inference, gesture dispatch and cleanup. */
export function usePrimaryCamera({
  backgroundPixelsRef,
  calculateBackgroundDifference,
  calibrationRef,
  filteredDepthRef,
  focalLengthPxRef,
  handSpatialFiltersRef,
  monocularCalibrationRef,
  handleDrawingFrame,
  handleSceneGesture,
  handleTwoHandGesture,
  horizontalFovDeg,
  hoveredObjectIdsByHandRef,
  landmarkCanvasRef,
  lastStereoPairKeyRef,
  landmarkerRef,
  objectGestureRef,
  primaryActiveDeviceIdRef,
  primaryCameraId,
  primaryHandLandmarksRef,
  primaryLatestFrameAtRef,
  primaryStereoTipRef,
  rafRef,
  recentWidthsRef,
  refreshCameraDevices,
  sceneObjectsRef,
  setBackgroundCaptured,
  setCameraAspectRatio,
  setCameraImageWidth,
  setDebug,
  setError,
  setGrabFeedback,
  setHoveredObjectIdsByHand,
  setPrimaryActiveDeviceId,
  setPrimaryCameraLabel,
  setPrimaryReportedFps,
  setSpatialHandPositions,
  setSpatialPoint,
  setStatus,
  setStereoSpatialPoint,
  setTwoHandActive,
  setTwoHandStatus,
  spatialFilterRef,
  spatialInputModeRef,
  status,
  stereoCalibrationRef,
  stereoFilterRef,
  streamRef,
  twoHandGestureRef,
  twoHandStatusRef,
  updateHandHoverTargets,
  updateStereoPoint,
  calibratedTrackingRef,
  videoRef,
}: PrimaryCameraOptions) {
  // FIX: identifies the current camera session. startCamera() awaits several
  // slow steps (permission prompt, video start, model load). If Stop was
  // pressed (or Start pressed twice) meanwhile, the old session used to keep
  // going: leaking the stream/landmarker and even re-enabling "running".
  const runIdRef = useRef(0);

  const stopCamera = useCallback(() => {
    runIdRef.current++;

    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    landmarkerRef.current?.close();
    landmarkerRef.current = null;

    stopCameraStream(streamRef.current);
    streamRef.current = null;
    primaryActiveDeviceIdRef.current = "";
    setPrimaryActiveDeviceId("");
    primaryLatestFrameAtRef.current = null;

    setPrimaryCameraLabel("");
    setPrimaryReportedFps(null);

    detachCameraVideo(videoRef.current);

    recentWidthsRef.current = [];
    filteredDepthRef.current = null;
    backgroundPixelsRef.current = null;
    spatialFilterRef.current.reset();

    primaryStereoTipRef.current = null;

    // Reset both independent single-hand controllers.
    objectGestureRef.current = [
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
  }, [
    backgroundPixelsRef,
    filteredDepthRef,
    handSpatialFiltersRef,
    hoveredObjectIdsByHandRef,
    landmarkerRef,
    lastStereoPairKeyRef,
    objectGestureRef,
    primaryActiveDeviceIdRef,
    primaryLatestFrameAtRef,
    primaryStereoTipRef,
    rafRef,
    recentWidthsRef,
    setBackgroundCaptured,
    setDebug,
    setGrabFeedback,
    setHoveredObjectIdsByHand,
    setPrimaryActiveDeviceId,
    setPrimaryCameraLabel,
    setPrimaryReportedFps,
    setSpatialHandPositions,
    setSpatialPoint,
    setStatus,
    setStereoSpatialPoint,
    setTwoHandActive,
    setTwoHandStatus,
    spatialFilterRef,
    stereoFilterRef,
    streamRef,
    twoHandGestureRef,
    twoHandStatusRef,
    videoRef,
  ]);

  const startCamera = useCallback(async () => {
    if (status === "starting" || status === "running") return;

    const runId = ++runIdRef.current;
    const isCancelled = () => runIdRef.current !== runId;

    try {
      setError("");
      setStatus("starting");

      const videoConstraints = {
        frameRate: { ideal: 30, max: 30 },

        deviceId: primaryCameraId
          ? { exact: primaryCameraId }
          : undefined,

        facingMode: primaryCameraId
          ? undefined
          : "user",
      };

      const stream = await requestCameraStream({
        audio: false,
        video: videoConstraints,
      });

      if (isCancelled()) {
        stopCameraStream(stream);
        return;
      }

      // Inspect the actual camera stream.
      const videoTrack = stream.getVideoTracks()[0];

      try {
        const capabilities = videoTrack.getCapabilities();

        const maxWidth = capabilities.width?.max;
        const maxHeight = capabilities.height?.max;

        if (maxWidth && maxHeight) {
          // IMPROVEMENT: cap the resolution at 1280x720. Requesting the
          // camera's absolute maximum (often 4K) makes every frame upload
          // and hand-inference far slower with no tracking benefit, which
          // lowers FPS and adds input lag. The aspect ratio is preserved.
          const scale = Math.min(
            1,
            1280 / maxWidth,
            720 / maxHeight
          );

          await videoTrack.applyConstraints({
            width: { ideal: Math.round(maxWidth * scale) },
            height: { ideal: Math.round(maxHeight * scale) },
            frameRate: { ideal: 30, max: 30 },
          });
        }
      } catch (error) {
        console.warn(
          "[SpatialSketch] Maximum camera resolution unavailable. Using current stream:",
          error
        );
      }

      const primarySettings = videoTrack.getSettings();

      console.log("Actual camera resolution:", {
        width: primarySettings.width,
        height: primarySettings.height,
        frameRate: primarySettings.frameRate,
      });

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

      const video = await attachCameraStream(
        videoRef.current,
        stream,
        "Video element not found.",
      );

      if (isCancelled()) return;

      const actualWidth = video.videoWidth || 640;
      const actualHeight = video.videoHeight || 480;

      setCameraImageWidth(actualWidth);

      setCameraAspectRatio(
        actualWidth / actualHeight
      );

      const initialized = await createHandLandmarker("GPU", 2);

      if (isCancelled()) {
        initialized.landmarker.close();
        return;
      }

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

      const processFrameBody = () => {
        const now = performance.now();

        // FIX: requestAnimationFrame ticks every ~16.7 ms, so requiring a
        // full 33.3 ms gap often skipped a tick and silently dropped the
        // loop to ~20 FPS. A 4 ms tolerance keeps it at a steady 30 FPS.
        if (
          video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
          video.currentTime !== lastVideoTime &&
          now - lastDetectionAt >= targetInterval - 4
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
            .map((landmarks, originalIndex) => {
              // The model receives the original, unmirrored video frame.
              // Correct the handedness labels for this input orientation.
              const modelHandedness =
                result?.handedness?.[originalIndex]?.[0]?.categoryName;

              const physicalHandedness =
                modelHandedness === "Left"
                  ? "Right"
                  : modelHandedness === "Right"
                    ? "Left"
                    : null;

              return {
                landmarks,

                worldLandmarks:
                  result?.worldLandmarks?.[originalIndex] ?? null,

                handedness: physicalHandedness,
              };
            })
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


          const monocular = monocularCalibrationRef.current;

          const monocularMatches =
            monocular !== null &&
            (
              !monocular.cameraDeviceId ||
              monocular.cameraDeviceId === primaryActiveDeviceIdRef.current
            ) &&
            Math.abs(
              monocular.imageWidth / monocular.imageHeight -
              video.videoWidth / video.videoHeight
            ) < 0.015;

          // Monocular calibration is only applied when explicitly enabled.
          const useMonocularCalibration =
            calibratedTrackingRef.current &&
            monocularMatches;

          const stereo = stereoCalibrationRef.current;

          const rawIntrinsics: CameraIntrinsics | null =
            stereo
              ? {
                fx: stereo.camera1.matrix[0][0],
                fy: stereo.camera1.matrix[1][1],
                cx: stereo.camera1.matrix[0][2],
                cy: stereo.camera1.matrix[1][2],
                skew: stereo.camera1.matrix[0][1] ?? 0,
                distortion: stereo.camera1.distortion,
              }
              : useMonocularCalibration && monocular
                ? {
                  fx: monocular.focalLengthPx.fx,
                  fy: monocular.focalLengthPx.fy,
                  cx: monocular.principalPointPx.cx,
                  cy: monocular.principalPointPx.cy,
                  skew: monocular.cameraMatrix[0][1] ?? 0,
                  distortion: monocular.distortionCoefficients,
                }
                : null;

          const calibrationWidth =
            stereo?.imageWidth ??
            (useMonocularCalibration && monocular
              ? monocular.imageWidth
              : video.videoWidth);

          const calibrationHeight =
            stereo?.imageHeight ??
            (useMonocularCalibration && monocular
              ? monocular.imageHeight
              : video.videoHeight);

          const activeIntrinsics: CameraIntrinsics | null =
            rawIntrinsics
              ? scaleCameraIntrinsics(
                rawIntrinsics,
                calibrationWidth,
                calibrationHeight,
                video.videoWidth,
                video.videoHeight
              )
              : null;


          const cameraMatrix =
            stereo?.camera1.matrix ?? null;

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
              cameraIntrinsics: activeIntrinsics,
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
                activeIntrinsics?.fx ?? focalLengthPxRef.current,
                horizontalFovDeg,
                handSpatialFiltersRef.current[index],
                now,
                activeIntrinsics,
                detectedWorldHands[index]
              )
            );

          // Reset filters when the corresponding hand disappears.
          if (!detectedHands[0]) {
            handSpatialFiltersRef.current[0].reset();
          }

          if (!detectedHands[1]) {
            handSpatialFiltersRef.current[1].reset();
          }

          // --------------------------------------------------
          // 3D DRAWING INPUT
          // --------------------------------------------------

          // Drawing is controlled by the user's anatomical right hand.
          // Keep the existing camera-X sorting for other gesture systems.

          const detectedRightHandIndex =
            detectedHandEntries.findIndex(
              (entry) => entry.handedness === "Right"
            );

          // When only one hand is present, use it as a fallback
          // in case the handedness classifier has no result.
          const drawingHandIndex =
            detectedRightHandIndex >= 0
              ? detectedRightHandIndex
              : detectedHandEntries.length === 1
                ? 0
                : -1;

          const drawingHand =
            drawingHandIndex >= 0
              ? detectedHands[drawingHandIndex] ?? null
              : null;

          const drawingBasePoint =
            drawingHandIndex >= 0
              ? handSpatialPoints[drawingHandIndex] ?? null
              : null;

          // Use the midpoint between thumb and index fingertip.
          // This matches the pinch interaction anchor.

          const drawingPoint = drawingHand
            ? projectToCameraSpace({
              normalizedX:
                (drawingHand[4].x + drawingHand[8].x) / 2,

              normalizedY:
                (drawingHand[4].y + drawingHand[8].y) / 2,

              // Use tracked depth when available.
              // Otherwise use a default 60 cm drawing plane.
              depthCm:
                (drawingBasePoint?.z ?? 0.6) * 100,

              imageWidth: video.videoWidth,
              imageHeight: video.videoHeight,

              focalLengthPx:
                activeIntrinsics?.fx ??
                focalLengthPxRef.current,

              horizontalFovDeg,
              mirrorX: true,

              cameraIntrinsics: activeIntrinsics,
            })
            : null;

          // Returns true whenever the drawing toolbar or a drawing
          // tool is active. Normal object gestures are then blocked.

          const drawingModeActive =
            spatialInputModeRef.current === "monocular"
              ? handleDrawingFrame(
                drawingHand,
                drawingPoint,
                now
              )
              : false;

          // --------------------------------------------------
          // EXISTING TWO-HAND OBJECT INTERACTION
          // --------------------------------------------------

          // Do not allow two-hand object manipulation to conflict
          // with the drawing system.

          const twoHandGestureActive = drawingModeActive
            ? false
            : handleTwoHandGesture(
              detectedHands[0] ?? null,
              detectedHands[1] ?? null,
              now,
              detectedWorldHands[0] ?? null,
              detectedWorldHands[1] ?? null,
              activeIntrinsics
            );

          // --------------------------------------------------
          // INDEPENDENT SINGLE-HAND OBJECT INTERACTION
          // --------------------------------------------------

          if (
            spatialInputModeRef.current === "monocular" &&
            !twoHandGestureActive &&
            !drawingModeActive
          ) {
            const handIndices = [0, 1] as const;

            handIndices.forEach((handIndex) => {
              handleSceneGesture(
                handSpatialPoints[handIndex] ?? null,
                detectedHands[handIndex] ?? null,
                now,
                handIndex,
                activeIntrinsics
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
                    objectGestureRef.current[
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
                  objectGestureRef.current[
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

              // Use the median of the latest seven readings.
              // This suppresses individual landmark detection spikes.
              const stableReadings = recentWidthsRef.current.slice(-7);

              const stablePalmWidth = median(
                stableReadings.map((item) => item.width)
              );

              const stablePalmLength = median(
                stableReadings.map((item) => item.length)
              );

              if (activeCalibration && stableReadings.length >= 3) {
                rawDepth = estimateDepthCm(
                  stablePalmWidth,
                  activeCalibration,
                  stablePalmLength
                );

                palmPoseConfidence = estimatePalmPoseConfidence(
                  stablePalmWidth,
                  stablePalmLength,
                  activeCalibration
                );

                if (
                  rawDepth !== null &&
                  palmPoseConfidence >= 0.45
                ) {
                  const previousDepth = filteredDepthRef.current;

                  // Reject sudden single-frame depth jumps.
                  const maxStepCm = 3.0;

                  const boundedDepth =
                    previousDepth === null
                      ? rawDepth
                      : previousDepth +
                      Math.max(
                        -maxStepCm,
                        Math.min(
                          maxStepCm,
                          rawDepth - previousDepth
                        )
                      );

                  // Confidence-dependent smoothing.
                  const alpha =
                    0.12 + 0.18 * palmPoseConfidence;

                  filteredDepth =
                    previousDepth === null
                      ? boundedDepth
                      : previousDepth +
                      alpha * (boundedDepth - previousDepth);

                  filteredDepthRef.current = filteredDepth;
                } else {
                  filteredDepth = filteredDepthRef.current;
                }
              }
            }

            let depthForProjection = filteredDepth;

            if (
              filteredDepth !== null &&
              palmPoseConfidence !== null &&
              palmPoseConfidence >= 0.60
            ) {
              const fingertipEstimate = estimateFingertipDepthCm(
                filteredDepth,
                detectedWorldHands[0] ?? undefined
              );

              if (fingertipEstimate) {
                // Reduce the influence of MediaPipe world-Z noise.
                const correction = Math.max(
                  -6,
                  Math.min(
                    6,
                    fingertipEstimate.offsetCm * 0.65
                  )
                );

                depthForProjection = Math.max(
                  10,
                  filteredDepth + correction
                );
              }
            }

            if (depthForProjection !== null) {
              const candidate = projectToCameraSpace({
                normalizedX: indexTip.x,
                normalizedY: indexTip.y,

                depthCm: depthForProjection,

                imageWidth: video.videoWidth,
                imageHeight: video.videoHeight,

                focalLengthPx:
                  activeIntrinsics?.fx ?? focalLengthPxRef.current,

                cameraIntrinsics: activeIntrinsics,

                horizontalFovDeg,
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

      };

      // FIX: an exception anywhere in a frame (for example in a gesture
      // handler) used to skip the requestAnimationFrame call and silently
      // kill hand tracking until the page was reloaded. Errors are now
      // logged and the loop keeps running.
      const processFrame = () => {
        if (isCancelled()) return;

        try {
          processFrameBody();
        } catch (frameError) {
          console.error("[SpatialSketch] Frame processing failed:", frameError);
        }

        rafRef.current = requestAnimationFrame(processFrame);
      };

      processFrame();
    } catch (cause) {
      if (isCancelled()) return;

      stopCamera();

      const message =
        cause instanceof Error ? cause.message : String(cause);

      setError(message);
      setStatus("error");
    }
  }, [
    calculateBackgroundDifference,
    calibratedTrackingRef,
    calibrationRef,
    filteredDepthRef,
    focalLengthPxRef,
    handSpatialFiltersRef,
    monocularCalibrationRef,
    handleDrawingFrame,
    handleSceneGesture,
    handleTwoHandGesture,
    horizontalFovDeg,
    hoveredObjectIdsByHandRef,
    landmarkCanvasRef,
    landmarkerRef,
    objectGestureRef,
    primaryActiveDeviceIdRef,
    primaryCameraId,
    primaryHandLandmarksRef,
    primaryLatestFrameAtRef,
    primaryStereoTipRef,
    rafRef,
    recentWidthsRef,
    refreshCameraDevices,
    sceneObjectsRef,
    setCameraAspectRatio,
    setCameraImageWidth,
    setDebug,
    setError,
    setPrimaryActiveDeviceId,
    setPrimaryCameraLabel,
    setPrimaryReportedFps,
    setSpatialHandPositions,
    setSpatialPoint,
    setStatus,
    spatialFilterRef,
    spatialInputModeRef,
    status,
    stereoCalibrationRef,
    stopCamera,
    streamRef,
    twoHandGestureRef,
    updateHandHoverTargets,
    updateStereoPoint,
    videoRef,
  ]);

  return { startCamera, stopCamera };
}