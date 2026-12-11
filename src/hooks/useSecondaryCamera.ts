import { useCallback, useRef, type Dispatch, type MutableRefObject, type RefObject, type SetStateAction } from "react";
import type { HandLandmarker } from "@mediapipe/tasks-vision";
import { drawHand } from "../utils/handGeometry";
import {
  attachCameraStream,
  clearCameraCanvas,
  detachCameraVideo,
  requestCameraStream,
  stopCameraStream,
} from "../utils/cameraResources";
import { createHandLandmarker, type InferenceDelegate } from "../vision/handLandmarker";
import { OneEuroFilter3D, type SpatialPoint } from "../vision/spatialMapping";
import type { PixelObservation } from "../vision/stereoReconstruction";
import type { CameraStreamMetrics, Status } from "../types/app.types";

type SecondaryCameraOptions = {
  secondaryVideoRef: RefObject<HTMLVideoElement | null>;
  secondaryLandmarkCanvasRef: RefObject<HTMLCanvasElement | null>;
  secondaryLandmarkerRef: MutableRefObject<HandLandmarker | null>;
  secondaryStreamRef: MutableRefObject<MediaStream | null>;
  secondaryRafRef: MutableRefObject<number | null>;
  secondaryLatestFrameAtRef: MutableRefObject<number | null>;
  secondaryStereoTipRef: MutableRefObject<PixelObservation | null>;
  primaryLatestFrameAtRef: MutableRefObject<number | null>;
  stereoFilterRef: MutableRefObject<OneEuroFilter3D>;
  lastStereoPairKeyRef: MutableRefObject<string>;
  secondaryCameraId: string;
  primaryCameraId: string;
  primaryActiveDeviceIdRef: MutableRefObject<string>;
  secondaryStatus: Status;
  setSecondaryStatus: Dispatch<SetStateAction<Status>>;
  setSecondaryError: Dispatch<SetStateAction<string>>;
  setSecondaryCameraLabel: Dispatch<SetStateAction<string>>;
  setSecondaryMetrics: Dispatch<SetStateAction<CameraStreamMetrics>>;
  setSecondaryDelegate: Dispatch<SetStateAction<InferenceDelegate | null>>;
  setSecondaryHandDetected: Dispatch<SetStateAction<boolean>>;
  setStereoSpatialPoint: Dispatch<SetStateAction<SpatialPoint | null>>;
  updateStereoPoint: () => void;
  initialCameraMetrics: CameraStreamMetrics;
};

export function useSecondaryCamera({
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
  initialCameraMetrics,
}: SecondaryCameraOptions) {
  // FIX: session guard. Each start/stop bumps this so an in-flight startup
  // (permission, video attach, MediaPipe init) aborts if Camera 2 was stopped.
  const sessionRef = useRef(0);

  const stopSecondaryCamera = useCallback(() => {
    sessionRef.current++;
    if (secondaryRafRef.current !== null) {
      cancelAnimationFrame(secondaryRafRef.current);
      secondaryRafRef.current = null;
    }

    const previousStream = secondaryStreamRef.current;
    secondaryStreamRef.current = null;

    secondaryLandmarkerRef.current?.close();
    secondaryLandmarkerRef.current = null;

    stopCameraStream(previousStream);

    detachCameraVideo(secondaryVideoRef.current, true);
    clearCameraCanvas(secondaryLandmarkCanvasRef.current);

    secondaryLatestFrameAtRef.current = null;
    secondaryStereoTipRef.current = null;
    stereoFilterRef.current.reset();
    lastStereoPairKeyRef.current = "";
    setStereoSpatialPoint(null);

    setSecondaryCameraLabel("");
    setSecondaryMetrics(initialCameraMetrics);
    setSecondaryDelegate(null);
    setSecondaryHandDetected(false);
    setSecondaryError("");
    setSecondaryStatus("idle");
  }, [
    secondaryRafRef,
    secondaryStreamRef,
    secondaryLandmarkerRef,
    secondaryVideoRef,
    secondaryLandmarkCanvasRef,
    secondaryLatestFrameAtRef,
    secondaryStereoTipRef,
    stereoFilterRef,
    lastStereoPairKeyRef,
    setStereoSpatialPoint,
    setSecondaryCameraLabel,
    setSecondaryMetrics,
    initialCameraMetrics,
    setSecondaryDelegate,
    setSecondaryHandDetected,
    setSecondaryError,
    setSecondaryStatus,
  ]);

  const startSecondaryCamera = useCallback(async () => {
    if (secondaryStatus === "starting" || secondaryStatus === "running") return;

    const session = ++sessionRef.current;
    const cancelled = () => sessionRef.current !== session;
    let pendingStream: MediaStream | null = null;

    try {
      setSecondaryError("");

      if (!secondaryCameraId) {
        throw new Error("Select the secondary camera first.");
      }

      if (
        secondaryCameraId === primaryCameraId ||
        secondaryCameraId === primaryActiveDeviceIdRef.current
      ) {
        throw new Error("Primary and secondary cameras must be different devices.");
      }

      setSecondaryStatus("starting");

      const stream = await requestCameraStream({
        audio: false,
        video: {
          deviceId: { exact: secondaryCameraId },
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30, max: 30 },
        },
      });

      if (cancelled()) {
        stopCameraStream(stream);
        return;
      }

      pendingStream = stream;
      secondaryStreamRef.current = stream;

      const video = await attachCameraStream(
        secondaryVideoRef.current,
        stream,
        "Secondary video element not found.",
      );

      if (cancelled()) {
        stopCameraStream(stream);
        return;
      }

      const track = stream.getVideoTracks()[0];
      const settings = track.getSettings();

      // Camera 2 prefers CPU to avoid competing with Camera 1 GPU inference.
      const initialized = await createHandLandmarker("CPU");

      if (cancelled()) {
        initialized.landmarker.close();
        stopCameraStream(stream);
        return;
      }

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
      const inferenceInterval = 100;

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
            const result = secondaryLandmarkerRef.current?.detectForVideo(video, now);
            lastInferenceAt = now;

            if (result) {
              inferenceCount++;
              const hand = result.landmarks?.[0];
              const overlay = secondaryLandmarkCanvasRef.current;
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
                  ctx?.clearRect(0, 0, overlay.width, overlay.height);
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
          const observedFps = (frameCount * 1000) / elapsed;
          const inferenceFps = (inferenceCount * 1000) / elapsed;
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

        secondaryRafRef.current = requestAnimationFrame(processSecondaryFrame);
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
        { once: true },
      );

      console.log("Secondary camera:", track.label);
      console.log("Secondary settings:", settings);
      console.log("Secondary inference delegate:", initialized.delegate);
    } catch (cause) {
      if (cancelled()) {
        // Stopped mid-startup: release anything still held, report nothing.
        stopCameraStream(pendingStream);
        return;
      }
      stopSecondaryCamera();
      const message = cause instanceof Error ? cause.message : String(cause);
      setSecondaryError(message);
      setSecondaryStatus("error");
    }
  }, [
    secondaryStatus,
    secondaryCameraId,
    primaryCameraId,
    primaryActiveDeviceIdRef,
    secondaryStreamRef,
    secondaryVideoRef,
    secondaryLandmarkCanvasRef,
    secondaryLandmarkerRef,
    secondaryLatestFrameAtRef,
    secondaryStereoTipRef,
    primaryLatestFrameAtRef,
    secondaryRafRef,
    setSecondaryError,
    setSecondaryStatus,
    setSecondaryDelegate,
    setSecondaryCameraLabel,
    setSecondaryMetrics,
    setSecondaryHandDetected,
    updateStereoPoint,
    stopSecondaryCamera,
  ]);

  return { startSecondaryCamera, stopSecondaryCamera };
}
