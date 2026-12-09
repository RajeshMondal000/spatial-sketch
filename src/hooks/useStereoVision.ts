import { useCallback, type Dispatch, type MutableRefObject, type SetStateAction } from "react";
import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import { INITIAL_STEREO_DIAGNOSTICS, STEREO_THRESHOLDS } from "../config/appConfig";
import type { StereoRuntimeDiagnostics } from "../types/app.types";
import { OneEuroFilter3D, type SpatialPoint } from "../vision/spatialMapping";
import { triangulateStereoPoint, type PixelObservation, type StereoCalibration } from "../vision/stereoReconstruction";

type StereoPointOptions = {
  calibrationRef: MutableRefObject<StereoCalibration | null>;
  primaryTipRef: MutableRefObject<PixelObservation | null>;
  secondaryTipRef: MutableRefObject<PixelObservation | null>;
  pairKeyRef: MutableRefObject<string>;
  filterRef: MutableRefObject<OneEuroFilter3D>;
  spatialInputModeRef: MutableRefObject<"monocular" | "stereo">;
  primaryHandLandmarksRef: MutableRefObject<NormalizedLandmark[] | null>;
  setPoint: Dispatch<SetStateAction<SpatialPoint | null>>;
  setDiagnostics: Dispatch<SetStateAction<StereoRuntimeDiagnostics>>;
  handleSceneGesture: (point: SpatialPoint | null, landmarks: NormalizedLandmark[] | null, timestamp: number, handIndex?: 0 | 1) => void;
};

/** Synchronizes the latest camera observations and updates the filtered stereo point. */
export function useStereoVision({
  calibrationRef, primaryTipRef, secondaryTipRef, pairKeyRef, filterRef,
  spatialInputModeRef, primaryHandLandmarksRef, setPoint, setDiagnostics,
  handleSceneGesture,
}: StereoPointOptions) {
  return useCallback(() => {
    const calibration = calibrationRef.current;
    if (!calibration) return;
    const primary = primaryTipRef.current;
    const secondary = secondaryTipRef.current;
    if (!primary || !secondary) {
      // FIX: in stereo mode the one-hand gesture was only ever updated from
      // an accepted triangulation, so when the hand left the image a grab
      // could stay active forever. Release it as soon as camera 1 loses the
      // hand (a hand that is merely missing from camera 2 keeps its grab).
      if (!primary && spatialInputModeRef.current === "stereo") {
        handleSceneGesture(null, null, performance.now(), 0);
      }

      setPoint(null);
      setDiagnostics({
        ...INITIAL_STEREO_DIAGNOSTICS,
        status: !primary ? "Waiting for Camera 1 hand" : "Waiting for Camera 2 hand",
      });
      pairKeyRef.current = "";
      filterRef.current.reset();
      return;
    }

    // Software processing timestamps approximate pair synchronization; they are not exposure timestamps.
    const pairSkewMs = Math.abs(primary.timestamp - secondary.timestamp);
    if (pairSkewMs > STEREO_THRESHOLDS.maxPairSkewMs) {
      setDiagnostics(previous => ({ ...previous, status: "Waiting for a synchronized pair", pairSkewMs }));
      return;
    }
    const pairKey = `${primary.timestamp.toFixed(2)}:${secondary.timestamp.toFixed(2)}`;
    if (pairKey === pairKeyRef.current) return;
    pairKeyRef.current = pairKey;

    const result = triangulateStereoPoint(calibration, primary, secondary);
    if (!result) {
      setPoint(null);
      setDiagnostics({ status: "Triangulation failed", pairSkewMs, rayGapMm: null, reprojectionErrorPx: null, depthCm: null });
      filterRef.current.reset();
      return;
    }
    const depthMm = result.depthMm;
    const accepted = result.rayGapMm <= STEREO_THRESHOLDS.maxRayGapMm &&
      result.reprojectionErrorPx <= STEREO_THRESHOLDS.maxReprojectionErrorPx &&
      depthMm >= STEREO_THRESHOLDS.minDepthMm && depthMm <= STEREO_THRESHOLDS.maxDepthMm;
    if (!accepted) {
      setPoint(null);
      setDiagnostics({ status: "Low-confidence reconstruction rejected", pairSkewMs, rayGapMm: result.rayGapMm, reprojectionErrorPx: result.reprojectionErrorPx, depthCm: depthMm / 10 });
      filterRef.current.reset();
      return;
    }

    // Match SpatialSketch's mirrored X and upward-positive Y convention.
    const cameraPoint: SpatialPoint = {
      x: -result.pointCamera1Mm.x / 1000,
      y: -result.pointCamera1Mm.y / 1000,
      z: result.pointCamera1Mm.z / 1000,
    };
    const pairTimestamp = Math.max(primary.timestamp, secondary.timestamp);
    const smoothedPoint = filterRef.current.update(cameraPoint, pairTimestamp);
    setPoint(smoothedPoint);
    if (spatialInputModeRef.current === "stereo") {
      handleSceneGesture(smoothedPoint, primaryHandLandmarksRef.current, pairTimestamp, 0);
    }
    setDiagnostics({ status: "Stereo reconstruction active", pairSkewMs, rayGapMm: result.rayGapMm, reprojectionErrorPx: result.reprojectionErrorPx, depthCm: depthMm / 10 });
  }, [calibrationRef, primaryTipRef, secondaryTipRef, pairKeyRef, filterRef, spatialInputModeRef, primaryHandLandmarksRef, setPoint, setDiagnostics, handleSceneGesture]);
}
