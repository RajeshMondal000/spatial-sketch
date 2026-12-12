import { constrainScene } from "../vision/sceneInteraction";
import { constrainObjectsToRoom } from "../vision/virtualSpace";
import { getSceneControls, pickForLock } from "../state/sceneControls";
import type { WorkspaceMode } from "../types/app.types";
import {
  useCallback,
  useRef,
  type Dispatch,
  type MutableRefObject,
  type RefObject,
  type SetStateAction,
} from "react";
import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import * as THREE from "three";
import type { GrabbedObjectInfo, ObjectGestureState } from "../types/app.types";
import { createObjectGestureState } from "../types/app.types";
import {
  averagePalmNormal,
  estimateAcrossPalmVectorXZ,
  getHandScale,
  palmYawLeanRadians,
  type PalmAcrossVector,
  type WorldHandLandmark,
} from "../utils/handGeometry";
import {
  undistortNormalizedPoint,
  type CameraIntrinsics,
} from "../vision/cameraGeometry";
import { findSpatialObjectAtImagePoint, isWithinDepthReach } from "../vision/spatialHitTest";
import {
  OneEuroFilter3D,
  type SpatialPoint,
} from "../vision/spatialMapping";
import type { SpatialSceneObject } from "../vision/spatialScene";
import type { StereoCalibration } from "../vision/stereoReconstruction";

// IMPROVEMENT: tunable Y-rotation constants.
// If the cube turns the wrong way for "left hand inward" / "right hand inward",
// change YAW_DIRECTION to -1 (that is the only thing you need to flip).
const YAW_DIRECTION = 1;
const YAW_DEADZONE_DEG = 2;
const YAW_GAIN = 1.8;
const YAW_MAX_DEG = 180;

// Dominant-axis rotation control.
// The axis you are rotating around keeps full sensitivity; the other two
// are reduced to this fraction (not frozen).
const ROTATION_SECONDARY_AXIS_GAIN = 0.25;

// Axis speeds are measured in degrees/second after a short low-pass filter.
// An axis must exceed its noise floor (hand-tracking jitter) to count.
const ROTATION_SPEED_SMOOTHING_SECONDS = 0.15;
const ROTATION_NOISE_FLOOR_DEG_PER_SEC = { x: 10, y: 12, z: 4 };

// Minimum speed (above the noise floor) to pick a dominant axis, and how
// much faster a new axis must be than the current one before we switch.
const ROTATION_AXIS_MIN_SPEED_DEG_PER_SEC = 8;
const ROTATION_AXIS_SWITCH_RATIO = 1.4;

// Smooth sensitivity transitions when the dominant axis changes.
const ROTATION_GAIN_SMOOTHING_SECONDS = 0.12;

type RotationAxis = "x" | "y" | "z";

type RotationVector = { x: number; y: number; z: number };

type RotationControlState = {
  dominantAxis: RotationAxis | null;
  // Last raw inputs, used to get per-frame deltas.
  lastHandAngle: number;
  lastPitch: number | null;
  lastYawDeg: number;
  // Smoothed per-axis speed (deg/s), per-axis sensitivity, and the
  // accumulated rotation target (degrees).
  speeds: RotationVector;
  gains: RotationVector;
  quat: THREE.Quaternion;
};

const DEG_ = THREE.MathUtils.degToRad;

const quatFromStored = (r: RotationVector) =>
  new THREE.Quaternion().setFromEuler(
    new THREE.Euler(DEG_(r.x), DEG_(-r.y), DEG_(-r.z), "XYZ")
  );

const storedFromQuat = (q: THREE.Quaternion): RotationVector => {
  const e = new THREE.Euler().setFromQuaternion(q, "XYZ");
  const d = THREE.MathUtils.radToDeg;

  return { x: d(e.x), y: -d(e.y), z: -d(e.z) };
};

const createRotationControl = (
  rotation: RotationVector,
  handAngle: number,
  pitch: number | null
): RotationControlState => ({
  dominantAxis: null,
  lastHandAngle: handAngle,
  lastPitch: pitch,
  lastYawDeg: 0,
  speeds: { x: 0, y: 0, z: 0 },
  gains: { x: 1, y: 1, z: 1 },
  quat: quatFromStored(rotation),
});

// Pinch detection thresholds.
// Lower ratio = fingers closer together.
const SINGLE_HAND_START_PINCH_RATIO = 0.22;
const SINGLE_HAND_RELEASE_PINCH_RATIO = 0.38;
const SINGLE_HAND_CONFIRM_MS = 90;
const SINGLE_HAND_RELEASE_MS = 140;

const TWO_HAND_START_PINCH_RATIO = 0.22;
const TWO_HAND_RELEASE_PINCH_RATIO_IDLE = 0.38;
const TWO_HAND_RELEASE_PINCH_RATIO_ACTIVE = 0.45;

const TWO_HAND_CONTINUE_PINCH_RATIO = 0.30;

export type TwoHandGestureState = {
  active: boolean;
  targetObjectId: string | null;
  startDistancePx: number;
  startScale: number;
  objectDepth: number;
  startPalmNormal: SpatialPoint | null;

  // Independent horizontal rotation baselines.
  startFirstPalmYaw: number | null;
  startSecondPalmYaw: number | null;

  startScreenAngle: number;
  startRotation: { x: number; y: number; z: number };
  positionOffset: SpatialPoint | null;
  lastUpdateAt: number;
  suppressSingleUntilOpen: boolean;
};

type GestureOptions = {
  cameraIntrinsics?: CameraIntrinsics | null;
  focalLengthPxRef: MutableRefObject<number | null>;
  gestureDepthModeRef: MutableRefObject<"locked" | "tracked">;
  horizontalFovDeg: number;
  objectGestureRef: MutableRefObject<[ObjectGestureState, ObjectGestureState]>;
  sceneObjectsRef: MutableRefObject<SpatialSceneObject[]>;
  recordUndoSnapshot: () => void;
  onLockedObjectAttempt: (objectName: string) => void;
  selectedSceneObjectIdRef: MutableRefObject<string | null>;
  setGrabFeedback: (next: GrabbedObjectInfo | null) => void;
  setInteractionMessage: Dispatch<SetStateAction<string>>;
  setSceneObjects: Dispatch<SetStateAction<SpatialSceneObject[]>>;
  // Virtual Space keeps objects inside the room.
  workspaceModeRef?: MutableRefObject<WorkspaceMode>;
  setSelectedSceneObjectId: Dispatch<SetStateAction<string | null>>;
  setTwoHandActive: Dispatch<SetStateAction<boolean>>;
  setTwoHandStatus: Dispatch<SetStateAction<string>>;
  stereoCalibrationRef: MutableRefObject<StereoCalibration | null>;
  twoHandGestureRef: MutableRefObject<TwoHandGestureState>;
  twoHandStatusRef: MutableRefObject<string>;
  videoRef: RefObject<HTMLVideoElement | null>;
};

/** Keeps each hand's single-hand gesture state independent and coordinates two-hand transforms. */
export function useSpatialInteraction({
  cameraIntrinsics,
  focalLengthPxRef,
  gestureDepthModeRef,
  horizontalFovDeg,
  objectGestureRef,
  sceneObjectsRef,
  onLockedObjectAttempt,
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
  videoRef,
  recordUndoSnapshot,
}: GestureOptions) {
  // Dedicated pointer filters. These stabilize the actual
  // interaction coordinates even when depth is locked.
  // IMPROVEMENT: these filters run on normalised 0..1 image coordinates, so
  // they need a much larger speed coefficient (beta) than the default,
  // which is tuned for metres. Slow hand = strong smoothing (no jitter),
  // fast hand = light smoothing (no lag while dragging).
  // Hand-continuity state: used to freeze objects when tracking glitches.
  const lastWristRef = useRef<
    ({ x: number; y: number; at: number } | null)[]
  >([null, null]);
  const regrabBlockRef = useRef<boolean[]>([false, false]);
  const lastTwoHandCentersRef = useRef<
    { x: number; y: number }[] | null
  >(null);

  const pointerFiltersRef = useRef([
    new OneEuroFilter3D({ minCutoff: 1.5, beta: 4 }),
    new OneEuroFilter3D({ minCutoff: 1.5, beta: 4 }),
  ]);

  const pinchRatioFiltersRef = useRef<[number | null, number | null]>([
    null,
    null,
  ]);

  const pinchCandidateSinceRef = useRef<[number | null, number | null]>([
    null,
    null,
  ]);

  const releaseCandidateSinceRef = useRef<[number | null, number | null]>([
    null,
    null,
  ]);
  const twoHandReleaseSinceRef = useRef<
    [number | null, number | null]
  >([null, null]);

  // IMPROVEMENT: remembers the last object each fingertip hovered over.
  // While the fingers close to pinch, the fingertip often slides off the
  // object for a frame or two and the grab used to fail. A short memory
  // (300 ms) fixes that.
  const lastHitRef = useRef<
    [
      { objectId: string; at: number } | null,
      { objectId: string; at: number } | null
    ]
  >([null, null]);

  // IMPROVEMENT: smoothed per-hand pinch ratio for two-hand mode, so single
  // noisy frames no longer start or cancel a two-hand grab.
  const twoHandPinchRatioRef = useRef<[number | null, number | null]>([
    null,
    null,
  ]);

  // IMPROVEMENT: per-role (screen-left / screen-right hand) Y-rotation state.
  const twoHandYawRef = useRef<{
    left: PalmAcrossVector | null;
    right: PalmAcrossVector | null;
    leftLean: number;
    rightLean: number;
  }>({ left: null, right: null, leftLean: 0, rightLean: 0 });

  // Dominant-axis rotation state for the active two-hand gesture.
  const rotationControlRef = useRef<RotationControlState | null>(null);

  const handleSceneGesture = useCallback(
    (
      point: SpatialPoint | null,
      landmarks: NormalizedLandmark[] | null,
      timestamp: number,
      handIndex: 0 | 1 = 0,
      activeIntrinsics: CameraIntrinsics | null = cameraIntrinsics ?? null
    ) => {
      const gesture = objectGestureRef.current[handIndex];

      // Depth is no longer required for object acquisition.
      if (!landmarks || landmarks.length < 21) {
        pointerFiltersRef.current[handIndex].reset();
        lastWristRef.current[handIndex] = null;
        lastHitRef.current[handIndex] = null;
        pinchRatioFiltersRef.current[handIndex] = null;
        pinchCandidateSinceRef.current[handIndex] = null;
        releaseCandidateSinceRef.current[handIndex] = null;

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

      // IMPROVEMENT: normalise by a rotation-invariant hand scale
      // (see getHandScale) so twisting the palm does not fake a release.
      const palmSpan = getHandScale(landmarks);

      const rawPinchRatio = pinchDistance / palmSpan;

      // Smooth each hand independently.
      const previousRatio = pinchRatioFiltersRef.current[handIndex];

      const smoothedPinchRatio =
        previousRatio === null
          ? rawPinchRatio
          : previousRatio +
          0.35 * (rawPinchRatio - previousRatio);

      pinchRatioFiltersRef.current[handIndex] = smoothedPinchRatio;

      // FIX: object snapping when a hand drops out. Hand slots shift when
      // one hand is lost (the survivor moves to slot 0), so a held object
      // used to be dragged toward the other hand's position. If the wrist
      // jumps or tracking pauses, freeze the object where it is and
      // require the fingers to open before grabbing again.
      const wrist = landmarks[0];
      const prevWrist = lastWristRef.current[handIndex];
      lastWristRef.current[handIndex] = {
        x: wrist.x,
        y: wrist.y,
        at: timestamp,
      };

      const releaseFrozen = (message: string) => {
        gesture.pinching = false;
        gesture.grabbedObjectId = null;
        gesture.offset = null;
        pointerFiltersRef.current[handIndex].reset();
        pinchRatioFiltersRef.current[handIndex] = null;
        pinchCandidateSinceRef.current[handIndex] = null;
        releaseCandidateSinceRef.current[handIndex] = null;
        lastHitRef.current[handIndex] = null;
        regrabBlockRef.current[handIndex] = true;
        setGrabFeedback(null);
        setInteractionMessage(message);
      };

      if (
        gesture.pinching &&
        prevWrist &&
        (timestamp - prevWrist.at > 250 ||
          Math.hypot(wrist.x - prevWrist.x, wrist.y - prevWrist.y) > 0.25)
      ) {
        releaseFrozen("Hand tracking interrupted · object held in place.");
        return;
      }

      if (regrabBlockRef.current[handIndex]) {
        if (smoothedPinchRatio > SINGLE_HAND_RELEASE_PINCH_RATIO) {
          regrabBlockRef.current[handIndex] = false;
        } else {
          return;
        }
      }

      let pinching = gesture.pinching;

      // Start only after the pinch remains stable briefly.
      if (!gesture.pinching) {
        releaseCandidateSinceRef.current[handIndex] = null;

        if (
          smoothedPinchRatio <
          SINGLE_HAND_START_PINCH_RATIO
        ) {
          if (pinchCandidateSinceRef.current[handIndex] === null) {
            pinchCandidateSinceRef.current[handIndex] = timestamp;
          }

          if (
            timestamp -
            pinchCandidateSinceRef.current[handIndex]! >=
            SINGLE_HAND_CONFIRM_MS
          ) {
            pinching = true;
            pinchCandidateSinceRef.current[handIndex] = null;
          }
        } else {
          pinchCandidateSinceRef.current[handIndex] = null;
        }
      }

      // Release only when the fingers have clearly separated
      // for a sustained period.
      if (gesture.pinching) {
        pinchCandidateSinceRef.current[handIndex] = null;

        if (
          smoothedPinchRatio >
          SINGLE_HAND_RELEASE_PINCH_RATIO
        ) {
          if (releaseCandidateSinceRef.current[handIndex] === null) {
            releaseCandidateSinceRef.current[handIndex] = timestamp;
          }

          if (
            timestamp -
            releaseCandidateSinceRef.current[handIndex]! >=
            SINGLE_HAND_RELEASE_MS
          ) {
            pinching = false;
            releaseCandidateSinceRef.current[handIndex] = null;
          }
        } else {
          releaseCandidateSinceRef.current[handIndex] = null;
        }
      }

      const video = videoRef.current;

      const width = video?.videoWidth || 640;
      const height = video?.videoHeight || 480;

      const matrix =
        stereoCalibrationRef.current?.camera1.matrix;

      const fx =
        activeIntrinsics?.fx ??
        matrix?.[0]?.[0] ??
        focalLengthPxRef.current ??
        width / (
          2 * Math.tan(
            horizontalFovDeg * Math.PI / 360
          )
        );

      const fy =
        activeIntrinsics?.fy ??
        matrix?.[1]?.[1] ??
        fx;

      const cx =
        activeIntrinsics?.cx ??
        matrix?.[0]?.[2] ??
        width / 2;

      const cy =
        activeIntrinsics?.cy ??
        matrix?.[1]?.[2] ??
        height / 2;

      const rawIndexTip = landmarks[8];

      // IMPROVEMENT: drag with the midpoint between thumb and index tip.
      // The index tip alone shifts while the fingers close, which made the
      // object jump or drift right after grabbing. The pinch midpoint stays
      // put, so movement feels anchored to the pinch.
      const filteredPointer =
        pointerFiltersRef.current[handIndex].update(
          {
            x: (landmarks[4].x + rawIndexTip.x) / 2,
            y: (landmarks[4].y + rawIndexTip.y) / 2,
            z: 0,
          },
          timestamp
        );

      const correctedPointer = activeIntrinsics
        ? undistortNormalizedPoint(
          filteredPointer.x,
          filteredPointer.y,
          width,
          height,
          activeIntrinsics
        )
        : {
          x: filteredPointer.x,
          y: filteredPointer.y,
        };

      // Use the same raw fingertip coordinates as the hover
      // indicator for object acquisition.
      const indexTip = {
        x: rawIndexTip.x,
        y: rawIndexTip.y,
      };

      // Continuously check projected X/Y overlap.
      // No hand-depth versus object-depth comparison occurs.
      // Locked objects are skipped, except while picking one to (un)lock.
      const lockMode = getSceneControls().lockMode;
      const hit = findSpatialObjectAtImagePoint({
        objects: lockMode
          ? sceneObjectsRef.current
          : sceneObjectsRef.current.filter((o) => !o.locked && isWithinDepthReach(o, point)),

        normalizedX: indexTip.x,
        normalizedY: indexTip.y,

        imageWidth: width,
        imageHeight: height,

        focalLengthPx: focalLengthPxRef.current,
        horizontalFovDeg,

        cameraMatrix: matrix ?? null,
        cameraIntrinsics: activeIntrinsics,
      });

      const lockedHit = !lockMode
        ? findSpatialObjectAtImagePoint({
          objects: sceneObjectsRef.current.filter(
            (object) =>
              object.locked &&
              object.visible &&
              isWithinDepthReach(object, point)
          ),
          normalizedX: indexTip.x,
          normalizedY: indexTip.y,
          imageWidth: width,
          imageHeight: height,
          focalLengthPx: focalLengthPxRef.current,
          horizontalFovDeg,
          cameraMatrix: matrix ?? null,
          cameraIntrinsics: activeIntrinsics,
        })
        : null;

      // IMPROVEMENT: grab-target memory (see lastHitRef).
      if (hit && !gesture.pinching) {
        lastHitRef.current[handIndex] = {
          objectId: hit.object.id,
          at: timestamp,
        };
      }

      const recentHit = lastHitRef.current[handIndex];

      const recentHitObject =
        recentHit && timestamp - recentHit.at <= 300
          ? sceneObjectsRef.current.find(
            (object) =>
              object.id === recentHit.objectId && object.visible &&
              (lockMode || isWithinDepthReach(object, point))
          ) ?? null
          : null;

      const grabTarget = hit?.object ?? recentHitObject;

      // Movement projection uses the undistorted coordinates exactly once.
      const pointerX = (1 - correctedPointer.x) * width;
      const pointerY = correctedPointer.y * height;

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
      // START PINCH / RETRY OBJECT ACQUISITION
      // --------------------------------------------------

      const pinchStarted = !gesture.pinching && pinching;

      if (pinchStarted) {
        gesture.pinching = true;
      }

      if (pinchStarted && !lockMode && lockedHit) {
        onLockedObjectAttempt(lockedHit.object.name);
        setInteractionMessage(
          `${lockedHit.object.name} is locked. Use UNLOCK to edit it.`
        );
      }

      // Keep trying to acquire an object while the pinch is
      // held. This prevents a missed first frame from blocking
      // the entire grab attempt.
      if (
        gesture.pinching &&
        pinching &&
        !gesture.grabbedObjectId &&
        grabTarget
      ) {
        const nearestObject = grabTarget;

        lastHitRef.current[handIndex] = null;

        // Lock mode: this pinch (un)locks the object instead of grabbing.
        if (lockMode) {
          releaseFrozen("");
          pickForLock(nearestObject.id);
          return;
        }

        if (nearestObject.locked) {
          onLockedObjectAttempt(nearestObject.name);
          setInteractionMessage(
            `${nearestObject.name} is locked. Use UNLOCK to edit it.`
          );
          return;
        }
        recordUndoSnapshot();

        gesture.grabbedObjectId = nearestObject.id;

        // x/y are anchored on the object's depth plane. In tracked mode
        // z keeps the hand-to-object gap (NaN = measure on first move).
        const handOnObjectPlane = getPointOnDepthPlane(
          nearestObject.position.z
        );

        gesture.offset = {
          x: nearestObject.position.x - handOnObjectPlane.x,
          y: nearestObject.position.y - handOnObjectPlane.y,
          z: point ? nearestObject.position.z - point.z : NaN,
        };

        selectedSceneObjectIdRef.current = nearestObject.id;
        setSelectedSceneObjectId(nearestObject.id);

        setInteractionMessage(`GRABBED · ${nearestObject.name}`);

        setGrabFeedback({
          objectId: nearestObject.id,
          objectName: nearestObject.name,
          mode: "one-hand",
        });
      } else if (pinchStarted && !grabTarget && !lockedHit) {
        setInteractionMessage(
          point
            ? "Nothing in reach. Line up with an object, then move your hand nearer or farther to match its depth."
            : "Pinch detected. Move your fingertip over an object to grab it."
        );

        setGrabFeedback(null);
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
        timestamp - gesture.lastMoveAt >= 30
      ) {
        const id = gesture.grabbedObjectId;

        const currentObject =
          sceneObjectsRef.current.find(
            (object) => object.id === id
          );

        if (!currentObject) return;

        // Locked objects never move, and a momentary loss of the hand's
        // depth point must not re-project the offset (that caused jumps).
        if (currentObject.locked) {
          onLockedObjectAttempt(currentObject.name);
          setInteractionMessage(
            `${currentObject.name} is locked. Use UNLOCK to edit it.`
          );
          gesture.grabbedObjectId = null;
          gesture.offset = null;
          lastHitRef.current[handIndex] = null;
          setGrabFeedback(null);
          return;
        }

        if (gestureDepthModeRef.current === "tracked" && !point) {
          return;
        }

        let depth = currentObject.position.z;

        if (gestureDepthModeRef.current === "tracked" && point) {
          if (Number.isNaN(gesture.offset.z)) {
            gesture.offset.z = currentObject.position.z - point.z;
          }
          depth = Math.max(0.15, point.z + gesture.offset.z);
        }

        const handOnPlane = getPointOnDepthPlane(depth);

        const nextPosition: SpatialPoint = {
          x: handOnPlane.x + gesture.offset.x,
          y: handOnPlane.y + gesture.offset.y,
          z: depth,
        };

        const movementDt = Math.max(
          0.001,
          Math.min(
            0.1,
            (timestamp - gesture.lastMoveAt) / 1000
          )
        );

        // 60 ms movement response time.
        const movementAlpha =
          1 - Math.exp(-movementDt / 0.06);

        const smoothedPosition = {
          x:
            currentObject.position.x +
            movementAlpha *
            (nextPosition.x - currentObject.position.x),

          y:
            currentObject.position.y +
            movementAlpha *
            (nextPosition.y - currentObject.position.y),

          z:
            currentObject.position.z +
            movementAlpha *
            (nextPosition.z - currentObject.position.z),
        };

        const updated = constrainScene(
          sceneObjectsRef.current,
          sceneObjectsRef.current.map(
            (object) =>
              object.id === id
                ? {
                  ...object,
                  position: smoothedPosition,
                }
                : object
          )
        );

        const contained = workspaceModeRef?.current === "virtual"
          ? constrainObjectsToRoom(updated)
          : updated;
        sceneObjectsRef.current = contained;
        setSceneObjects(contained);

        gesture.lastMoveAt = timestamp;
      }
    },
    [
      cameraIntrinsics,
      focalLengthPxRef,
      gestureDepthModeRef,
      horizontalFovDeg,
      objectGestureRef,
      sceneObjectsRef,
      selectedSceneObjectIdRef,
      setGrabFeedback,
      setInteractionMessage,
      setSceneObjects,
      workspaceModeRef,
      setSelectedSceneObjectId,
      stereoCalibrationRef,
      videoRef,
      recordUndoSnapshot,
      onLockedObjectAttempt,
    ]
  );

  const handleTwoHandGesture = useCallback(
    (
      firstHand: NormalizedLandmark[] | null,
      secondHand: NormalizedLandmark[] | null,
      timestamp: number,
      firstWorldHand: WorldHandLandmark[] | null,
      secondWorldHand: WorldHandLandmark[] | null,
      activeIntrinsics: CameraIntrinsics | null = cameraIntrinsics ?? null
    ): boolean => {
      const gesture = twoHandGestureRef.current;

      const reportStatus = (message: string) => {
        if (twoHandStatusRef.current !== message) {
          twoHandStatusRef.current = message;
          setTwoHandStatus(message);
        }
      };

      const stopLockedTwoHand = (
        selectedObject: SpatialSceneObject
      ) => {
        const message =
          `${selectedObject.name} is locked. Use UNLOCK to edit it.`;

        onLockedObjectAttempt(selectedObject.name);
        gesture.active = false;
        setTwoHandActive(false);
        gesture.targetObjectId = null;
        gesture.positionOffset = null;
        gesture.suppressSingleUntilOpen = true;
        setGrabFeedback(null);
        setInteractionMessage(message);
        reportStatus(message);

        return true;
      };

      const resetOneHandGesture = () => {
        objectGestureRef.current = [
          createObjectGestureState(),
          createObjectGestureState(),
        ];
      };

      const getHandMetrics = (
        hand: NormalizedLandmark[],
        handIndex: 0 | 1,
        smooth = true
      ) => {
        const pinchDistance = Math.hypot(
          hand[4].x - hand[8].x,
          hand[4].y - hand[8].y
        );

        // IMPROVEMENT: rotation-invariant scale (see getHandScale).
        const rawPinchRatio = pinchDistance / getHandScale(hand);

        // IMPROVEMENT: light smoothing of the pinch ratio so one jittery
        // frame cannot start or cancel a two-hand grab. Always based on the
        // current frame plus this ref; handleSceneGesture's filter is not
        // used because it is skipped during two-hand mode.
        const previousRatio = twoHandPinchRatioRef.current[handIndex];

        const pinchRatio =
          smooth && previousRatio !== null
            ? previousRatio + 0.5 * (rawPinchRatio - previousRatio)
            : rawPinchRatio;

        if (smooth) {
          twoHandPinchRatioRef.current[handIndex] = pinchRatio;
        }

        return {
          pinchRatio,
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

      const getPalmPitch = (normal: SpatialPoint) =>
        Math.atan2(normal.y, Math.hypot(normal.x, normal.z));

      const getProjectionParameters = () => {
        const video = videoRef.current;

        const width = video?.videoWidth || 640;
        const height = video?.videoHeight || 480;

        const matrix = stereoCalibrationRef.current?.camera1.matrix;

        // Active (monocular-calibrated) intrinsics win, same as hit-testing.
        const fx =
          activeIntrinsics?.fx ??
          matrix?.[0]?.[0] ??
          focalLengthPxRef.current ??
          width / (
            2 * Math.tan(horizontalFovDeg * Math.PI / 360)
          );

        const fy = activeIntrinsics?.fy ?? matrix?.[1]?.[1] ?? fx;
        const cx = activeIntrinsics?.cx ?? matrix?.[0]?.[2] ?? width / 2;
        const cy = activeIntrinsics?.cy ?? matrix?.[1]?.[2] ?? height / 2;

        return { width, height, fx, fy, cx, cy };
      };

      /**
       * Continue a two-hand grab as a one-hand grab.
       * Recalculating the offset prevents the object from jumping.
       */
      const continueWithOneHand = (
        hand: NormalizedLandmark[],
        handIndex: 0 | 1,
        object: SpatialSceneObject,
        timestamp: number
      ) => {
        const { width, height, fx, fy, cx, cy } =
          getProjectionParameters();

        const rawTip = hand[8];
        const tip = activeIntrinsics
          ? undistortNormalizedPoint(rawTip.x, rawTip.y, width, height, activeIntrinsics)
          : rawTip;

        const pointerX = (1 - tip.x) * width;
        const pointerY = tip.y * height;

        const handOnObjectPlane = {
          x: (pointerX - (width - cx)) * object.position.z / fx,
          y: (cy - pointerY) * object.position.z / fy,
          z: object.position.z,
        };

        objectGestureRef.current[handIndex] = {
          pinching: true,
          grabbedObjectId: object.id,
          offset: {
            x: object.position.x - handOnObjectPlane.x,
            y: object.position.y - handOnObjectPlane.y,
            z: NaN,
          },
          lastMoveAt: timestamp,
        };

        // FIX: handleSceneGesture is not called during two-hand mode, so
        // this hand's pointer and pinch filters still hold values from
        // before the two-hand gesture started. Starting from them made the
        // object jump toward an old fingertip position when the grab
        // continued with one hand. Start fresh instead.
        pointerFiltersRef.current[handIndex].reset();
        pinchRatioFiltersRef.current[handIndex] = null;
        pinchCandidateSinceRef.current[handIndex] = null;
        releaseCandidateSinceRef.current[handIndex] = null;
        lastHitRef.current[handIndex] = null;

        const otherIndex = handIndex === 0 ? 1 : 0;

        objectGestureRef.current[otherIndex] =
          createObjectGestureState();

        gesture.active = false;
        gesture.targetObjectId = null;
        gesture.positionOffset = null;
        gesture.suppressSingleUntilOpen = false;

        setTwoHandActive(false);

        setGrabFeedback({
          objectId: object.id,
          objectName: object.name,
          mode: "one-hand",
        });

        setInteractionMessage(
          `One-hand manipulation active · ${object.name}`
        );

        reportStatus(
          "One hand released. The remaining hand is still holding the object."
        );
      };

      if (
        !firstHand ||
        !secondHand ||
        firstHand.length < 21 ||
        secondHand.length < 21
      ) {
        twoHandPinchRatioRef.current = [null, null];
        lastTwoHandCentersRef.current = null;

        if (gesture.active) {
          const selectedObject = sceneObjectsRef.current.find(
            (object) => object.id === gesture.targetObjectId
          );

          if (selectedObject?.locked) {
            return stopLockedTwoHand(selectedObject);
          }

          const remainingHand = (firstHand?.length ?? 0) >= 21
            ? firstHand
            : (secondHand?.length ?? 0) >= 21
              ? secondHand
              : null;

          if (
            selectedObject &&
            remainingHand &&
            getHandMetrics(remainingHand, 0, false).pinchRatio <
            TWO_HAND_CONTINUE_PINCH_RATIO
          ) {
            // The remaining hand continues the grab.
            // When the second array entry is absent, the remaining
            // detected hand occupies index 0 after camera sorting.
            continueWithOneHand(
              remainingHand,
              0,
              selectedObject,
              timestamp
            );

            return false;
          }

          gesture.active = false;
          setTwoHandActive(false);
          gesture.targetObjectId = null;
          gesture.positionOffset = null;
          gesture.suppressSingleUntilOpen = false;

          objectGestureRef.current = [
            createObjectGestureState(),
            createObjectGestureState(),
          ];

          setGrabFeedback(null);

          reportStatus(
            "Two-hand transformation ended. Pinch again to grab."
          );
        }

        if (!firstHand && !secondHand) {
          reportStatus("Show your hands to enable interaction.");
        }

        return false;
      }

      const first = getHandMetrics(firstHand, 0);
      const second = getHandMetrics(secondHand, 1);

      // FIX: hand order can swap or a hand can be re-detected elsewhere,
      // which made the held object jump. Freeze it in place instead.
      const previousCenters = lastTwoHandCentersRef.current;
      lastTwoHandCentersRef.current = [first.center, second.center];

      if (gesture.active && previousCenters) {
        const moved =
          Math.hypot(
            first.center.x - previousCenters[0].x,
            first.center.y - previousCenters[0].y
          ) +
          Math.hypot(
            second.center.x - previousCenters[1].x,
            second.center.y - previousCenters[1].y
          );

        if (moved > 0.3) {
          gesture.active = false;
          setTwoHandActive(false);
          gesture.targetObjectId = null;
          gesture.positionOffset = null;
          gesture.suppressSingleUntilOpen = true;
          objectGestureRef.current = [
            createObjectGestureState(),
            createObjectGestureState(),
          ];
          setGrabFeedback(null);
          reportStatus("Hand tracking interrupted · object held in place.");
          return true;
        }
      }

      const handMetrics = [first, second] as const;

      // IMPROVEMENT: stricter (higher) release threshold while active.
      const releaseRatio = gesture.active
        ? TWO_HAND_RELEASE_PINCH_RATIO_ACTIVE
        : TWO_HAND_RELEASE_PINCH_RATIO_IDLE;

      const handReleased = handMetrics.map((hand, index) => {
        if (hand.pinchRatio > releaseRatio) {
          if (twoHandReleaseSinceRef.current[index] === null) {
            twoHandReleaseSinceRef.current[index] = timestamp;
          }

          return (
            timestamp -
            twoHandReleaseSinceRef.current[index]! >= 140
          );
        }

        twoHandReleaseSinceRef.current[index] = null;
        return false;
      });

      const eitherHandReleased =
        handReleased[0] || handReleased[1];

      const bothPinching =
        first.pinchRatio < TWO_HAND_START_PINCH_RATIO &&
        second.pinchRatio < TWO_HAND_START_PINCH_RATIO;

      const bothReleased =
        first.pinchRatio > TWO_HAND_RELEASE_PINCH_RATIO_IDLE &&
        second.pinchRatio > TWO_HAND_RELEASE_PINCH_RATIO_IDLE &&
        handReleased[0] &&
        handReleased[1];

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

      if (gesture.active && eitherHandReleased) {
        const selectedObject = sceneObjectsRef.current.find(
          (object) => object.id === gesture.targetObjectId
        );

        if (selectedObject) {
          if (selectedObject.locked) {
            return stopLockedTwoHand(selectedObject);
          }

          // Continue with whichever hand is still pinching.
          if (first.pinchRatio < TWO_HAND_CONTINUE_PINCH_RATIO) {
            continueWithOneHand(
              firstHand,
              0,
              selectedObject,
              timestamp
            );

            return false;
          }

          if (second.pinchRatio < TWO_HAND_CONTINUE_PINCH_RATIO) {
            continueWithOneHand(
              secondHand,
              1,
              selectedObject,
              timestamp
            );

            return false;
          }
        }

        // Both hands released or the object no longer exists.
        gesture.active = false;
        setTwoHandActive(false);
        gesture.targetObjectId = null;
        gesture.positionOffset = null;
        gesture.suppressSingleUntilOpen = false;

        objectGestureRef.current = [
          createObjectGestureState(),
          createObjectGestureState(),
        ];

        reportStatus("Object released.");
        setGrabFeedback(null);

        return false;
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

      // Z-ROTATION FIX: the first/second hand order can swap between
      // frames (or when the hands cross), which flipped this angle by 180
      // degrees and broke Z rotation. Always measure the line from the hand
      // with the smaller image x to the one with the larger image x, so the
      // angle is order-independent and stays within (-90, 90) degrees.
      const [lineStart, lineEnd] =
        first.center.x <= second.center.x
          ? [first, second]
          : [second, first];

      const handAngle = Math.atan2(
        (lineEnd.center.y - lineStart.center.y) * height,
        (lineEnd.center.x - lineStart.center.x) * width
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

        const visibleObjects = sceneObjectsRef.current.filter(
          (object) => object.visible
        );
        const objects = visibleObjects.filter((object) => !object.locked);

        // IMPROVEMENT: transform the object the hands are actually holding.
        // The old code always used the previously selected object, so
        // pinching around a different object moved the wrong one. Check the
        // point between the two index fingertips first, then each fingertip,
        // and only then fall back to the selected / first visible object.
        const targetProbePoints = [
          {
            x: (firstHand[8].x + secondHand[8].x) / 2,
            y: (firstHand[8].y + secondHand[8].y) / 2,
          },
          { x: firstHand[8].x, y: firstHand[8].y },
          { x: secondHand[8].x, y: secondHand[8].y },
        ];

        let heldObject: SpatialSceneObject | null = null;
        let lockedTarget: SpatialSceneObject | null = null;

        for (const probe of targetProbePoints) {
          const probeHit = findSpatialObjectAtImagePoint({
            objects: visibleObjects,
            normalizedX: probe.x,
            normalizedY: probe.y,
            imageWidth: width,
            imageHeight: height,
            focalLengthPx: focalLengthPxRef.current,
            horizontalFovDeg,
            cameraMatrix:
              stereoCalibrationRef.current?.camera1.matrix ?? null,
            cameraIntrinsics: activeIntrinsics,
          });

          if (probeHit) {
            if (probeHit.object.locked) {
              lockedTarget = probeHit.object;
            } else {
              heldObject = probeHit.object;
            }
            break;
          }
        }

        if (lockedTarget) {
          const message =
            `${lockedTarget.name} is locked. Use UNLOCK to edit it.`;

          onLockedObjectAttempt(lockedTarget.name);
          setInteractionMessage(message);
          reportStatus(message);

          return true;
        }

        const selected =
          heldObject ??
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

        // Keep the object where it is: remember where it sits relative to
        // the hands' midpoint so grabbing never moves it. The midpoint
        // drives translation; it does not become the object's origin.
        const initialProjection = getProjectionParameters();

        const initialMidpoint = {
          x:
            (
              (1 - centerX) * width -
              (width - initialProjection.cx)
            ) * selected.position.z / initialProjection.fx,
          y:
            (
              initialProjection.cy - centerY * height
            ) * selected.position.z / initialProjection.fy,
        };

        gesture.positionOffset = {
          x: selected.position.x - initialMidpoint.x,
          y: selected.position.y - initialMidpoint.y,
          z: 0,
        };

        recordUndoSnapshot();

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

        // IMPROVEMENT: capture each hand's across-palm vector for Y rotation.
        // Hands are identified by screen position, not array order, because
        // the first/second order can swap between frames. The view is
        // mirrored, so the hand with the larger raw x is the on-screen left.
        const startLeftIsFirst = first.center.x > second.center.x;

        twoHandYawRef.current = {
          left: estimateAcrossPalmVectorXZ(
            startLeftIsFirst ? firstWorldHand : secondWorldHand
          ),
          right: estimateAcrossPalmVectorXZ(
            startLeftIsFirst ? secondWorldHand : firstWorldHand
          ),
          leftLean: 0,
          rightLean: 0,
        };

        // Legacy per-hand yaw baselines are no longer used.
        gesture.startFirstPalmYaw = null;
        gesture.startSecondPalmYaw = null;

        gesture.startScreenAngle = handAngle;

        // Preserve the object's initial Euler rotation.
        gesture.startRotation = {
          ...selected.rotation,
        };

        rotationControlRef.current = createRotationControl(
          selected.rotation,
          handAngle,
          gesture.startPalmNormal
            ? getPalmPitch(gesture.startPalmNormal)
            : null
        );

        gesture.lastUpdateAt = timestamp;

        // Prevent the existing single-hand gesture controller
        // from simultaneously manipulating another object.
        resetOneHandGesture();

        // Also drop the one-hand smoothing/grab-memory state so nothing
        // stale is used when control returns to a single hand.
        pointerFiltersRef.current.forEach((filter) => filter.reset());
        pinchRatioFiltersRef.current = [null, null];
        pinchCandidateSinceRef.current = [null, null];
        releaseCandidateSinceRef.current = [null, null];
        lastHitRef.current = [null, null];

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

      const grabOffset = gesture.positionOffset;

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

      if (selectedObject.locked) {
        return stopLockedTwoHand(selectedObject);
      }

      // SCALE:
      // The ratio between current and initial hand separation
      // controls uniform object scale.
      const rawScaleRatio =
        handDistance / gesture.startDistancePx;

      // Ignore tiny hand-spacing variations while rotating.
      // Soft deadzone: no sudden 3.5% jump when leaving it.
      const SCALE_DEADZONE = 0.035;
      const scaleOffset = rawScaleRatio - 1;
      const scaleRatio =
        Math.abs(scaleOffset) <= SCALE_DEADZONE
          ? 1
          : 1 + scaleOffset - Math.sign(scaleOffset) * SCALE_DEADZONE;

      const targetScale = Math.max(
        0.1,
        Math.min(
          5,
          gesture.startScale * scaleRatio
        )
      );

      // --------------------------------------------------
      // ROTATION: DOMINANT-AXIS CONTROL
      // --------------------------------------------------
      //
      // Each axis produces a per-frame rotation delta (degrees):
      //   X: change in palm pitch      Y: change in palm yaw (inward twist)
      //   Z: change in the angle of the line between the two hands
      // The axis you are actively rotating keeps full sensitivity; the
      // other two are reduced (not frozen). Deltas are accumulated into a
      // target, so switching axes never snaps or undoes earlier rotation.

      const rotationDt = Math.max(
        0.001,
        Math.min(0.1, (timestamp - gesture.lastUpdateAt) / 1000)
      );

      const currentPalmNormal = averagePalmNormal(
        firstWorldHand,
        secondWorldHand
      );

      const currentPitch = currentPalmNormal
        ? getPalmPitch(currentPalmNormal)
        : null;

      const control =
        rotationControlRef.current ??
        (rotationControlRef.current = createRotationControl(
          selectedObject.rotation,
          handAngle,
          currentPitch
        ));

      // Z delta. Fold into (-90, 90] degrees: the hand line has no
      // direction, so a flip through vertical must not read as a 180 jump.
      let zDeltaRad = handAngle - control.lastHandAngle;
      zDeltaRad -= Math.PI * Math.round(zDeltaRad / Math.PI);
      control.lastHandAngle = handAngle;

      const deltas: RotationVector = {
        x: 0,
        y: 0,
        z: -THREE.MathUtils.radToDeg(zDeltaRad),
      };

      // X delta.
      if (currentPitch !== null) {
        if (control.lastPitch !== null) {
          deltas.x =
            THREE.MathUtils.radToDeg(
              normalizeAngle(currentPitch - control.lastPitch)
            ) * 1.15;
        }

        control.lastPitch = currentPitch;
      }

      // Y delta: inward palm twist of each hand (see notes below).
      // Left hand turned inward -> cube turns left, right hand -> right,
      // both equally -> they cancel. Palm too edge-on -> hold last value.
      const leftIsFirst = first.center.x > second.center.x;
      const leftWorldHand = leftIsFirst ? firstWorldHand : secondWorldHand;
      const rightWorldHand = leftIsFirst ? secondWorldHand : firstWorldHand;
      const yawState = twoHandYawRef.current;

      const updateLean = (
        baseline: PalmAcrossVector | null,
        worldHand: WorldHandLandmark[] | null,
        previousLean: number
      ) => {
        const currentVector = estimateAcrossPalmVectorXZ(worldHand);

        if (!baseline || !currentVector) return previousLean;

        const rawLean = palmYawLeanRadians(baseline, currentVector);

        return previousLean + 0.45 * (rawLean - previousLean);
      };

      yawState.leftLean = updateLean(
        yawState.left,
        leftWorldHand,
        yawState.leftLean
      );

      yawState.rightLean = updateLean(
        yawState.right,
        rightWorldHand,
        yawState.rightLean
      );

      const yawDeadzone = THREE.MathUtils.degToRad(YAW_DEADZONE_DEG);

      const applyDeadzone = (value: number) =>
        Math.abs(value) <= yawDeadzone
          ? 0
          : value - Math.sign(value) * yawDeadzone;

      const horizontalDelta =
        applyDeadzone(yawState.rightLean) -
        applyDeadzone(yawState.leftLean);

      const yawDegrees = Math.max(
        -YAW_MAX_DEG,
        Math.min(
          YAW_MAX_DEG,
          THREE.MathUtils.radToDeg(horizontalDelta) *
          YAW_GAIN *
          YAW_DIRECTION
        )
      );

      deltas.y = yawDegrees - control.lastYawDeg;
      control.lastYawDeg = yawDegrees;

      // Measure how fast each axis is being rotated (smoothed deg/s) and
      // subtract a per-axis noise floor so tracking jitter on the noisy
      // X/Y signals cannot steal dominance from a real Z rotation.
      const axes: RotationAxis[] = ["x", "y", "z"];

      const speedAlpha =
        1 - Math.exp(-rotationDt / ROTATION_SPEED_SMOOTHING_SECONDS);

      const effectiveSpeed: RotationVector = { x: 0, y: 0, z: 0 };

      for (const axis of axes) {
        control.speeds[axis] +=
          speedAlpha *
          (Math.abs(deltas[axis]) / rotationDt - control.speeds[axis]);

        effectiveSpeed[axis] = Math.max(
          0,
          control.speeds[axis] - ROTATION_NOISE_FLOOR_DEG_PER_SEC[axis]
        );
      }

      let strongestAxis: RotationAxis = "x";

      for (const axis of axes) {
        if (effectiveSpeed[axis] > effectiveSpeed[strongestAxis]) {
          strongestAxis = axis;
        }
      }

      if (
        effectiveSpeed[strongestAxis] >=
        ROTATION_AXIS_MIN_SPEED_DEG_PER_SEC
      ) {
        if (!control.dominantAxis) {
          control.dominantAxis = strongestAxis;
        } else if (
          strongestAxis !== control.dominantAxis &&
          effectiveSpeed[strongestAxis] >=
          effectiveSpeed[control.dominantAxis] *
          ROTATION_AXIS_SWITCH_RATIO
        ) {
          // Hysteresis: a new axis must clearly beat the current one.
          control.dominantAxis = strongestAxis;
        }
      }

      // Dominant axis = full sensitivity, others reduced (never zero).
      const gainAlpha =
        1 - Math.exp(-rotationDt / ROTATION_GAIN_SMOOTHING_SECONDS);

      for (const axis of axes) {
        const desiredGain =
          !control.dominantAxis || control.dominantAxis === axis
            ? 1
            : ROTATION_SECONDARY_AXIS_GAIN;

        control.gains[axis] += gainAlpha * (desiredGain - control.gains[axis]);
      }

      // Rotate about fixed screen axes through the object centre,
      // independent of the object's current orientation.
      const worldDelta = new THREE.Quaternion()
        .setFromAxisAngle(
          new THREE.Vector3(1, 0, 0),
          DEG_(deltas.x * control.gains.x)
        )
        .premultiply(
          new THREE.Quaternion().setFromAxisAngle(
            new THREE.Vector3(0, 1, 0),
            DEG_(-deltas.y * control.gains.y)
          )
        )
        .premultiply(
          new THREE.Quaternion().setFromAxisAngle(
            new THREE.Vector3(0, 0, 1),
            DEG_(-deltas.z * control.gains.z)
          )
        );

      control.quat.premultiply(worldDelta).normalize();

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

      // The grab offset scales with the object so the point you grabbed
      // stays under your hands while scaling.
      const offsetScale =
        gesture.startScale > 0
          ? selectedObject.scale / gesture.startScale
          : 1;

      const targetPosition = {
        x: currentMidpoint.x + grabOffset.x * offsetScale,
        y: currentMidpoint.y + grabOffset.y * offsetScale,
        z: gesture.objectDepth,
      };

      // Light smoothing reduces hand-jitter without making
      // the object feel excessively delayed.
      const deltaTime = Math.max(
        0.001,
        Math.min(0.1, (timestamp - gesture.lastUpdateAt) / 1000)
      );

      const getSmoothingAlpha = (timeConstant: number) =>
        1 - Math.exp(-deltaTime / timeConstant);

      // --------------------------------------------------
      // INDEPENDENT AXIS ROTATION SMOOTHING
      // --------------------------------------------------

      const positionAlpha = getSmoothingAlpha(0.055);
      const scaleAlpha = getSmoothingAlpha(0.10);

      // Restore the previous independent axis smoothing.
      const rotationAlpha = getSmoothingAlpha(0.09);

      const smoothedRotation = storedFromQuat(
        quatFromStored(selectedObject.rotation).slerp(
          control.quat,
          rotationAlpha
        )
      );

      const movedObjects = sceneObjectsRef.current.map(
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

            rotation: smoothedRotation,
          };
        }
      );

      const updatedObjects = constrainScene(
        sceneObjectsRef.current,
        movedObjects
      );

      const contained = workspaceModeRef?.current === "virtual"
        ? constrainObjectsToRoom(updatedObjects)
        : updatedObjects;
      sceneObjectsRef.current = contained;
      setSceneObjects(contained);

      gesture.lastUpdateAt = timestamp;

      return true;
    },
    [
      cameraIntrinsics,
      focalLengthPxRef,
      horizontalFovDeg,
      objectGestureRef,
      recordUndoSnapshot,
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
      videoRef,
      onLockedObjectAttempt,
    ]
  );

  return { handleSceneGesture, handleTwoHandGesture };
}