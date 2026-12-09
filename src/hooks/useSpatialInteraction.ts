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
  estimatePalmNormal,
  type WorldHandLandmark,
} from "../utils/handGeometry";
import {
  undistortNormalizedPoint,
  type CameraIntrinsics,
} from "../vision/cameraGeometry";
import { findSpatialObjectAtImagePoint } from "../vision/spatialHitTest";
import {
  OneEuroFilter3D,
  type SpatialPoint,
} from "../vision/spatialMapping";
import type { SpatialSceneObject } from "../vision/spatialScene";
import type { StereoCalibration } from "../vision/stereoReconstruction";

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
  selectedSceneObjectIdRef: MutableRefObject<string | null>;
  setGrabFeedback: (next: GrabbedObjectInfo | null) => void;
  setInteractionMessage: Dispatch<SetStateAction<string>>;
  setSceneObjects: Dispatch<SetStateAction<SpatialSceneObject[]>>;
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
  selectedSceneObjectIdRef,
  setGrabFeedback,
  setInteractionMessage,
  setSceneObjects,
  setSelectedSceneObjectId,
  setTwoHandActive,
  setTwoHandStatus,
  stereoCalibrationRef,
  twoHandGestureRef,
  twoHandStatusRef,
  videoRef,
}: GestureOptions) {
  // Dedicated pointer filters. These stabilize the actual
  // interaction coordinates even when depth is locked.
  const pointerFiltersRef = useRef([
    new OneEuroFilter3D(),
    new OneEuroFilter3D(),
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

      const palmSpan = Math.max(
        0.001,
        distance2D(landmarks[5], landmarks[17])
      );

      const rawPinchRatio = pinchDistance / palmSpan;

      // Smooth each hand independently.
      const previousRatio = pinchRatioFiltersRef.current[handIndex];

      const smoothedPinchRatio =
        previousRatio === null
          ? rawPinchRatio
          : previousRatio +
          0.35 * (rawPinchRatio - previousRatio);

      pinchRatioFiltersRef.current[handIndex] = smoothedPinchRatio;

      let pinching = gesture.pinching;

      // Start only after the pinch remains stable briefly.
      if (!gesture.pinching) {
        releaseCandidateSinceRef.current[handIndex] = null;

        if (smoothedPinchRatio < 0.40) {
          if (pinchCandidateSinceRef.current[handIndex] === null) {
            pinchCandidateSinceRef.current[handIndex] = timestamp;
          }

          if (
            timestamp -
            pinchCandidateSinceRef.current[handIndex]! >=
            60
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

        if (smoothedPinchRatio > 0.62) {
          if (releaseCandidateSinceRef.current[handIndex] === null) {
            releaseCandidateSinceRef.current[handIndex] = timestamp;
          }

          if (
            timestamp -
            releaseCandidateSinceRef.current[handIndex]! >=
            140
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

      const filteredPointer =
        pointerFiltersRef.current[handIndex].update(
          {
            x: rawIndexTip.x,
            y: rawIndexTip.y,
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
      const hit = findSpatialObjectAtImagePoint({
        objects: sceneObjectsRef.current,

        normalizedX: indexTip.x,
        normalizedY: indexTip.y,

        imageWidth: width,
        imageHeight: height,

        focalLengthPx: focalLengthPxRef.current,
        horizontalFovDeg,

        cameraMatrix: matrix ?? null,
        cameraIntrinsics: activeIntrinsics,
      });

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

      // Keep trying to acquire an object while the pinch is
      // held. This prevents a missed first frame from blocking
      // the entire grab attempt.
      if (
        gesture.pinching &&
        pinching &&
        !gesture.grabbedObjectId &&
        hit
      ) {
        const nearestObject = hit.object;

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
          const handOnObjectPlane = getPointOnDepthPlane(
            nearestObject.position.z
          );

          gesture.offset = {
            x: nearestObject.position.x - handOnObjectPlane.x,
            y: nearestObject.position.y - handOnObjectPlane.y,
            z: 0,
          };
        }

        selectedSceneObjectIdRef.current = nearestObject.id;
        setSelectedSceneObjectId(nearestObject.id);

        setInteractionMessage(`GRABBED · ${nearestObject.name}`);

        setGrabFeedback({
          objectId: nearestObject.id,
          objectName: nearestObject.name,
          mode: "one-hand",
        });
      } else if (pinchStarted && !hit) {
        setInteractionMessage(
          "Pinch detected. Move your fingertip over an object to grab it."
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

        const updated = sceneObjectsRef.current.map(
          (object) =>
            object.id === id
              ? {
                ...object,
                position: smoothedPosition,
              }
              : object
        );

        sceneObjectsRef.current = updated;
        setSceneObjects(updated);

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
      setSelectedSceneObjectId,
      stereoCalibrationRef,
      videoRef,
    ]
  );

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
        objectGestureRef.current = [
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

          // Palm centre is more stable than the index fingertip
          // when the fingers move during a pinch.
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

      const getPalmYaw = (
        worldHand: WorldHandLandmark[] | null
      ): number | null => {
        const normal = estimatePalmNormal(worldHand);

        if (!normal) return null;

        return Math.atan2(normal.x, -normal.z);
      };

      const getProjectionParameters = () => {
        const video = videoRef.current;

        const width = video?.videoWidth || 640;
        const height = video?.videoHeight || 480;

        const matrix = stereoCalibrationRef.current?.camera1.matrix;

        const fx =
          matrix?.[0]?.[0] ??
          focalLengthPxRef.current ??
          width / (
            2 * Math.tan(horizontalFovDeg * Math.PI / 360)
          );

        const fy = matrix?.[1]?.[1] ?? fx;
        const cx = matrix?.[0]?.[2] ?? width / 2;
        const cy = matrix?.[1]?.[2] ?? height / 2;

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

        const tip = hand[8];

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
            z: 0,
          },
          lastMoveAt: timestamp,
        };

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
        if (gesture.active) {
          const selectedObject = sceneObjectsRef.current.find(
            (object) => object.id === gesture.targetObjectId
          );

          const remainingHand = (firstHand?.length ?? 0) >= 21
            ? firstHand
            : (secondHand?.length ?? 0) >= 21
              ? secondHand
              : null;

          if (
            selectedObject &&
            remainingHand &&
            getHandMetrics(remainingHand).pinchRatio < 0.48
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

      if (
        gesture.active &&
        (
          first.pinchRatio >= 0.48 ||
          second.pinchRatio >= 0.48
        )
      ) {
        const selectedObject = sceneObjectsRef.current.find(
          (object) => object.id === gesture.targetObjectId
        );

        if (selectedObject) {
          // Continue with whichever hand is still pinching.
          if (first.pinchRatio < 0.48) {
            continueWithOneHand(
              firstHand,
              0,
              selectedObject,
              timestamp
            );

            return false;
          }

          if (second.pinchRatio < 0.48) {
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

        // Keep the object centered on the midpoint between
        // the two index fingertips.
        gesture.positionOffset = {
          x: 0,
          y: 0,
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

        // Capture each hand's horizontal orientation independently.
        gesture.startFirstPalmYaw = getPalmYaw(firstWorldHand);
        gesture.startSecondPalmYaw = getPalmYaw(secondWorldHand);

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
      const rawScaleRatio =
        handDistance / gesture.startDistancePx;

      // Ignore tiny hand-spacing variations while rotating.
      const scaleRatio =
        Math.abs(rawScaleRatio - 1) < 0.035
          ? 1
          : rawScaleRatio;

      const targetScale = Math.max(
        0.1,
        Math.min(
          5,
          gesture.startScale * scaleRatio
        )
      );

      // --------------------------------------------------
      // ROTATION: TWO-HAND SCREEN-SPACE ORIENTATION
      // --------------------------------------------------

      const rotationTarget = {
        ...gesture.startRotation,
      };

      // Z rotation: angle of the line connecting both hands
      // in the camera image plane.
      //
      // Restore the original direct angle-to-Euler mapping.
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
          pitch: Math.atan2(
            normal.y,
            Math.hypot(normal.x, normal.z)
          ),
        });

        const startAngles = getPalmAngles(
          gesture.startPalmNormal
        );

        const currentAngles = getPalmAngles(
          currentPalmNormal
        );

        // X ROTATION:
        // Keep the existing, working vertical palm-tilt behavior.
        const pitchDelta = normalizeAngle(
          currentAngles.pitch - startAngles.pitch
        );

        const pitchDegrees =
          THREE.MathUtils.radToDeg(pitchDelta) * 1.15;

        rotationTarget.x =
          gesture.startRotation.x +
          Math.max(-110, Math.min(110, pitchDegrees));
      }

      // --------------------------------------------------
      // Y ROTATION: INDEPENDENT LEFT / RIGHT PALM CONTROL
      // --------------------------------------------------

      const currentFirstYaw = getPalmYaw(firstWorldHand);
      const currentSecondYaw = getPalmYaw(secondWorldHand);

      const firstYawDelta =
        gesture.startFirstPalmYaw !== null &&
          currentFirstYaw !== null
          ? normalizeAngle(
            currentFirstYaw - gesture.startFirstPalmYaw
          )
          : 0;

      const secondYawDelta =
        gesture.startSecondPalmYaw !== null &&
          currentSecondYaw !== null
          ? normalizeAngle(
            currentSecondYaw - gesture.startSecondPalmYaw
          )
          : 0;

      // Convert each hand's yaw into an inward/outward contribution.
      // The first hand is screen-left; the second is screen-right.
      const leftContribution = firstYawDelta;
      const rightContribution = -secondYawDelta;

      // Reject sudden palm-normal flips and tracking jumps.
      const maxValidYaw = THREE.MathUtils.degToRad(35);

      const leftValid =
        Math.abs(leftContribution) < maxValidYaw;

      const rightValid =
        Math.abs(rightContribution) < maxValidYaw;

      const leftYaw = leftValid ? leftContribution : 0;
      const rightYaw = rightValid ? rightContribution : 0;

      const yawDeadzone = THREE.MathUtils.degToRad(3);

      let horizontalDelta = 0;

      // When both hands contribute in opposite directions,
      // treat them as competing inputs.
      if (
        leftValid &&
        rightValid &&
        leftYaw * rightYaw < 0
      ) {
        const difference = leftYaw + rightYaw;

        // Similar movements cancel. A significantly faster hand
        // can still control the cube, but at reduced sensitivity.
        if (Math.abs(difference) > yawDeadzone) {
          horizontalDelta = difference * 0.35;
        }
      } else {
        // One hand is moving, or both contributions agree.
        // Use the average, with reduced sensitivity when both move.
        const activeCount =
          Number(leftValid && Math.abs(leftYaw) > yawDeadzone) +
          Number(rightValid && Math.abs(rightYaw) > yawDeadzone);

        if (activeCount === 1) {
          horizontalDelta =
            Math.abs(leftYaw) > Math.abs(rightYaw)
              ? leftYaw
              : rightYaw;
        } else if (activeCount === 2) {
          horizontalDelta = (leftYaw + rightYaw) * 0.35;
        }
      }

      if (Math.abs(horizontalDelta) < yawDeadzone) {
        horizontalDelta = 0;
      }

      const yawDegrees =
        THREE.MathUtils.radToDeg(horizontalDelta) * 0.9;

      rotationTarget.y =
        gesture.startRotation.y +
        Math.max(-110, Math.min(110, yawDegrees));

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
        x: currentMidpoint.x,
        y: currentMidpoint.y,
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
      const horizontalRotationAlpha = getSmoothingAlpha(0.12);

      const smoothedRotation = {
        // X: Preserve the existing working vertical rotation.
        x:
          selectedObject.rotation.x +
          rotationAlpha *
          (rotationTarget.x - selectedObject.rotation.x),

        // Y: Restore the original horizontal rotation smoothing.
        y:
          selectedObject.rotation.y +
          horizontalRotationAlpha *
          (rotationTarget.y - selectedObject.rotation.y),

        // Z: Smooth the direct screen-space rotation independently.
        z:
          selectedObject.rotation.z +
          rotationAlpha *
          (rotationTarget.z - selectedObject.rotation.z),
      };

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

            rotation: smoothedRotation,
          };
        }
      );

      sceneObjectsRef.current = updatedObjects;
      setSceneObjects(updatedObjects);

      gesture.lastUpdateAt = timestamp;

      return true;
    },
    [
      focalLengthPxRef,
      horizontalFovDeg,
      objectGestureRef,
      sceneObjectsRef,
      selectedSceneObjectIdRef,
      setGrabFeedback,
      setInteractionMessage,
      setSceneObjects,
      setSelectedSceneObjectId,
      setTwoHandActive,
      setTwoHandStatus,
      stereoCalibrationRef,
      twoHandGestureRef,
      twoHandStatusRef,
      videoRef,
    ]
  );

  return { handleSceneGesture, handleTwoHandGesture };
}