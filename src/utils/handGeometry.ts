import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import {
  estimateDepthCm,
  estimatePalmPoseConfidence,
  getPalmLengthPx,
  getPalmWidthPx,
  type CalibrationHand,
  type DepthCalibration,
} from "../vision/depthCalibration";
import {
  OneEuroFilter3D,
  projectToCameraSpace,
  estimateFingertipDepthCm,
  type SpatialPoint,
} from "../vision/spatialMapping";
import type { CameraIntrinsics } from "../vision/cameraGeometry";
export interface WorldHandLandmark {
  x: number;
  y: number;
  z: number;
}

export const CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export function drawHand(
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



// MediaPipe hand connections (21 landmarks).
export const HAND_BONES: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

/**
 * Full 21-joint 3D hand skeleton in the same camera space as the tracked
 * point. Each image landmark is back-projected with the same intrinsics,
 * at the anchor depth plus its world-landmark depth offset from the index
 * tip, then shifted so joint 8 sits exactly on the filtered anchor that
 * hit-testing uses.
 */
export function buildHandSkeleton(
  hand: NormalizedLandmark[] | null | undefined,
  worldLandmarks: WorldHandLandmark[] | null | undefined,
  anchor: SpatialPoint | null | undefined,
  imageWidth: number,
  imageHeight: number,
  focalLengthPx: number | null,
  horizontalFovDeg: number,
  cameraIntrinsics?: CameraIntrinsics | null
): SpatialPoint[] | null {
  if (!hand || hand.length < 21 || !anchor) return null;

  const anchorDepthCm = anchor.z * 100;
  const tipWorldZ = worldLandmarks?.[8]?.z ?? 0;

  const joints: SpatialPoint[] = [];

  for (let index = 0; index < 21; index++) {
    const offsetCm = worldLandmarks?.[index]
      ? (worldLandmarks[index].z - tipWorldZ) * 100
      : 0;

    const point = projectToCameraSpace({
      normalizedX: hand[index].x,
      normalizedY: hand[index].y,
      depthCm: Math.max(10, anchorDepthCm + offsetCm),
      imageWidth,
      imageHeight,
      focalLengthPx,
      horizontalFovDeg,
      mirrorX: true,
      cameraIntrinsics,
    });

    if (!point) return null;
    joints.push(point);
  }

  const dx = anchor.x - joints[8].x;
  const dy = anchor.y - joints[8].y;
  const dz = anchor.z - joints[8].z;

  return joints.map(point => ({ x: point.x + dx, y: point.y + dy, z: point.z + dz }));
}

export function estimateTrackedHandPoint(
  hand: NormalizedLandmark[],
  imageWidth: number,
  imageHeight: number,
  calibration: DepthCalibration | null,
  focalLengthPx: number | null,
  horizontalFovDeg: number,
  filter: OneEuroFilter3D,
  timestamp: number,
  cameraIntrinsics?: CameraIntrinsics | null,
  worldLandmarks?: WorldHandLandmark[] | null,
  handedness?: CalibrationHand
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

  const rawDepthCm = estimateDepthCm(
    palmWidth,
    calibration,
    palmLength,
    handedness
  );

  const poseConfidence = estimatePalmPoseConfidence(
    palmWidth,
    palmLength,
    calibration,
    handedness
  );

  // FIX: only bail out when no depth can be computed at all. Low pose
  // confidence (palm turned sideways, e.g. while rotating) used to drop the
  // hand entirely, so the tracked point vanished mid-gesture. filterDepth()
  // already ignores low-confidence samples and keeps the last stable depth.
  if (rawDepthCm === null) {
    return null;
  }

  // Each hand has its own seven-sample depth history.
  const stablePalmDepth = filter.filterDepth(
    rawDepthCm,
    poseConfidence
  );

  if (stablePalmDepth === null) {
    return null;
  }

  let fingertipDepth = stablePalmDepth;

  // Correct palm depth using the index fingertip's
  // displacement relative to the palm.
  if (
    poseConfidence >= 0.60 &&
    worldLandmarks
  ) {
    const tipEstimate = estimateFingertipDepthCm(
      stablePalmDepth,
      worldLandmarks
    );

    if (tipEstimate) {
      const correction = Math.max(
        -6,
        Math.min(
          6,
          tipEstimate.offsetCm * 0.65
        )
      );

      fingertipDepth = Math.max(
        10,
        stablePalmDepth + correction
      );
    }
  }

  const tip = hand[8];

  const candidate = projectToCameraSpace({
    normalizedX: tip.x,
    normalizedY: tip.y,

    depthCm: fingertipDepth,

    imageWidth,
    imageHeight,

    focalLengthPx,
    horizontalFovDeg,

    mirrorX: true,
    cameraIntrinsics,
  });

  return candidate
    ? filter.update(candidate, timestamp)
    : null;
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
export function estimatePalmNormal(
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

export function averagePalmNormal(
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




/**
 * IMPROVEMENT: rotation-invariant hand scale used to normalise pinch distance.
 *
 * The old code divided thumb-index distance by the 2D width of the palm
 * (index MCP -> pinky MCP). That width collapses when the palm turns toward
 * the side (exactly what happens during Y-rotation), so the pinch ratio
 * inflated, looked like "fingers opened", and the two-hand grab was released.
 *
 * The wrist -> middle-MCP length does not shrink when the palm yaws, so we use
 * whichever of the two measures is larger. The 0.72 factor keeps the value
 * close to the old palm width when the palm faces the camera, so existing
 * pinch thresholds keep working.
 */
export function getHandScale(hand: NormalizedLandmark[]): number {
  const span = Math.hypot(
    hand[5].x - hand[17].x,
    hand[5].y - hand[17].y
  );

  const length = Math.hypot(
    hand[0].x - hand[9].x,
    hand[0].y - hand[9].y
  );

  return Math.max(0.001, span, length * 0.72);
}

/** Across-palm vector (index MCP -> pinky MCP) projected on the world X/Z plane. */
export type PalmAcrossVector = { x: number; z: number };

/**
 * IMPROVEMENT: Y-rotation input.
 *
 * Instead of the palm-normal yaw (which flips by 180 degrees whenever the
 * palm passes edge-on because of the camera-facing canonicalisation), we track
 * the line across the palm in the horizontal (X/Z) plane. It never flips and
 * its angle changes smoothly as the hand twists left/right.
 *
 * Returns null when the palm is nearly edge-on (vector too short to trust).
 */
export function estimateAcrossPalmVectorXZ(
  landmarks: WorldHandLandmark[] | null
): PalmAcrossVector | null {
  if (!landmarks || landmarks.length < 18) {
    return null;
  }

  const x = landmarks[17].x - landmarks[5].x;
  const z = landmarks[17].z - landmarks[5].z;

  const magnitude = Math.hypot(x, z);

  // World landmarks are in metres; a palm is about 7 cm across.
  if (!Number.isFinite(magnitude) || magnitude < 0.02) {
    return null;
  }

  return { x, z };
}

/**
 * Signed angle (radians) the palm has twisted since `start`.
 *
 * Positive  = palm turned INWARD (pinky edge swings toward the camera,
 *             palm faces the user's body centre).
 * Negative  = palm turned outward.
 *
 * The sign is independent of which hand it is, because it is derived from
 * which side of the palm the pinky is on at the start.
 */
export function palmYawLeanRadians(
  start: PalmAcrossVector,
  current: PalmAcrossVector
): number {
  const cross = start.x * current.z - start.z * current.x;
  const dot = start.x * current.x + start.z * current.z;

  const delta = Math.atan2(cross, dot);

  return start.x >= 0 ? -delta : delta;
}
