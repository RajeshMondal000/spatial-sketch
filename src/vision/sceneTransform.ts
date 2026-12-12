import type { SpatialPoint } from "./spatialMapping";
import { getEffectiveSceneYaw } from "../state/sceneControls";

/** Pivot of the scene yaw: 1.4 m in front of the camera (must match the renderer). */
export const SCENE_PIVOT_Z = 1.4;

const rad = (yawDeg: number) => (yawDeg * Math.PI) / 180;

/** Scene-local (stored) coordinates -> camera coordinates, matching the renderer. */
export function sceneToCamera(
  point: SpatialPoint,
  yawDeg = getEffectiveSceneYaw(),
): SpatialPoint {
  if (!yawDeg) return point;

  const theta = rad(yawDeg);
  const cosine = Math.cos(theta);
  const sine = Math.sin(theta);
  const relativeZ = point.z - SCENE_PIVOT_Z;

  return {
    ...point,
    x: point.x * cosine - relativeZ * sine,
    z: point.x * sine + relativeZ * cosine + SCENE_PIVOT_Z,
  };
}

/** Camera coordinates -> scene-local (stored) coordinates. */
export function cameraToScene(
  point: SpatialPoint,
  yawDeg = getEffectiveSceneYaw(),
): SpatialPoint {
  if (!yawDeg) return point;

  const theta = rad(yawDeg);
  const cosine = Math.cos(theta);
  const sine = Math.sin(theta);
  const relativeZ = point.z - SCENE_PIVOT_Z;

  return {
    ...point,
    x: point.x * cosine + relativeZ * sine,
    z: -point.x * sine + relativeZ * cosine + SCENE_PIVOT_Z,
  };
}
