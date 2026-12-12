import type { SpatialPoint } from "./spatialMapping";
import { getSceneControls } from "../state/sceneControls";

/** Pivot of the scene yaw: 1.4 m in front of the camera (must match the renderer). */
export const SCENE_PIVOT_Z = 1.4;

const rad = (yawDeg: number) => (yawDeg * Math.PI) / 180;

/** Scene-local (stored) coordinates -> camera coordinates, exactly as rendered. */
export function sceneToCamera(p: SpatialPoint, yawDeg = getSceneControls().yaw): SpatialPoint {
  if (!yawDeg) return p;
  const t = rad(yawDeg), c = Math.cos(t), s = Math.sin(t), dz = p.z - SCENE_PIVOT_Z;
  return { ...p, x: p.x * c + dz * s, z: -p.x * s + dz * c + SCENE_PIVOT_Z };
}

/** Camera coordinates -> scene-local (stored) coordinates (inverse of the above). */
export function cameraToScene(p: SpatialPoint, yawDeg = getSceneControls().yaw): SpatialPoint {
  if (!yawDeg) return p;
  const t = rad(yawDeg), c = Math.cos(t), s = Math.sin(t), dz = p.z - SCENE_PIVOT_Z;
  return { ...p, x: p.x * c - dz * s, z: p.x * s + dz * c + SCENE_PIVOT_Z };
}
