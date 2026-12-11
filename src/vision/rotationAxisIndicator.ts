import * as THREE from "three";
import type { SpatialSceneObject } from "./spatialScene";

const MIN_DELTA_DEG = 0.25;
const HOLD_MS = 350;

const wrap = (d: number) => {
  d %= 360;
  return d > 180 ? d - 360 : d < -180 ? d + 360 : d;
};

/** Small dotted line along the axis an object is currently rotating about. */
export function createRotationAxisIndicator(scene: THREE.Scene) {
  const geometry = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(),
    new THREE.Vector3(0, 0, 1),
  ]);
  const material = new THREE.LineDashedMaterial({
    color: 0xffffff,
    dashSize: 0.012,
    gapSize: 0.012,
    depthTest: false,
    transparent: true,
  });
  const line = new THREE.Line(geometry, material);
  line.visible = false;
  line.frustumCulled = false;
  line.renderOrder = 999;
  scene.add(line);

  const last = new Map<string, { x: number; y: number; z: number }>();
  let activeId: string | null = null;
  let axis = 0;
  let activeAt = 0;
  let layer: "front" | "behind" = "behind";
  let shown = false;

  const box = new THREE.Box3();
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  const dir = new THREE.Vector3();
  const euler = new THREE.Euler();
  const quat = new THREE.Quaternion();
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();

  return {
    /** Call once per frame after object transforms are synced. */
    track(
      objects: SpatialSceneObject[],
      visuals: Map<string, { root: THREE.Object3D }>,
      now: number
    ) {
      for (const o of objects) {
        const p = last.get(o.id);
        const r = o.rotation;
        if (p) {
          const d = [Math.abs(wrap(r.x - p.x)), Math.abs(wrap(r.y - p.y)), Math.abs(wrap(r.z - p.z))];
          const m = Math.max(...d);
          if (m > MIN_DELTA_DEG) {
            activeId = o.id;
            axis = d.indexOf(m);
            activeAt = now;
            layer = o.personLayer === "front" ? "front" : "behind";
          }
        }
        last.set(o.id, { x: r.x, y: r.y, z: r.z });
      }

      const root = activeId ? visuals.get(activeId)?.root : null;
      const object = objects.find((o) => o.id === activeId);
      shown = Boolean(root && object?.visible && now - activeAt < HOLD_MS);
      if (!shown || !root) return;

      // Rotation axis in the parent's space for an XYZ Euler, then to world.
      if (axis === 0) dir.set(1, 0, 0);
      else if (axis === 1) dir.set(0, 1, 0).applyEuler(euler.set(root.rotation.x, 0, 0));
      else dir.set(0, 0, 1).applyEuler(euler.set(root.rotation.x, root.rotation.y, 0));
      root.parent?.getWorldQuaternion(quat);
      dir.applyQuaternion(quat).normalize();

      box.setFromObject(root);
      box.getCenter(center);
      box.getSize(size);
      const length =
        Math.abs(dir.x) * size.x + Math.abs(dir.y) * size.y + Math.abs(dir.z) * size.z;

      a.copy(center).addScaledVector(dir, -length / 2);
      b.copy(center).addScaledVector(dir, length / 2);
      geometry.setFromPoints([a, b]);
      line.computeLineDistances();
    },
    /** Call before each render pass so the line only draws in its layer. */
    setLayer(current: "front" | "behind") {
      line.visible = shown && current === layer;
    },
    dispose() {
      scene.remove(line);
      geometry.dispose();
      material.dispose();
    },
  };
}
