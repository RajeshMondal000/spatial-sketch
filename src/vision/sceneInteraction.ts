// Colliders, grouping and screen-space picking for scene objects.
import * as THREE from "three";
import type { SpatialSceneObject } from "./spatialScene";
import type { SpatialPoint } from "./spatialMapping";

export type ScreenProjector = {
    // Normalised, mirrored display coordinates (0..1).
    project: (p: SpatialPoint) => { x: number; y: number } | null;
    aspect: number; // image width / height
};

type Box = { c: THREE.Vector3; u: THREE.Vector3[]; h: number[] };

const DEG = THREE.MathUtils.degToRad;
const MAX_SUBSTEPS = 15;
const SUBSTEP_METERS = 0.008;

// Same convention as the renderers.
function quatOf(o: SpatialSceneObject) {
    return new THREE.Quaternion().setFromEuler(
        new THREE.Euler(DEG(o.rotation.x), DEG(-o.rotation.y), DEG(-o.rotation.z), "XYZ")
    );
}

const vec = (p: SpatialPoint) => new THREE.Vector3(p.x, p.y, p.z);

function axesOf(q: THREE.Quaternion) {
    return [
        new THREE.Vector3(1, 0, 0).applyQuaternion(q),
        new THREE.Vector3(0, 1, 0).applyQuaternion(q),
        new THREE.Vector3(0, 0, 1).applyQuaternion(q),
    ];
}

export function getColliders(o: SpatialSceneObject): Box[] {
    const q = quatOf(o);

    if (o.type !== "drawing" || !o.drawingSegments) {
        const d = o.dimensions ?? { x: 0.12, y: 0.12, z: 0.12 };
        return [{
            c: vec(o.position),
            u: axesOf(q),
            h: [d.x * o.scale / 2, d.y * o.scale / 2, d.z * o.scale / 2],
        }];
    }

    // Drawings: thin boxes along the strokes, so hollow shapes stay hollow.
    const boxes: Box[] = [];
    o.drawingSegments.forEach((segment, s) => {
        const r = Math.max((o.drawingSegmentThicknesses?.[s] ?? 0.003) / 2, 0.006);
        const step = Math.max(1, Math.floor((segment.length - 1) / 16));

        for (let i = 0; i < segment.length - 1; i += step) {
            const [a, b] = [segment[i], segment[Math.min(i + step, segment.length - 1)]]
                .map(p => vec(p).multiplyScalar(o.scale).applyQuaternion(q).add(vec(o.position)));
            const dir = b.clone().sub(a);
            const length = dir.length();
            if (length < 1e-6) continue;
            const axis = new THREE.Quaternion().setFromUnitVectors(
                new THREE.Vector3(1, 0, 0), dir.normalize()
            );
            boxes.push({
                c: a.add(b).multiplyScalar(0.5),
                u: axesOf(axis),
                h: [length / 2, r, r],
            });
        }
    });
    return boxes;
}

// Separating-axis test. Returns the push that moves A out of B, or null.
function penetration(a: Box, b: Box): THREE.Vector3 | null {
    const delta = a.c.clone().sub(b.c);
    if (delta.length() > Math.hypot(...a.h) + Math.hypot(...b.h)) return null;

    const axes = [...a.u, ...b.u];
    for (const u of a.u) for (const v of b.u) {
        const cross = new THREE.Vector3().crossVectors(u, v);
        if (cross.lengthSq() > 1e-6) axes.push(cross.normalize());
    }

    let best = Infinity;
    const push = new THREE.Vector3();
    for (const axis of axes) {
        const radius = (box: Box) =>
            box.u.reduce((sum, u, i) => sum + Math.abs(u.dot(axis)) * box.h[i], 0);
        const distance = delta.dot(axis);
        const overlap = radius(a) + radius(b) - Math.abs(distance);
        if (overlap <= 0) return null;
        if (overlap < best) {
            best = overlap;
            push.copy(axis).multiplyScalar((distance < 0 ? -1 : 1) * (overlap + 0.0005));
        }
    }
    return push;
}

function deepestPush(moving: Box[], fixed: Box[]) {
    let result: THREE.Vector3 | null = null;
    for (const a of moving) for (const b of fixed) {
        const push = penetration(a, b);
        if (push && (!result || push.lengthSq() > result.lengthSq())) result = push;
    }
    return result;
}

function sameTransform(a: SpatialSceneObject, b: SpatialSceneObject) {
    return a.scale === b.scale &&
        (["x", "y", "z"] as const).every(k =>
            a.position[k] === b.position[k] && a.rotation[k] === b.rotation[k]);
}

// Applies the driver's change (from -> to) to another member of its group.
function follow(m: SpatialSceneObject, from: SpatialSceneObject, to: SpatialSceneObject) {
    const dq = quatOf(to).multiply(quatOf(from).invert());
    const ratio = to.scale / from.scale;
    const p = vec(m.position).sub(vec(from.position))
        .multiplyScalar(ratio).applyQuaternion(dq).add(vec(to.position));
    const e = new THREE.Euler().setFromQuaternion(dq.multiply(quatOf(m)), "XYZ");
    const toDeg = THREE.MathUtils.radToDeg;

    return {
        ...m,
        position: { x: p.x, y: p.y, z: p.z },
        rotation: { x: toDeg(e.x), y: -toDeg(e.y), z: -toDeg(e.z) },
        scale: m.scale * ratio,
    };
}

/**
 * Call for every move/rotate/scale: grouped objects follow each other and
 * solid objects stop at (and slide along) each other's boundaries.
 */
export function constrainScene(
    previous: SpatialSceneObject[],
    next: SpatialSceneObject[]
): SpatialSceneObject[] {
    const before = new Map(previous.map(o => [o.id, o]));
    const target = next.find(o => {
        const old = before.get(o.id);
        return old && !sameTransform(old, o);
    });
    if (!target) return next;

    const start = before.get(target.id)!;
    const members = previous.filter(o =>
        o.id === start.id || (start.groupId && o.groupId === start.groupId));
    const memberIds = new Set(members.map(o => o.id));

    // Pairs that already overlap are ignored so they can be pulled apart.
    const startBoxes = members.flatMap(getColliders);
    const obstacles = previous
        .filter(o => o.visible && !memberIds.has(o.id))
        .map(getColliders)
        .filter(boxes => !deepestPush(startBoxes, boxes))
        .flat();

    const distance = vec(target.position).distanceTo(vec(start.position));
    const steps = Math.min(MAX_SUBSTEPS, Math.max(1, Math.ceil(distance / SUBSTEP_METERS)));
    const mix = (a: number, b: number, t: number) => a + (b - a) * t;
    const offset = new THREE.Vector3();
    let accepted = members;

    for (let step = 1; step <= steps; step++) {
        const t = step / steps;
        const driver = {
            ...target,
            position: {
                x: mix(start.position.x, target.position.x, t) + offset.x,
                y: mix(start.position.y, target.position.y, t) + offset.y,
                z: mix(start.position.z, target.position.z, t) + offset.z,
            },
            rotation: {
                x: mix(start.rotation.x, target.rotation.x, t),
                y: mix(start.rotation.y, target.rotation.y, t),
                z: mix(start.rotation.z, target.rotation.z, t),
            },
            scale: mix(start.scale, target.scale, t),
        };
        let candidate = members.map(m => m.id === start.id ? driver : follow(m, start, driver));
        let free = false;

        for (let attempt = 0; attempt < 5 && !free; attempt++) {
            const push = deepestPush(candidate.flatMap(getColliders), obstacles);
            if (!push) {
                free = true;
                break;
            }
            offset.add(push);
            candidate = candidate.map(o => ({
                ...o,
                position: {
                    x: o.position.x + push.x,
                    y: o.position.y + push.y,
                    z: o.position.z + push.z,
                },
            }));
        }

        // Never move an object behind the camera or into a wedge.
        if (!free || candidate.some(o => o.position.z < 0.1)) break;
        accepted = candidate;
    }

    const result = new Map(accepted.map(o => [o.id, o]));
    return next.map(o => result.get(o.id) ?? o);
}

// World-space polylines used for picking and snapping.
export function getOutline(o: SpatialSceneObject): SpatialPoint[][] {
    const q = quatOf(o);
    if (o.type === "drawing" && o.drawingSegments) {
        return o.drawingSegments.map(segment => segment.map(p =>
            vec(p).multiplyScalar(o.scale).applyQuaternion(q).add(vec(o.position))));
    }
    const [box] = getColliders(o);
    const corner = (i: number) => box.u.reduce(
        (p, u, k) => p.addScaledVector(u, (i >> k & 1 ? 1 : -1) * box.h[k]), box.c.clone());
    return [0, 1, 2].flatMap(k =>
        [0, 1, 2, 3, 4, 5, 6, 7].filter(i => !(i >> k & 1))
            .map(i => [corner(i), corner(i | (1 << k))]));
}

// Closest point of a polyline to a screen position. Distance is in UI units
// (the overlay is 1000 units wide); the 3D point comes from the target.
export function closestOnScreen(
    segments: SpatialPoint[][],
    screen: { x: number; y: number },
    view: ScreenProjector
) {
    let best: { distance: number; point: SpatialPoint; segment: number } | null = null;

    for (let s = 0; s < segments.length; s++) {
        for (let i = 1; i < segments[s].length; i++) {
            const A = segments[s][i - 1], B = segments[s][i];
            const a = view.project(A), b = view.project(B);
            if (!a || !b) continue;
            const dx = b.x - a.x, dy = (b.y - a.y) / view.aspect;
            const px = screen.x - a.x, py = (screen.y - a.y) / view.aspect;
            const length = dx * dx + dy * dy;
            const t = length > 1e-9
                ? Math.max(0, Math.min(1, (px * dx + py * dy) / length))
                : 0;
            const distance = Math.hypot(px - t * dx, py - t * dy) * 1000;
            if (best && distance >= best.distance) continue;

            // Perspective-correct depth along the 3D edge.
            const u = t * A.z / (t * A.z + (1 - t) * B.z);
            best = {
                distance,
                segment: s,
                point: {
                    x: A.x + (B.x - A.x) * u,
                    y: A.y + (B.y - A.y) * u,
                    z: A.z + (B.z - A.z) * u,
                },
            };
        }
    }
    return best;
}

export function pickObject(
    objects: SpatialSceneObject[],
    screen: { x: number; y: number },
    view: ScreenProjector
): SpatialSceneObject | null {
    let picked: SpatialSceneObject | null = null;
    let score = Infinity;

    for (const o of objects) {
        if (!o.visible) continue;
        const outline = getOutline(o);
        let value = closestOnScreen(outline, screen, view)?.distance ?? Infinity;

        if (value > 30) {
            if (o.type === "drawing") continue;
            // Inside a solid object's screen bounds also counts.
            const points = outline.flat().map(view.project).filter(p => p !== null);
            const xs = points.map(p => p.x), ys = points.map(p => p.y);
            if (screen.x < Math.min(...xs) || screen.x > Math.max(...xs) ||
                screen.y < Math.min(...ys) || screen.y > Math.max(...ys)) continue;
            value = 30;
        }
        if (value < score) {
            score = value;
            picked = o;
        }
    }
    return picked;
}
