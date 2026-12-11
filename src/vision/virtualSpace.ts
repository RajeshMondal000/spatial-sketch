// Virtual Space: room geometry, object containment and 3D hand skeletons.
// Everything is in the same camera space as the AR scene, so rendering and
// gesture hit-testing stay aligned. Renderer-local coords map a spatial
// point p (x right, y up, z depth, metres) to (-p.x, -p.y, p.z).
import * as THREE from "three";
import type { SpatialSceneObject } from "./spatialScene";
import type { SpatialPoint } from "./spatialMapping";
import { getColliders } from "./sceneInteraction";
import { HAND_BONES } from "../utils/handGeometry";

// Room interior in spatial coordinates.
export const VIRTUAL_ROOM = {
    minX: -1.3, maxX: 1.3,
    minY: -0.35, maxY: 1.85, // floor .. top of walls
    minZ: 0.3, maxZ: 2.5,
} as const;

// --------------------------------------------------
// CONTAINMENT: keep objects (and whole groups) inside the room
// --------------------------------------------------

function boundsOf(object: SpatialSceneObject) {
    const min = new THREE.Vector3(Infinity, Infinity, Infinity);
    const max = new THREE.Vector3(-Infinity, -Infinity, -Infinity);

    for (const box of getColliders(object)) {
        for (let axis = 0; axis < 3; axis++) {
            // Half-extent of an oriented box projected onto a world axis.
            const extent = box.u.reduce(
                (sum, u, i) => sum + Math.abs(u.getComponent(axis)) * box.h[i], 0
            );
            const c = box.c.getComponent(axis);
            min.setComponent(axis, Math.min(min.getComponent(axis), c - extent));
            max.setComponent(axis, Math.max(max.getComponent(axis), c + extent));
        }
    }
    return { min, max };
}

function axisShift(lo: number, hi: number, min: number, max: number) {
    if (hi - lo > max - min) return (min + max) / 2 - (lo + hi) / 2; // too big: centre it
    if (lo < min) return min - lo;
    if (hi > max) return max - hi;
    return 0;
}

/** Returns the same array when nothing had to move. */
export function constrainObjectsToRoom(
    objects: SpatialSceneObject[]
): SpatialSceneObject[] {
    const groups = new Map<string, SpatialSceneObject[]>();
    for (const object of objects) {
        const key = object.groupId ?? object.id;
        groups.set(key, [...(groups.get(key) ?? []), object]);
    }

    const shifts = new Map<string, THREE.Vector3>();
    const room = VIRTUAL_ROOM;

    for (const [key, members] of groups) {
        const min = new THREE.Vector3(Infinity, Infinity, Infinity);
        const max = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
        members.forEach(member => {
            const b = boundsOf(member);
            min.min(b.min);
            max.max(b.max);
        });
        if (!Number.isFinite(min.x)) continue;

        const shift = new THREE.Vector3(
            axisShift(min.x, max.x, room.minX, room.maxX),
            axisShift(min.y, max.y, room.minY, room.maxY),
            axisShift(min.z, max.z, room.minZ, room.maxZ),
        );
        if (shift.lengthSq() > 1e-12) shifts.set(key, shift);
    }

    if (shifts.size === 0) return objects;

    return objects.map(object => {
        const shift = shifts.get(object.groupId ?? object.id);
        return shift
            ? {
                ...object,
                position: {
                    x: object.position.x + shift.x,
                    y: object.position.y + shift.y,
                    z: object.position.z + shift.z,
                },
            }
            : object;
    });
}

// --------------------------------------------------
// ROOM RENDERING
// --------------------------------------------------

export function createVirtualRoom(): THREE.Group {
    const r = VIRTUAL_ROOM;
    const width = r.maxX - r.minX;
    const height = r.maxY - r.minY;
    const depth = r.maxZ - r.minZ;
    const centerZ = (r.minZ + r.maxZ) / 2;
    const floorY = -r.minY;              // local y of the floor
    const midY = -(r.minY + r.maxY) / 2; // local y of the wall centres

    const room = new THREE.Group();
    room.name = "VirtualRoom";

    const surface = (w: number, h: number, color: number, opacity: number) => {
        const mesh = new THREE.Mesh(
            new THREE.PlaneGeometry(w, h),
            new THREE.MeshBasicMaterial({
                color, transparent: true, opacity,
                side: THREE.DoubleSide, depthWrite: false,
            })
        );
        mesh.renderOrder = -2;
        return mesh;
    };

    const grid = (size: number, divisions: number, color: number) => {
        const helper = new THREE.GridHelper(size, divisions, color, color);
        (helper.material as THREE.Material).transparent = true;
        (helper.material as THREE.Material).opacity = 0.55;
        helper.renderOrder = -1;
        return helper;
    };

    // Floor
    const floor = surface(width, depth, 0x16304f, 0.95);
    floor.rotation.x = Math.PI / 2;
    floor.position.set(0, floorY, centerZ);
    const floorGrid = grid(Math.max(width, depth), 24, 0x4a8fc7);
    floorGrid.scale.set(width / Math.max(width, depth), 1, depth / Math.max(width, depth));
    floorGrid.position.set(0, floorY - 0.001, centerZ);
    room.add(floor, floorGrid);

    // Back wall
    const back = surface(width, height, 0x12233b, 0.9);
    back.position.set(0, midY, r.maxZ);
    const backGrid = grid(1, 12, 0x3b6ea5);
    backGrid.rotation.x = Math.PI / 2;
    backGrid.scale.set(width, 1, height);
    backGrid.position.set(0, midY, r.maxZ - 0.001);
    room.add(back, backGrid);

    // Side walls
    for (const x of [r.minX, r.maxX]) {
        const wall = surface(depth, height, 0x152842, 0.9);
        wall.rotation.y = Math.PI / 2;
        wall.position.set(-x, midY, centerZ);
        const wallGrid = grid(1, 12, 0x3b6ea5);
        wallGrid.rotation.z = Math.PI / 2;
        wallGrid.scale.set(height, 1, depth);
        wallGrid.position.set(-x, midY, centerZ);
        room.add(wall, wallGrid);
    }

    // Depth reference lines every 50 cm.
    const marker = new THREE.LineBasicMaterial({ color: 0x7dd3fc });
    for (let z = 0.5; z < r.maxZ; z += 0.5) {
        room.add(new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(-width / 2, floorY - 0.002, z),
                new THREE.Vector3(width / 2, floorY - 0.002, z),
            ]),
            marker
        ));
    }

    // Bright boundary edges: all room edges.
    const edgeMaterial = new THREE.LineBasicMaterial({ color: 0x38bdf8 });
    const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(width, height, depth)),
        edgeMaterial
    );
    edges.position.set(0, midY, centerZ);
    edges.renderOrder = 1;
    room.add(edges);

    const axes = new THREE.AxesHelper(0.15);
    axes.position.set(0, floorY - 0.003, r.minZ + 0.2);
    room.add(axes);

    return room;
}

export function disposeObject3D(root: THREE.Object3D) {
    root.traverse(child => {
        const item = child as THREE.Mesh;
        item.geometry?.dispose();
        const material = item.material;
        if (Array.isArray(material)) material.forEach(entry => entry.dispose());
        else material?.dispose();
    });
    root.parent?.remove(root);
}

// --------------------------------------------------
// HAND SKELETONS (21 joints + bones per hand)
// --------------------------------------------------

export function createHandSkeletons(parent: THREE.Object3D) {
    const jointGeometry = new THREE.SphereGeometry(0.006, 10, 8);
    const boneGeometry = new THREE.CylinderGeometry(0.0035, 0.0035, 1, 8);
    boneGeometry.translate(0, 0.5, 0);
    const up = new THREE.Vector3(0, 1, 0);
    const direction = new THREE.Vector3();

    const hands = [0x38bdf8, 0xa78bfa].map(color => {
        const group = new THREE.Group();
        group.visible = false;
        const jointMaterial = new THREE.MeshBasicMaterial({ color: 0xffffff });
        const boneMaterial = new THREE.MeshBasicMaterial({ color });
        const add = (geometry: THREE.BufferGeometry, material: THREE.Material) => {
            const mesh = new THREE.Mesh(geometry, material);
            mesh.frustumCulled = false;
            group.add(mesh);
            return mesh;
        };
        const joints = Array.from({ length: 21 }, (_, i) =>
            add(jointGeometry, i > 0 && i % 4 === 0 ? boneMaterial : jointMaterial));
        const bones = HAND_BONES.map(() => add(boneGeometry, boneMaterial));
        parent.add(group);
        return { group, joints, bones, materials: [jointMaterial, boneMaterial] };
    });

    const sync = (skeletons: ReadonlyArray<SpatialPoint[] | null>, visible: boolean) => {
        hands.forEach((hand, index) => {
            const points = visible ? skeletons[index] : null;
            hand.group.visible = Boolean(points && points.length >= 21);
            if (!points || !hand.group.visible) return;

            points.forEach((p, i) => hand.joints[i]?.position.set(-p.x, -p.y, p.z));

            HAND_BONES.forEach(([from, to], i) => {
                const bone = hand.bones[i];
                const start = hand.joints[from].position;
                direction.subVectors(hand.joints[to].position, start);
                const length = direction.length();
                bone.visible = length > 1e-5;
                if (!bone.visible) return;
                bone.position.copy(start);
                bone.scale.set(1, length, 1);
                bone.quaternion.setFromUnitVectors(up, direction.divideScalar(length));
            });
        });
    };

    const dispose = () => {
        hands.forEach(hand => {
            parent.remove(hand.group);
            hand.materials.forEach(material => material.dispose());
        });
        jointGeometry.dispose();
        boneGeometry.dispose();
    };

    return { sync, dispose };
}
