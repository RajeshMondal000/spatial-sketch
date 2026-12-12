import * as THREE from "three";
import type { SpatialSceneObject } from "./spatialScene";
import {
    undistortNormalizedPoint,
    type CameraIntrinsics,
} from "./cameraGeometry";

export interface SpatialScreenHit {
    object: SpatialSceneObject;

    score: number;

    pointerX: number;
    pointerY: number;

    objectCenterX: number;
    objectCenterY: number;

    radiusX: number;
    radiusY: number;
}

interface SpatialHitTestOptions {
    objects: SpatialSceneObject[];

    normalizedX: number;
    normalizedY: number;

    imageWidth: number;
    imageHeight: number;

    focalLengthPx: number | null;
    horizontalFovDeg: number;

    cameraMatrix?: number[][] | null;
    cameraIntrinsics?: CameraIntrinsics | null;
}

/**
 * Finds the closest visible object in the camera's 2D image plane.
 *
 * IMPORTANT:
 * The fingertip's estimated Z coordinate is never compared
 * with the object's Z coordinate.
 *
 * The object's Z is only used to project its position and
 * approximate visible radius into image coordinates.
 */
export function findSpatialObjectAtImagePoint({
    objects,
    normalizedX,
    normalizedY,
    imageWidth,
    imageHeight,
    focalLengthPx,
    horizontalFovDeg,
    cameraMatrix,
    cameraIntrinsics,
}: SpatialHitTestOptions): SpatialScreenHit | null {
    if (
        imageWidth <= 0 ||
        imageHeight <= 0 ||
        !Number.isFinite(normalizedX) ||
        !Number.isFinite(normalizedY)
    ) {
        return null;
    }

    const fallbackFocal =
        focalLengthPx ??
        imageWidth /
        (2 * Math.tan(
            horizontalFovDeg * Math.PI / 360
        ));

    const fx =
        cameraIntrinsics?.fx ??
        cameraMatrix?.[0]?.[0] ??
        fallbackFocal;

    const fy =
        cameraIntrinsics?.fy ??
        cameraMatrix?.[1]?.[1] ??
        fx;

    const cx =
        cameraIntrinsics?.cx ??
        cameraMatrix?.[0]?.[2] ??
        imageWidth / 2;

    const cy =
        cameraIntrinsics?.cy ??
        cameraMatrix?.[1]?.[2] ??
        imageHeight / 2;

    if (
        !Number.isFinite(fx) ||
        !Number.isFinite(fy) ||
        fx <= 0 ||
        fy <= 0
    ) {
        return null;
    }

    // Camera preview is horizontally mirrored.
    const corrected = cameraIntrinsics
        ? undistortNormalizedPoint(
            normalizedX,
            normalizedY,
            imageWidth,
            imageHeight,
            cameraIntrinsics
        )
        : { x: normalizedX, y: normalizedY };

    const pointerX =
        (1 - corrected.x) * imageWidth;

    const pointerY =
        corrected.y * imageHeight;

    const hits: SpatialScreenHit[] = [];

    for (const object of objects) {
        if (
            !object.visible ||
            !Number.isFinite(object.position.z) ||
            object.position.z <= 0
        ) {
            continue;
        }


        // --------------------------------------------------
        // EXACT 3D DRAWING GEOMETRY HIT TEST
        // --------------------------------------------------

        if (
            object.type === "drawing" &&
            object.drawingSegments?.length
        ) {
            const rotation = new THREE.Euler(
                THREE.MathUtils.degToRad(-object.rotation.x),
                THREE.MathUtils.degToRad(object.rotation.y),
                THREE.MathUtils.degToRad(-object.rotation.z),
                "XYZ"
            );

            // Match the transform used by SpatialAROverlay.
            const objectMatrix = new THREE.Matrix4().compose(
                new THREE.Vector3(
                    -object.position.x,
                    -object.position.y,
                    object.position.z
                ),

                new THREE.Quaternion().setFromEuler(rotation),

                new THREE.Vector3(
                    object.scale,
                    object.scale,
                    object.scale
                )
            );

            // Match the existing cameraSpace rotation.
            const cameraObjectMatrix =
                new THREE.Matrix4()
                    .makeRotationX(Math.PI)
                    .multiply(objectMatrix);

            const projectDrawingPoint = (
                localPoint: { x: number; y: number; z: number }
            ) => {
                const cameraPoint = new THREE.Vector3(
                    -localPoint.x,
                    -localPoint.y,
                    localPoint.z
                ).applyMatrix4(cameraObjectMatrix);

                const depth = -cameraPoint.z;

                if (depth <= 0.001) return null;

                return {
                    x: imageWidth - (
                        cx + fx * cameraPoint.x / depth
                    ),

                    y:
                        cy - fy * cameraPoint.y / depth,
                };
            };

            const center = projectDrawingPoint({
                x: 0,
                y: 0,
                z: 0,
            });

            let closestDistance = Infinity;

            const HIT_RADIUS_PX = 26;

            for (const segment of object.drawingSegments) {
                for (let i = 1; i < segment.length; i++) {
                    const a = projectDrawingPoint(
                        segment[i - 1]
                    );

                    const b = projectDrawingPoint(
                        segment[i]
                    );

                    if (!a || !b) continue;

                    const dx = b.x - a.x;
                    const dy = b.y - a.y;

                    const lengthSquared =
                        dx * dx + dy * dy;

                    const t = lengthSquared > 0.0001
                        ? Math.max(
                            0,
                            Math.min(
                                1,
                                (
                                    (pointerX - a.x) * dx +
                                    (pointerY - a.y) * dy
                                ) / lengthSquared
                            )
                        )
                        : 0;

                    const nearestX = a.x + t * dx;
                    const nearestY = a.y + t * dy;

                    const distance = Math.hypot(
                        pointerX - nearestX,
                        pointerY - nearestY
                    );

                    closestDistance = Math.min(
                        closestDistance,
                        distance
                    );
                }
            }

            if (closestDistance <= HIT_RADIUS_PX && center) {
                hits.push({
                    object,

                    score:
                        closestDistance / HIT_RADIUS_PX,

                    pointerX,
                    pointerY,

                    objectCenterX: center.x,
                    objectCenterY: center.y,

                    radiusX: HIT_RADIUS_PX,
                    radiusY: HIT_RADIUS_PX,
                });
            }

            // Don't use the generic bounding-radius test
            // for drawings. Their actual geometry was tested above.
            continue;
        }


        const z = object.position.z;

        // Project the object's centre into the camera image.
        const objectCenterX =
            imageWidth -
            cx +
            fx * object.position.x / z;

        const objectCenterY =
            cy -
            fy * object.position.y / z;

        const dimensions = object.dimensions ?? {
            x: 0.12,
            y: 0.12,
            z: 0.12,
        };

        // Use the object's actual dimensions rather than a fixed
        // radius for every primitive.
        const radiusMeters =
            0.5 *
            Math.hypot(
                dimensions.x,
                dimensions.y,
                dimensions.z
            ) *
            object.scale;

        // Project the conservative bounding radius into image pixels.
        const radiusX = Math.max(
            8,
            (fx * radiusMeters) / z + 5
        );

        const radiusY = Math.max(
            8,
            (fy * radiusMeters) / z + 5
        );

        const normalizedDistance = Math.hypot(
            (pointerX - objectCenterX) / radiusX,
            (pointerY - objectCenterY) / radiusY
        );

        if (normalizedDistance <= 1.0) {
            hits.push({
                object,
                score: normalizedDistance,
                pointerX,
                pointerY,
                objectCenterX,
                objectCenterY,
                radiusX,
                radiusY,
            });
        }
    }

    if (hits.length === 0) {
        return null;
    }

    // IMPROVEMENT: when several objects overlap the fingertip, prefer the
    // one closest to the camera (what the user actually sees on top).
    // Previously the object whose centre was nearest won, even if it was
    // hidden behind another one. Objects at almost the same depth (within
    // 8%) are still ordered by how close the fingertip is to their centre.
    const nearestZ = Math.min(
        ...hits.map((hit) => hit.object.position.z)
    );

    const frontHits = hits.filter(
        (hit) => hit.object.position.z <= nearestZ * 1.08
    );

    return frontHits.reduce((best, hit) =>
        hit.score < best.score ? hit : best
    );
}
/** True when the hand is close enough in depth to touch the object.
 *  Without a hand depth (no palm calibration) depth cannot be checked. */
export function isWithinDepthReach(
    object: { position: { z: number }; dimensions?: { z: number }; scale: number },
    hand: { z: number } | null
): boolean {
    if (!hand) return true;
    const halfDepth = 0.5 * (object.dimensions?.z ?? 0.12) * object.scale;
    return Math.abs(hand.z - object.position.z) <= 0.08 + halfDepth;
}
