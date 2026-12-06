
import type { SpatialSceneObject } from "./spatialScene";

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
        cameraMatrix?.[0]?.[0] ?? fallbackFocal;

    const fy =
        cameraMatrix?.[1]?.[1] ?? fx;

    const cx =
        cameraMatrix?.[0]?.[2] ?? imageWidth / 2;

    const cy =
        cameraMatrix?.[1]?.[2] ?? imageHeight / 2;

    if (
        !Number.isFinite(fx) ||
        !Number.isFinite(fy) ||
        fx <= 0 ||
        fy <= 0
    ) {
        return null;
    }

    // Camera preview is horizontally mirrored.
    const pointerX =
        (1 - normalizedX) * imageWidth;

    const pointerY =
        normalizedY * imageHeight;

    let bestHit: SpatialScreenHit | null = null;

    for (const object of objects) {
        if (
            !object.visible ||
            !Number.isFinite(object.position.z) ||
            object.position.z <= 0
        ) {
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

        let radiusMeters: number;

        switch (object.type) {
            case "model":
                radiusMeters = 0.12;
                break;

            case "sphere":
                radiusMeters = 0.065;
                break;

            case "torus":
                radiusMeters = 0.07;
                break;

            case "cylinder":
                radiusMeters = 0.09;
                break;

            case "cone":
                radiusMeters = 0.085;
                break;

            default:
                radiusMeters = 0.105;
                break;
        }

        radiusMeters *= object.scale;

        // Project the approximate bounding radius into pixels.
        const radiusX = Math.max(
            28,
            fx * radiusMeters / z + 18
        );

        const radiusY = Math.max(
            28,
            fy * radiusMeters / z + 18
        );

        const normalizedDistance = Math.hypot(
            (pointerX - objectCenterX) / radiusX,
            (pointerY - objectCenterY) / radiusY
        );

        if (
            !bestHit ||
            normalizedDistance < bestHit.score
        ) {
            bestHit = {
                object,
                score: normalizedDistance,
                pointerX,
                pointerY,
                objectCenterX,
                objectCenterY,
                radiusX,
                radiusY,
            };
        }
    }

    // A little margin makes grabbing less frustrating.
    return bestHit && bestHit.score <= 1.15
        ? bestHit
        : null;
}
