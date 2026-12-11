
import * as THREE from "three";
import type { SpatialPoint } from "./spatialMapping";
import {
    clone as cloneSkeleton,
} from "three/addons/utils/SkeletonUtils.js";
export type PersonLayerMode = "auto" | "manual";
export type SpatialPrimitiveType =
    | "cube"
    | "sphere"
    | "cylinder"
    | "cone"
    | "torus";

export type SpatialObjectType =
    | SpatialPrimitiveType
    | "model"
    | "drawing";

export type PersonLayer = "behind" | "front";

export interface SpatialSceneObject {
    id: string;
    name: string;
    type: SpatialObjectType;

    position: {
        x: number;
        y: number;
        z: number;
    };

    rotation: {
        x: number;
        y: number;
        z: number;
    };

    scale: number;
    color: string;
    visible: boolean;

    // Locked objects cannot be moved, rotated, scaled or deleted.
    locked?: boolean;

    // Controls whether a virtual object appears behind or in front
    // of the person segmentation layer.
    personLayer?: PersonLayer;

    dimensions?: {
        x: number;
        y: number;
        z: number;
    };

    modelScene?: THREE.Object3D;
    modelFileName?: string;

    // Geometry stored in object-local coordinates.
    // Every segment is an independent continuous line.
    drawingSegments?: SpatialPoint[][];

    // Per-segment appearance.
    drawingSegmentColors?: string[];
    drawingSegmentThicknesses?: number[];

    // Default object-level thickness, in metres.
    drawingThickness?: number;

    drawingTool?: string;

    // Objects sharing a groupId behave as one object.
    groupId?: string;

    // Source stroke of each segment, so a merged structure can be split.
    drawingSegmentParts?: string[];

    // Bumped whenever drawing geometry changes in place (e.g. partial erase),
    // so renderers rebuild without changing the object's identity.
    geometryRevision?: number;

    personLayerMode?: PersonLayerMode;
}

export function createSpatialObjectId(): string {
    if (
        typeof crypto !== "undefined" &&
        typeof crypto.randomUUID === "function"
    ) {
        return crypto.randomUUID();
    }

    return `object-${Date.now()}-${Math.random()
        .toString(36)
        .slice(2, 9)}`;
}

const INITIAL_POSITIONS = [
    { x: 0, y: 0, z: 0.6 },
    { x: 0.17, y: 0, z: 0.6 },
    { x: -0.17, y: 0, z: 0.6 },
    { x: 0, y: 0.16, z: 0.6 },
    { x: 0, y: -0.16, z: 0.6 },
    { x: 0.17, y: 0.16, z: 0.6 },
    { x: -0.17, y: 0.16, z: 0.6 },
    { x: 0.17, y: -0.16, z: 0.6 },
    { x: -0.17, y: -0.16, z: 0.6 },
];

const PRIMITIVE_COLORS: Record<
    SpatialPrimitiveType,
    string
> = {
    cube: "#38bdf8",
    sphere: "#a78bfa",
    cylinder: "#34d399",
    cone: "#fb923c",
    torus: "#f472b6",
};

const PRIMITIVE_NAMES: Record<
    SpatialPrimitiveType,
    string
> = {
    cube: "Cube",
    sphere: "Sphere",
    cylinder: "Cylinder",
    cone: "Cone",
    torus: "Torus",
};

function getInitialPosition(index: number) {
    const position =
        INITIAL_POSITIONS[index % INITIAL_POSITIONS.length];

    const layer = Math.floor(
        index / INITIAL_POSITIONS.length
    );

    return {
        x: position.x,
        y: position.y,
        z: position.z + layer * 0.15,
    };
}

export function createSpatialSceneObject(
    type: SpatialPrimitiveType,
    index = 0,
    personLayer: PersonLayer = "behind",
    personLayerMode: PersonLayerMode = "auto",
): SpatialSceneObject {

    const PRIMITIVE_DIMENSIONS: Record<
        SpatialPrimitiveType,
        { x: number; y: number; z: number }
    > = {
        cube: { x: 0.12, y: 0.12, z: 0.12 },
        sphere: { x: 0.13, y: 0.13, z: 0.13 },
        cylinder: { x: 0.10, y: 0.14, z: 0.10 },
        cone: { x: 0.13, y: 0.14, z: 0.13 },
        torus: { x: 0.142, y: 0.032, z: 0.142 },
    };
    return {
        id: createSpatialObjectId(),
        name: `${PRIMITIVE_NAMES[type]} ${index + 1}`,
        type,
        position: getInitialPosition(index),
        rotation: {
            x: 0,
            y: 0,
            z: 0,
        },
        scale: 1,
        color: PRIMITIVE_COLORS[type],
        dimensions: { ...PRIMITIVE_DIMENSIONS[type] },
        visible: true,
        personLayer,
        personLayerMode,
    };
}

/**
 * Creates a normalized 3D model object.
 *
 * The model's largest bounding-box dimension is normalized
 * to 0.20 metres. The model retains its original materials
 * and textures.
 */
export function createSpatialModelObject(
    fileName: string,
    sourceScene: THREE.Object3D,
    index = 0,
    personLayer: PersonLayer = "behind",
    personLayerMode: PersonLayerMode = "auto",
): SpatialSceneObject {
    const model = cloneSkeleton(sourceScene);

    model.updateMatrixWorld(true);

    const bounds = new THREE.Box3().setFromObject(model);

    if (bounds.isEmpty()) {
        throw new Error(
            "The imported model does not contain visible geometry."
        );
    }

    const size = bounds.getSize(new THREE.Vector3());
    const center = bounds.getCenter(new THREE.Vector3());

    const largestDimension = Math.max(
        size.x,
        size.y,
        size.z
    );

    if (
        !Number.isFinite(largestDimension) ||
        largestDimension <= 0
    ) {
        throw new Error(
            "Unable to calculate the imported model dimensions."
        );
    }

    const targetSizeMeters = 0.20;
    const normalizationScale =
        targetSizeMeters / largestDimension;

    // Centre the model around its origin.
    model.position.sub(center);

    const normalizedScene = new THREE.Group();
    normalizedScene.add(model);

    normalizedScene.scale.setScalar(normalizationScale);

    const normalizedDimensions = {
        x: size.x * normalizationScale,
        y: size.y * normalizationScale,
        z: size.z * normalizationScale,
    };

    const cleanedName = fileName.replace(
        /\.(glb|gltf)$/i,
        ""
    );

    return {
        id: createSpatialObjectId(),
        name: cleanedName || "Imported Model",
        type: "model",
        position: getInitialPosition(index),
        rotation: {
            x: 0,
            y: 0,
            z: 0,
        },
        scale: 1,
        color: "#e2e8f0",
        visible: true,
        modelScene: normalizedScene,
        dimensions: normalizedDimensions,
        modelFileName: fileName,
        personLayer,
        personLayerMode,
    };
}


/**
 * Converts a completed 3D drawing into a transformable
 * scene object.
 *
 * The drawing's original camera-space coordinates are preserved.
 * Its geometry is recentered into local coordinates so its
 * position becomes the transform origin.
 */

export function createSpatialDrawingObject(
    tool: string,
    segments: SpatialPoint[][],
    color: string,
    segmentColors?: string[],
    segmentThicknesses?: number[]
): SpatialSceneObject {
    // Keep each segment and its colour together while filtering.
    const validEntries = segments
        .map((segment, index) => ({
            points: segment.filter(point =>
                Number.isFinite(point.x) &&
                Number.isFinite(point.y) &&
                Number.isFinite(point.z)
            ),
            color: segmentColors?.[index] ?? color,
            thickness: segmentThicknesses?.[index] ?? 0.003,
        }))
        .filter(entry => entry.points.length >= 2);

    const validSegments =
        validEntries.map(entry => entry.points);

    const validColors =
        validEntries.map(entry => entry.color);

    const validThicknesses =
        validEntries.map(entry =>
            Math.max(0.0005, Math.min(0.02, entry.thickness))
        );

    const points = validSegments.flat();

    if (points.length < 2) {
        throw new Error(
            "Cannot create a drawing object without valid geometry."
        );
    }

    const minX = Math.min(...points.map(p => p.x));
    const maxX = Math.max(...points.map(p => p.x));

    const minY = Math.min(...points.map(p => p.y));
    const maxY = Math.max(...points.map(p => p.y));

    const minZ = Math.min(...points.map(p => p.z));
    const maxZ = Math.max(...points.map(p => p.z));

    // Use the bounding-box centre as the transform origin.
    const center = {
        x: (minX + maxX) / 2,
        y: (minY + maxY) / 2,
        z: (minZ + maxZ) / 2,
    };

    // Convert geometry into object-local coordinates.
    const localSegments = validSegments.map(segment =>
        segment.map(point => ({
            x: point.x - center.x,
            y: point.y - center.y,
            z: point.z - center.z,
        }))
    );

    const dimensions = {
        x: Math.max(maxX - minX, 0.015),
        y: Math.max(maxY - minY, 0.015),
        z: Math.max(maxZ - minZ, 0.015),
    };

    const toolLabel =
        tool.charAt(0).toUpperCase() + tool.slice(1);

    return {
        id: createSpatialObjectId(),

        name: `${toolLabel} Drawing`,

        type: "drawing",

        position: { ...center },

        rotation: {
            x: 0,
            y: 0,
            z: 0,
        },

        scale: 1,

        color,

        visible: true,

        dimensions,

        drawingSegments: localSegments,
        drawingSegmentColors: validColors,
        drawingSegmentThicknesses: validThicknesses,
        drawingThickness: 0.003,

        drawingTool: tool,

        personLayer: "behind",
        personLayerMode: "auto",
    };
}


/**
 * Converts drawing-local coordinates into workspace coordinates.
 *
 * This respects the object's existing position, rotation and scale.
 * It is used by grouping and Guided Snap.
 */
export function transformDrawingSegmentsToWorld(
    object: SpatialSceneObject
): SpatialPoint[][] {
    if (
        object.type !== "drawing" ||
        !object.drawingSegments
    ) {
        return [];
    }

    const rotation = new THREE.Euler(
        THREE.MathUtils.degToRad(object.rotation.x),
        THREE.MathUtils.degToRad(-object.rotation.y),
        THREE.MathUtils.degToRad(-object.rotation.z),
        "XYZ"
    );

    const transform = new THREE.Matrix4().compose(
        new THREE.Vector3(
            object.position.x,
            object.position.y,
            object.position.z
        ),

        new THREE.Quaternion().setFromEuler(rotation),

        new THREE.Vector3(
            object.scale,
            object.scale,
            object.scale
        )
    );

    return object.drawingSegments.map(segment =>
        segment.map(point => {
            const world = new THREE.Vector3(
                point.x,
                point.y,
                point.z
            ).applyMatrix4(transform);

            return {
                x: world.x,
                y: world.y,
                z: world.z,
            };
        })
    );
}




type ObjectBounds = {
    x: number;
    y: number;
    z: number;
};

const PLACEMENT_GAP = 0.025;

function getLocalDimensions(
    object: SpatialSceneObject
): ObjectBounds {
    if (object.dimensions) {
        return object.dimensions;
    }

    switch (object.type) {
        case "sphere":
            return { x: 0.13, y: 0.13, z: 0.13 };
        case "cylinder":
            return { x: 0.10, y: 0.14, z: 0.10 };
        case "cone":
            return { x: 0.13, y: 0.14, z: 0.13 };
        case "torus":
            return { x: 0.142, y: 0.032, z: 0.142 };
        default:
            return { x: 0.12, y: 0.12, z: 0.12 };
    }
}

/**
 * Calculates world-axis-aligned half extents.
 * Rotation and uniform object scale are both included.
 */
function getWorldHalfExtents(
    object: SpatialSceneObject
): ObjectBounds {
    const dimensions = getLocalDimensions(object);

    const halfX = dimensions.x * object.scale / 2;
    const halfY = dimensions.y * object.scale / 2;
    const halfZ = dimensions.z * object.scale / 2;

    const rotation = new THREE.Euler(
        THREE.MathUtils.degToRad(object.rotation.x),
        THREE.MathUtils.degToRad(object.rotation.y),
        THREE.MathUtils.degToRad(object.rotation.z),
        "XYZ"
    );

    const matrix = new THREE.Matrix4()
        .makeRotationFromEuler(rotation);

    const elements = matrix.elements;

    return {
        x:
            Math.abs(elements[0]) * halfX +
            Math.abs(elements[4]) * halfY +
            Math.abs(elements[8]) * halfZ,

        y:
            Math.abs(elements[1]) * halfX +
            Math.abs(elements[5]) * halfY +
            Math.abs(elements[9]) * halfZ,

        z:
            Math.abs(elements[2]) * halfX +
            Math.abs(elements[6]) * halfY +
            Math.abs(elements[10]) * halfZ,
    };
}

function calculateOverlapVolume(
    aPosition: ObjectBounds,
    aHalf: ObjectBounds,
    bPosition: ObjectBounds,
    bHalf: ObjectBounds
): number {
    const overlapX = Math.max(
        0,
        Math.min(
            aPosition.x + aHalf.x,
            bPosition.x + bHalf.x
        ) -
        Math.max(
            aPosition.x - aHalf.x,
            bPosition.x - bHalf.x
        )
    );

    const overlapY = Math.max(
        0,
        Math.min(
            aPosition.y + aHalf.y,
            bPosition.y + bHalf.y
        ) -
        Math.max(
            aPosition.y - aHalf.y,
            bPosition.y - bHalf.y
        )
    );

    const overlapZ = Math.max(
        0,
        Math.min(
            aPosition.z + aHalf.z,
            bPosition.z + bHalf.z
        ) -
        Math.max(
            aPosition.z - aHalf.z,
            bPosition.z - bHalf.z
        )
    );

    return overlapX * overlapY * overlapZ;
}

/**
 * Places a new object adjacent to the selected object.
 *
 * Candidate order:
 * right, left, above, below, front, behind.
 *
 * Chooses a collision-free candidate whenever possible.
 */
export function findObjectAwarePlacement(
    newObject: SpatialSceneObject,
    existingObjects: SpatialSceneObject[],
    anchorObjectId: string | null
): { x: number; y: number; z: number } {
    const anchor = existingObjects.find(
        object =>
            object.id === anchorObjectId &&
            object.visible
    );

    if (!anchor) {
        return { ...newObject.position };
    }

    const anchorHalf = getWorldHalfExtents(anchor);
    const newHalf = getWorldHalfExtents(newObject);

    const anchorPosition = anchor.position;

    const candidates = [
        {
            x: anchorPosition.x + anchorHalf.x + newHalf.x + PLACEMENT_GAP,
            y: anchorPosition.y,
            z: anchorPosition.z,
        },
        {
            x: anchorPosition.x - anchorHalf.x - newHalf.x - PLACEMENT_GAP,
            y: anchorPosition.y,
            z: anchorPosition.z,
        },
        {
            x: anchorPosition.x,
            y: anchorPosition.y + anchorHalf.y + newHalf.y + PLACEMENT_GAP,
            z: anchorPosition.z,
        },
        {
            x: anchorPosition.x,
            y: anchorPosition.y - anchorHalf.y - newHalf.y - PLACEMENT_GAP,
            z: anchorPosition.z,
        },
        {
            x: anchorPosition.x,
            y: anchorPosition.y,
            z: anchorPosition.z + anchorHalf.z + newHalf.z + PLACEMENT_GAP,
        },
        {
            x: anchorPosition.x,
            y: anchorPosition.y,
            z: anchorPosition.z - anchorHalf.z - newHalf.z - PLACEMENT_GAP,
        },
    ];

    const otherObjects = existingObjects.filter(
        object =>
            object.visible &&
            object.id !== newObject.id
    );

    // FIX: the "behind" candidate (and any candidate of an object that is
    // already close) could land at or behind the camera plane. Such an
    // object is invisible and cannot be grabbed (the hit test ignores
    // z <= 0). Only keep candidates whose nearest face stays at least
    // 15 cm in front of the camera; if none qualify, keep them all.
    const MIN_FRONT_DISTANCE = 0.15;

    const visibleCandidates = candidates.filter(
        candidate => candidate.z - newHalf.z >= MIN_FRONT_DISTANCE
    );

    const usableCandidates =
        visibleCandidates.length > 0 ? visibleCandidates : candidates;

    let bestPosition = usableCandidates[0];
    let bestOverlap = Number.POSITIVE_INFINITY;

    for (const candidate of usableCandidates) {
        let totalOverlap = 0;

        for (const other of otherObjects) {
            const otherHalf = getWorldHalfExtents(other);

            totalOverlap += calculateOverlapVolume(
                candidate,
                newHalf,
                other.position,
                otherHalf
            );
        }

        if (totalOverlap < bestOverlap) {
            bestOverlap = totalOverlap;
            bestPosition = candidate;
        }

        // A collision-free position is the best possible result.
        if (totalOverlap === 0) {
            return candidate;
        }
    }

    // All six positions are occupied. Return the least-overlapping one.
    return bestPosition;
}

