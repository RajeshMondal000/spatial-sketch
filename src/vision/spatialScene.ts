
import * as THREE from "three";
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
    | "model";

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

