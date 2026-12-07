
import * as THREE from "three";
import {
    clone as cloneSkeleton,
} from "three/addons/utils/SkeletonUtils.js";

export type SpatialPrimitiveType =
    | "cube"
    | "sphere"
    | "cylinder"
    | "cone"
    | "torus";

export type SpatialObjectType =
    | SpatialPrimitiveType
    | "model";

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

    // Present only for imported GLB/GLTF models.
    modelScene?: THREE.Object3D;
    modelFileName?: string;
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
    index = 0
): SpatialSceneObject {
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
        visible: true,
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
    index = 0
): SpatialSceneObject {
    const model = cloneSkeleton(sourceScene);

    // Keep centering separate from the imported model's transforms.
    const centeringRoot = new THREE.Group();
    centeringRoot.add(model);

    centeringRoot.updateMatrixWorld(true);

    const bounds = new THREE.Box3().setFromObject(model);

    if (bounds.isEmpty()) {
        throw new Error(
            "The imported model does not contain visible geometry."
        );
    }

    const size = bounds.getSize(new THREE.Vector3());
    const center = bounds.getCenter(new THREE.Vector3());

    // Convert the world-space center into the centering root's
    // local coordinate system before applying the translation.
    centeringRoot.worldToLocal(center);

    model.position.sub(center);

    centeringRoot.updateMatrixWorld(true);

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

    // Keep source-axis correction independent of user rotation.
    const orientationRoot = new THREE.Group();

    orientationRoot.rotation.set(
        Math.PI,
        0,
        0
    );

    orientationRoot.add(centeringRoot);

    const normalizedScene = new THREE.Group();
    normalizedScene.add(orientationRoot);
    normalizedScene.scale.setScalar(normalizationScale);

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
        modelFileName: fileName,
    };
}