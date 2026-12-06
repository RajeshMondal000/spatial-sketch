
export type SpatialPrimitiveType =
    | "cube"
    | "sphere"
    | "cylinder"
    | "cone"
    | "torus";

export interface SpatialSceneObject {
    id: string;
    name: string;
    type: SpatialPrimitiveType;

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

const PRIMITIVE_COLORS: Record<SpatialPrimitiveType, string> = {
    cube: "#38bdf8",
    sphere: "#a78bfa",
    cylinder: "#34d399",
    cone: "#fb923c",
    torus: "#f472b6",
};

const PRIMITIVE_NAMES: Record<SpatialPrimitiveType, string> = {
    cube: "Cube",
    sphere: "Sphere",
    cylinder: "Cylinder",
    cone: "Cone",
    torus: "Torus",
};

export function createSpatialSceneObject(
    type: SpatialPrimitiveType,
    index = 0
): SpatialSceneObject {
    const position =
        INITIAL_POSITIONS[index % INITIAL_POSITIONS.length];

    const layer = Math.floor(
        index / INITIAL_POSITIONS.length
    );

    return {
        id: createSpatialObjectId(),

        name: `${PRIMITIVE_NAMES[type]} ${index + 1}`,
        type,

        position: {
            x: position.x,
            y: position.y,
            z: position.z + layer * 0.15,
        },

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
