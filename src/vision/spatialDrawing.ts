import type { SpatialPoint } from "./spatialMapping";

export const DRAWING_TOOLS = [
    { id: "pen", label: "Pen", icon: "✎" },
    { id: "line", label: "Line", icon: "╱" },
    { id: "circle", label: "Circle", icon: "◯" },
    { id: "rectangle", label: "Rectangle", icon: "▭" },
    { id: "square", label: "Square", icon: "□" },
    { id: "triangle", label: "Triangle", icon: "△" },
    { id: "ellipse", label: "Ellipse", icon: "⬭" },
    { id: "arc", label: "Arc", icon: "⌒" },
    { id: "polyline", label: "Polyline", icon: "⌁" },
    { id: "spiral", label: "Spiral", icon: "◎" },
    { id: "cube", label: "Cube", icon: "⬡" },
    { id: "eraser", label: "Eraser", icon: "⌫" },
] as const;

// Ready-made meshes shown in the same palette; picking one adds it to the scene.
export const MESH_TOOLS = [
    { id: "mesh-cube", label: "Cube", icon: "■" },
    { id: "sphere", label: "Sphere", icon: "●" },
    { id: "cylinder", label: "Cylinder", icon: "▤" },
    { id: "cone", label: "Cone", icon: "▲" },
    { id: "torus", label: "Torus", icon: "◎" },
] as const;
export type MeshToolId = typeof MESH_TOOLS[number]["id"];
export const PALETTE_TOOLS = [...DRAWING_TOOLS, ...MESH_TOOLS] as const;
export const isMeshTool = (id: string): id is MeshToolId => MESH_TOOLS.some(m => m.id === id);

export type SpatialDrawingTool =
    typeof DRAWING_TOOLS[number]["id"];

export type HandRing = { x: number; y: number; strength: number; pinching: boolean };

export type DrawingPointer = {
    x: number;
    y: number;
    pinching?: boolean;
    strength?: number;
    snapped?: boolean;
    ungroup?: boolean;
    notice?: string;
} | null;

export interface DrawingRect {
    x: number;
    y: number;
    width: number;
    height: number;
}

export const DRAWING_UI_LAYOUT = {
    viewBoxWidth: 1000,
    viewBoxHeight: 562.5,

    // One permanent mode button.
    modeToggle: {
        x: 866,
        y: 24,
        width: 110,
        height: 68,
    },

    // Visible only when Drawing Mode is active.
    toolsToggle: {
        x: 866,
        y: 108,
        width: 110,
        height: 68,
    },

    // Optional Guided Snap toggle, visible in Drawing Mode.
    guidedToggle: {
        x: 866,
        y: 190,
        width: 110,
        height: 52,
    },

    // Gesture grouping, available in both modes.
    groupToggle: { x: 866, y: 252, width: 110, height: 60 },
    mergeButton: { x: 866, y: 320, width: 110, height: 52 },
    ungroupButton: { x: 866, y: 380, width: 110, height: 52 },

    // Scene history, Drawing Mode only, below the grouping panel.
    undoButton: { x: 866, y: 442, width: 53, height: 52 },
    redoButton: { x: 923, y: 442, width: 53, height: 52 },

    // Scene controls: second column left of the main buttons.
    // Lock sits under the drawing-mode column; Rotate / Front view in the left corner.
    lockButton: { x: 866, y: 502, width: 110, height: 48 },
    lockButtonIdle: { x: 866, y: 108, width: 110, height: 48 },
    rotateButton: { x: 24, y: 24, width: 110, height: 52 },
    resetButton: { x: 24, y: 86, width: 110, height: 52 },

    // Tool palette expands towards the left.
    menu: {
        x: 490,
        y: 90,
        cellWidth: 84,
        cellHeight: 80,
        gapX: 8,
        gapY: 8,
        columns: 4,
    },
};

// Maximum 3D distance at which a stroke endpoint
// will attach to an existing drawing.
export const GUIDED_SNAP_RADIUS_METERS = 0.045;

export function getDrawingToolBounds(
    index: number
): DrawingRect {
    const menu = DRAWING_UI_LAYOUT.menu;

    // Ready-made meshes start on their own row, below a section heading.
    const isMesh = index >= DRAWING_TOOLS.length;
    const slot = isMesh ? index - DRAWING_TOOLS.length : index;
    const sectionOffset = isMesh
        ? Math.ceil(DRAWING_TOOLS.length / menu.columns) * (menu.cellHeight + menu.gapY) + 24
        : 0;

    const column = slot % menu.columns;
    const row = Math.floor(slot / menu.columns);

    return {
        x: menu.x + column * (
            menu.cellWidth + menu.gapX
        ),

        y: menu.y + sectionOffset + row * (
            menu.cellHeight + menu.gapY
        ),

        width: menu.cellWidth,
        height: menu.cellHeight,
    };
}

export interface SpatialDrawing {
    id: string;
    tool: SpatialDrawingTool;
    segments: SpatialPoint[][];
    color: string;

    // Width of this stroke in metres.
    thickness: number;

    // IDs of existing drawings or structures to which
    // either endpoint was automatically snapped.
    snapConnections: string[];

    revision: number;
}

export interface SpatialDrawingRuntime {
    drawings: SpatialDrawing[];
    active: SpatialDrawing | null;
}

function makeEllipse(
    center: SpatialPoint,
    radiusX: number,
    radiusY: number,
    z: number,
    startAngle = 0,
    endAngle = Math.PI * 2
): SpatialPoint[] {
    const steps = 64;

    return Array.from(
        { length: steps + 1 },
        (_, i) => {
            const angle =
                startAngle +
                (endAngle - startAngle) * i / steps;

            return {
                x: center.x + Math.cos(angle) * radiusX,
                y: center.y + Math.sin(angle) * radiusY,
                z,
            };
        }
    );
}

function distance3D(
    a: SpatialPoint,
    b: SpatialPoint
): number {
    return Math.hypot(
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    );
}

export function buildSpatialDrawing(
    tool: SpatialDrawingTool,
    samples: ReadonlyArray<SpatialPoint>,
    id: string,
    revision: number
): SpatialDrawing | null {
    if (samples.length < 2 || tool === "eraser") {
        return null;
    }

    const start = samples[0];
    const end = samples[samples.length - 1];

    const dx = end.x - start.x;
    const dy = end.y - start.y;

    const z = (start.z + end.z) / 2;

    const point = (x: number, y: number): SpatialPoint => ({
        x,
        y,
        z,
    });

    let segments: SpatialPoint[][];

    switch (tool) {
        case "pen":
        case "polyline": {
            segments = [[...samples]];
            break;
        }

        case "line": {
            if (distance3D(start, end) < 0.003) return null;

            segments = [[start, end]];
            break;
        }

        case "circle": {
            const radius = Math.hypot(dx, dy);

            if (radius < 0.003) return null;

            segments = [
                makeEllipse(start, radius, radius, start.z),
            ];

            break;
        }

        case "ellipse": {
            const radiusX = Math.abs(dx) / 2;
            const radiusY = Math.abs(dy) / 2;

            if (radiusX < 0.003 || radiusY < 0.003) {
                return null;
            }

            segments = [
                makeEllipse(
                    point(
                        (start.x + end.x) / 2,
                        (start.y + end.y) / 2
                    ),
                    radiusX,
                    radiusY,
                    z
                ),
            ];

            break;
        }

        case "rectangle": {
            if (Math.abs(dx) < 0.003 || Math.abs(dy) < 0.003) return null;

            segments = [[
                point(start.x, start.y),
                point(end.x, start.y),
                point(end.x, end.y),
                point(start.x, end.y),
                point(start.x, start.y),
            ]];

            break;
        }

        case "square": {
            const side = Math.max(
                Math.abs(dx),
                Math.abs(dy)
            );

            if (side < 0.003) return null;

            const signX = Math.sign(dx) || 1;
            const signY = Math.sign(dy) || 1;

            const x = start.x + signX * side;
            const y = start.y + signY * side;

            segments = [[
                point(start.x, start.y),
                point(x, start.y),
                point(x, y),
                point(start.x, y),
                point(start.x, start.y),
            ]];

            break;
        }

        case "triangle": {
            if (Math.abs(dx) < 0.003 || Math.abs(dy) < 0.003) return null;

            segments = [[
                point((start.x + end.x) / 2, start.y),
                point(end.x, end.y),
                point(start.x, end.y),
                point((start.x + end.x) / 2, start.y),
            ]];

            break;
        }

        case "arc": {
            const radiusX = Math.abs(dx) / 2;

            if (radiusX < 0.003) return null;

            segments = [
                makeEllipse(
                    point(
                        (start.x + end.x) / 2,
                        (start.y + end.y) / 2
                    ),
                    radiusX,
                    // A horizontal drag still produces a visible arc.
                    Math.max(Math.abs(dy) / 2, radiusX * 0.5),
                    z,
                    0,
                    Math.PI
                ),
            ];

            break;
        }

        case "spiral": {
            const radius = Math.hypot(dx, dy);
            const steps = 120;

            if (radius < 0.003) return null;

            const spiral = Array.from(
                { length: steps + 1 },
                (_, i) => {
                    const t = i / steps;
                    const angle = t * Math.PI * 6;
                    const currentRadius = radius * t;

                    return {
                        x: start.x + Math.cos(angle) * currentRadius,
                        y: start.y + Math.sin(angle) * currentRadius,
                        z: start.z + (end.z - start.z) * t,
                    };
                }
            );

            segments = [spiral];
            break;
        }

        case "cube": {
            if (Math.max(Math.abs(dx), Math.abs(dy)) < 0.003) return null;

            const minX = Math.min(start.x, end.x);
            const maxX = Math.max(start.x, end.x);

            const minY = Math.min(start.y, end.y);
            const maxY = Math.max(start.y, end.y);

            const centerZ = (start.z + end.z) / 2;

            const depth = Math.max(
                Math.abs(end.z - start.z),
                Math.max(Math.abs(dx), Math.abs(dy)) * 0.5,
                0.04
            );

            const minZ = centerZ - depth / 2;
            const maxZ = centerZ + depth / 2;

            const vertices: SpatialPoint[] = [
                { x: minX, y: minY, z: minZ },
                { x: maxX, y: minY, z: minZ },
                { x: maxX, y: maxY, z: minZ },
                { x: minX, y: maxY, z: minZ },

                { x: minX, y: minY, z: maxZ },
                { x: maxX, y: minY, z: maxZ },
                { x: maxX, y: maxY, z: maxZ },
                { x: minX, y: maxY, z: maxZ },
            ];

            const edges: Array<[number, number]> = [
                [0, 1], [1, 2], [2, 3], [3, 0],
                [4, 5], [5, 6], [6, 7], [7, 4],
                [0, 4], [1, 5], [2, 6], [3, 7],
            ];

            segments = edges.map(
                ([a, b]) => [vertices[a], vertices[b]]
            );

            break;
        }

        default:
            segments = [];
    }

    if (segments.length === 0) return null;

    return {
        id,
        tool,
        segments,
        color: "#38bdf8",
        thickness: 0.003,
        snapConnections: [],
        revision,
    };
}

export function getDrawingToolIndex(
    x: number,
    y: number
): number {
    const index = PALETTE_TOOLS.findIndex((_, i) => {
        const rect = getDrawingToolBounds(i);

        return (
            x >= rect.x &&
            x <= rect.x + rect.width &&
            y >= rect.y &&
            y <= rect.y + rect.height
        );
    });

    return index;
}

export function isInsideDrawingRect(
    x: number,
    y: number,
    rect: DrawingRect
): boolean {
    return (
        x >= rect.x &&
        x <= rect.x + rect.width &&
        y >= rect.y &&
        y <= rect.y + rect.height
    );
}

export function drawingPointDistance(
    point: SpatialPoint,
    a: SpatialPoint,
    b: SpatialPoint
): number {
    const abx = b.x - a.x;
    const aby = b.y - a.y;
    const abz = b.z - a.z;

    const lengthSquared =
        abx * abx + aby * aby + abz * abz;

    if (lengthSquared < 0.000001) {
        return distance3D(point, a);
    }

    const t = Math.max(
        0,
        Math.min(
            1,
            (
                (point.x - a.x) * abx +
                (point.y - a.y) * aby +
                (point.z - a.z) * abz
            ) / lengthSquared
        )
    );

    return distance3D(point, {
        x: a.x + t * abx,
        y: a.y + t * aby,
        z: a.z + t * abz,
    });
}
