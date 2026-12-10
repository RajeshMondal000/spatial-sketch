
import {
    DRAWING_TOOLS,
    DRAWING_UI_LAYOUT,
    getDrawingToolBounds,
    type DrawingPointer,
    type SpatialDrawingTool,
} from "../vision/spatialDrawing";

interface DrawingControlsOverlayProps {
    cameraActive: boolean;
    drawingMode: boolean;
    guidedSnap: boolean;
    selectedTool: SpatialDrawingTool | null;
    paletteOpen: boolean;
    isDrawing: boolean;
    pointer: DrawingPointer;
}

export default function DrawingControlsOverlay({
    cameraActive,
    drawingMode,
    guidedSnap,
    selectedTool,
    paletteOpen,
    isDrawing,
    pointer,
}: DrawingControlsOverlayProps) {
    if (!cameraActive) return null;

    const mode = DRAWING_UI_LAYOUT.modeToggle;
    const tools = DRAWING_UI_LAYOUT.toolsToggle;
    const guided = DRAWING_UI_LAYOUT.guidedToggle;

    return (
        <svg
            viewBox={`0 0 ${DRAWING_UI_LAYOUT.viewBoxWidth} ${DRAWING_UI_LAYOUT.viewBoxHeight}`}
            preserveAspectRatio="xMidYMid meet"
            style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
                zIndex: 7,
                pointerEvents: "none",
                overflow: "visible",
            }}
        >
            {/* ONE MODE BUTTON - always visible */}

            <rect
                x={mode.x}
                y={mode.y}
                width={mode.width}
                height={mode.height}
                rx={11}
                fill={drawingMode ? "#123d32" : "#172b43"}
                fillOpacity={0.97}
                stroke={drawingMode ? "#22c55e" : "#47708f"}
                strokeWidth={drawingMode ? 3 : 1.5}
            />

            {/* Drawing Mode glow */}
            {drawingMode && (
                <rect
                    x={mode.x - 3}
                    y={mode.y - 3}
                    width={mode.width + 6}
                    height={mode.height + 6}
                    rx={14}
                    fill="none"
                    stroke="#22c55e"
                    strokeOpacity={0.35}
                    strokeWidth={3}
                />
            )}

            <text
                x={mode.x + mode.width / 2}
                y={mode.y + 21}
                textAnchor="middle"
                fill="#94a3b8"
                fontSize={10}
                fontWeight="800"
            >
                MODE
            </text>

            <text
                x={mode.x + mode.width / 2}
                y={mode.y + 41}
                textAnchor="middle"
                fill={drawingMode ? "#bbf7d0" : "#bae6fd"}
                fontSize={12}
                fontWeight="900"
            >
                {drawingMode ? "DRAWING" : "OBJECT"}
            </text>

            <text
                x={mode.x + mode.width / 2}
                y={mode.y + 56}
                textAnchor="middle"
                fill={drawingMode ? "#86efac" : "#94a3b8"}
                fontSize={8}
            >
                {drawingMode ? "PINCH TO EXIT" : "PINCH TO DRAW"}
            </text>

            {/* TOOLS - visible only in Drawing Mode */}

            {drawingMode && (
                <>
                    <rect
                        x={tools.x}
                        y={tools.y}
                        width={tools.width}
                        height={tools.height}
                        rx={10}
                        fill="#172d43"
                        fillOpacity={0.97}
                        stroke={paletteOpen ? "#38bdf8" : "#47708f"}
                        strokeWidth={paletteOpen ? 2.5 : 1.5}
                    />

                    <text
                        x={tools.x + tools.width / 2}
                        y={tools.y + 27}
                        textAnchor="middle"
                        fill="#bae6fd"
                        fontSize={16}
                        fontWeight="900"
                    >
                        TOOLS
                    </text>

                    <text
                        x={tools.x + tools.width / 2}
                        y={tools.y + 48}
                        textAnchor="middle"
                        fill="#94a3b8"
                        fontSize={9}
                    >
                        {paletteOpen
                            ? "SELECT A TOOL"
                            : selectedTool
                                ? `${selectedTool.toUpperCase()} · ${isDrawing ? "DRAWING" : "READY"}`
                                : "PINCH TO OPEN"}
                    </text>
                </>
            )}

            {/* Guided Snap toggle - Drawing Mode only */}
            {drawingMode && (
                <g>
                    <rect
                        x={guided.x}
                        y={guided.y}
                        width={guided.width}
                        height={guided.height}
                        rx={9}
                        fill={guidedSnap ? "#123d32" : "#172438"}
                        fillOpacity={0.97}
                        stroke={guidedSnap ? "#22c55e" : "#47708f"}
                        strokeWidth={guidedSnap ? 2.5 : 1.5}
                    />

                    <text
                        x={guided.x + guided.width / 2}
                        y={guided.y + 21}
                        textAnchor="middle"
                        fill={guidedSnap ? "#bbf7d0" : "#bae6fd"}
                        fontSize={11}
                        fontWeight="900"
                    >
                        GUIDED SNAP
                    </text>

                    <text
                        x={guided.x + guided.width / 2}
                        y={guided.y + 37}
                        textAnchor="middle"
                        fill={guidedSnap ? "#86efac" : "#94a3b8"}
                        fontSize={9}
                    >
                        {guidedSnap ? "ON · 4.5 CM" : "OFF · FREEHAND"}
                    </text>
                </g>
            )}

            {/* Expanded tool palette */}

            {drawingMode && paletteOpen && DRAWING_TOOLS.map(
                (tool, index) => {
                    const rect = getDrawingToolBounds(index);

                    const selected = selectedTool === tool.id;

                    return (
                        <g key={tool.id}>
                            <rect
                                x={rect.x}
                                y={rect.y}
                                width={rect.width}
                                height={rect.height}
                                rx={9}
                                fill={selected ? "#14532d" : "#132840"}
                                fillOpacity={0.98}
                                stroke={selected ? "#22c55e" : "#42627f"}
                                strokeWidth={selected ? 2.5 : 1.5}
                            />

                            <text
                                x={rect.x + rect.width / 2}
                                y={rect.y + 35}
                                textAnchor="middle"
                                fill="#7dd3fc"
                                fontSize={24}
                            >
                                {tool.icon}
                            </text>

                            <text
                                x={rect.x + rect.width / 2}
                                y={rect.y + 63}
                                textAnchor="middle"
                                fill={selected ? "#bbf7d0" : "#e2e8f0"}
                                fontSize={12}
                                fontWeight="700"
                            >
                                {tool.label}
                            </text>
                        </g>
                    );
                }
            )}

            {/* Right-hand pinch pointer */}

            {pointer && (
                <g>
                    <circle
                        cx={pointer.x * DRAWING_UI_LAYOUT.viewBoxWidth}
                        cy={pointer.y * DRAWING_UI_LAYOUT.viewBoxHeight}
                        r={9}
                        stroke="#22d3ee"
                        strokeWidth={2.5}
                        fill="#22d3ee"
                        fillOpacity={0.15}
                    />

                    <circle
                        cx={pointer.x * DRAWING_UI_LAYOUT.viewBoxWidth}
                        cy={pointer.y * DRAWING_UI_LAYOUT.viewBoxHeight}
                        r={3}
                        fill="#67e8f9"
                    />
                </g>
            )}
        </svg>
    );
}
