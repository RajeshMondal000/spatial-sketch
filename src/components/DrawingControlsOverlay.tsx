import {
    DRAWING_TOOLS,
    DRAWING_UI_LAYOUT,
    getDrawingToolBounds,
    type DrawingPointer,
    type SpatialDrawingTool,
} from "../vision/spatialDrawing";

interface DrawingControlsOverlayProps {
    cameraActive: boolean;
    selectedTool: SpatialDrawingTool | null;
    paletteOpen: boolean;
    isDrawing: boolean;
    pointer: DrawingPointer;
}

export default function DrawingControlsOverlay({
    cameraActive,
    selectedTool,
    paletteOpen,
    isDrawing,
    pointer,
}: DrawingControlsOverlayProps) {
    if (!cameraActive) return null;

    const toggle = DRAWING_UI_LAYOUT.toolsToggle;
    const deselect = DRAWING_UI_LAYOUT.deselect;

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
            {/* Main Tools square */}
            <rect
                x={toggle.x}
                y={toggle.y}
                width={toggle.width}
                height={toggle.height}
                rx={12}
                fill="#10243a"
                fillOpacity={0.94}
                stroke={paletteOpen ? "#38bdf8" : "#47708f"}
                strokeWidth={2}
            />

            <text
                x={toggle.x + toggle.width / 2}
                y={toggle.y + 34}
                textAnchor="middle"
                fill="#bae6fd"
                fontSize={19}
                fontWeight="800"
            >
                {selectedTool
                    ? selectedTool.toUpperCase()
                    : "TOOLS"}
            </text>

            <text
                x={toggle.x + toggle.width / 2}
                y={toggle.y + 58}
                textAnchor="middle"
                fill="#94a3b8"
                fontSize={10}
            >
                {selectedTool ? "CHANGE TOOL" : "PINCH TO OPEN"}
            </text>

            {/* Expanded tool palette */}
            {paletteOpen && DRAWING_TOOLS.map(
                (tool, index) => {
                    const rect = getDrawingToolBounds(index);

                    return (
                        <g key={tool.id}>
                            <rect
                                x={rect.x}
                                y={rect.y}
                                width={rect.width}
                                height={rect.height}
                                rx={9}
                                fill="#132840"
                                fillOpacity={0.97}
                                stroke="#42627f"
                                strokeWidth={1.5}
                            />

                            <text
                                x={rect.x + rect.width / 2}
                                y={rect.y + 29}
                                textAnchor="middle"
                                fill="#7dd3fc"
                                fontSize={23}
                            >
                                {tool.icon}
                            </text>

                            <text
                                x={rect.x + rect.width / 2}
                                y={rect.y + 53}
                                textAnchor="middle"
                                fill="#e2e8f0"
                                fontSize={12}
                                fontWeight="700"
                            >
                                {tool.label}
                            </text>
                        </g>
                    );
                }
            )}

            {/* Selected tool status */}
            {selectedTool && !paletteOpen && (
                <>
                    <rect
                        x={toggle.x}
                        y={toggle.y + toggle.height + 9}
                        width={toggle.width}
                        height={35}
                        rx={8}
                        fill="#14532d"
                        fillOpacity={0.95}
                        stroke="#22c55e"
                    />

                    <text
                        x={toggle.x + toggle.width / 2}
                        y={toggle.y + toggle.height + 31}
                        textAnchor="middle"
                        fill="#bbf7d0"
                        fontSize={12}
                        fontWeight="800"
                    >
                        {isDrawing ? "DRAWING" : "READY"}
                    </text>
                </>
            )}

            {/* Deselect / drop-tool region */}
            {selectedTool && !paletteOpen && (
                <g>
                    <rect
                        x={deselect.x}
                        y={deselect.y}
                        width={deselect.width}
                        height={deselect.height}
                        rx={11}
                        fill="#451d2a"
                        fillOpacity={0.95}
                        stroke="#fb7185"
                        strokeWidth={2}
                    />

                    <text
                        x={deselect.x + deselect.width / 2}
                        y={deselect.y + 34}
                        textAnchor="middle"
                        fill="#fecdd3"
                        fontSize={15}
                        fontWeight="800"
                    >
                        DROP TOOL
                    </text>

                    <text
                        x={deselect.x + deselect.width / 2}
                        y={deselect.y + 57}
                        textAnchor="middle"
                        fill="#fda4af"
                        fontSize={10}
                    >
                        PINCH OR HOVER
                    </text>
                </g>
            )}

            {/* Pinch pointer */}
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