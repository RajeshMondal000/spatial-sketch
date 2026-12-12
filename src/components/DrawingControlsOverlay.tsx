
import {
    PALETTE_TOOLS,
    DRAWING_UI_LAYOUT,
    getDrawingToolBounds,
    DRAWING_TOOLS,
    type DrawingPointer,
    type HandRing,
    type SpatialDrawingTool,
} from "../vision/spatialDrawing";
import { activateSceneControl, isSceneRotated, useSceneControls, type SceneControlId } from "../state/sceneControls";

interface DrawingControlsOverlayProps {
    cameraActive: boolean;
    drawingMode: boolean;
    groupMode: boolean;
    groupCount: number;
    guidedSnap: boolean;
    selectedTool: SpatialDrawingTool | null;
    paletteOpen: boolean;
    isDrawing: boolean;
    pointer: DrawingPointer;
    handRings: HandRing[];
    hasLockedObjects: boolean;
    lockedObjectNotice: string | null;
}

export default function DrawingControlsOverlay({
    cameraActive,
    drawingMode,
    groupMode,
    groupCount,
    guidedSnap,
    selectedTool,
    paletteOpen,
    isDrawing,
    pointer,
    handRings,
    hasLockedObjects,
    lockedObjectNotice,
}: DrawingControlsOverlayProps) {
    const sc = useSceneControls();
    if (!cameraActive) return null;
    const glow = (on: boolean) => (on ? { filter: "drop-shadow(0 0 7px #22c55e) drop-shadow(0 0 14px #22c55e88)" } : undefined);
    const sceneButtons: { id: SceneControlId; rect: { x: number; y: number; width: number; height: number }; title: string; note: string; on: boolean }[] = [
        { id: "sc-lock", rect: drawingMode ? DRAWING_UI_LAYOUT.lockButton : DRAWING_UI_LAYOUT.lockButtonIdle, title: "LOCK", note: sc.lockMode ? "ON · PICK OBJECT" : "PICK OBJECT", on: sc.lockMode },
        ...(hasLockedObjects ? [{ id: "sc-unlock" as const, rect: DRAWING_UI_LAYOUT.unlockButton, title: "UNLOCK", note: "ALL LOCKED", on: false }] : []),
        { id: "sc-rotate", rect: DRAWING_UI_LAYOUT.rotateButton, title: "ROTATE", note: sc.rotateMode ? "ON" : "SCENE ROTATION", on: sc.rotateMode },
        ...(isSceneRotated() ? [{ id: "sc-reset" as SceneControlId, rect: DRAWING_UI_LAYOUT.resetButton, title: "FRONT", note: "VIEW", on: false }] : []),
    ];

    const ungrouping = groupMode && Boolean(pointer?.ungroup);
    const banner = pointer?.notice
            ? { color: "#1e3a8a", text: pointer.notice }
            : ungrouping
                ? { color: "#9a3412", text: "UNGROUP MODE ON · pinch a group to split it" }
                : groupMode
                    ? { color: "#123d32", text: "GROUP MODE ON · pinch objects, then MERGE" }
                    : null;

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
                rx={8}
                fill={drawingMode ? "#123d32" : "#0b1220"}
                fillOpacity={0.4}
                style={glow(drawingMode)}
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
                    rx={11}
                    fill="none"
                    stroke="#22c55e"
                    strokeOpacity={0.35}
                    strokeWidth={3}
                />
            )}

            <text
                x={mode.x + mode.width / 2}
                y={mode.y + 23}
                textAnchor="middle"
                fill="#94a3b8"
                fontSize={9}
                fontWeight="800"
            >
                MODE
            </text>

            <text
                x={mode.x + mode.width / 2}
                y={mode.y + 43}
                textAnchor="middle"
                fill={drawingMode ? "#bbf7d0" : "#bae6fd"}
                fontSize={11}
                fontWeight="900"
            >
                {drawingMode ? "DRAWING" : "OBJECT"}
            </text>

            <text
                x={mode.x + mode.width / 2}
                y={mode.y + 59}
                textAnchor="middle"
                fill={drawingMode ? "#86efac" : "#94a3b8"}
                fontSize={7}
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
                        rx={8}
                        fill="#0b1220"
                        fillOpacity={0.4}
                        style={glow(paletteOpen)}
                        stroke={paletteOpen ? "#38bdf8" : "#47708f"}
                        strokeWidth={paletteOpen ? 2.5 : 1.5}
                    />

                    <text
                        x={tools.x + tools.width / 2}
                        y={tools.y + 27}
                        textAnchor="middle"
                        fill="#bae6fd"
                        fontSize={13}
                        fontWeight="900"
                    >
                        TOOLS
                    </text>

                    <text
                        x={tools.x + tools.width / 2}
                        y={tools.y + 48}
                        textAnchor="middle"
                        fill="#94a3b8"
                        fontSize={8}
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
                        rx={8}
                        fill={guidedSnap ? "#123d32" : "#0b1220"}
                        fillOpacity={0.4}
                        style={glow(guidedSnap)}
                        stroke={guidedSnap ? "#22c55e" : "#47708f"}
                        strokeWidth={guidedSnap ? 2.5 : 1.5}
                    />

                    <text
                        x={guided.x + guided.width / 2}
                        y={guided.y + 21}
                        textAnchor="middle"
                        fill={guidedSnap ? "#bbf7d0" : "#bae6fd"}
                        fontSize={9}
                        fontWeight="900"
                    >
                        GUIDED SNAP
                    </text>

                    <text
                        x={guided.x + guided.width / 2}
                        y={guided.y + 37}
                        textAnchor="middle"
                        fill={guidedSnap ? "#86efac" : "#94a3b8"}
                        fontSize={8}
                    >
                        {guidedSnap ? "ON · 4.5 CM" : "OFF · FREEHAND"}
                    </text>
                </g>
            )}

            {/* Gesture grouping panel */}
            {[
                ...(drawingMode ? [{
                    rect: DRAWING_UI_LAYOUT.groupToggle,
                    title: groupMode ? "GROUP ON" : "GROUP",
                    note: groupMode ? `${groupCount} SELECTED` : "PINCH TO SELECT",
                    on: groupMode,
                }] : []),
                ...(groupMode ? [
                    {
                        rect: DRAWING_UI_LAYOUT.mergeButton,
                        title: "MERGE",
                        note: groupCount >= 2 ? "PINCH TO JOIN" : "SELECT 2+",
                        on: groupCount >= 2,
                    },
                    {
                        rect: DRAWING_UI_LAYOUT.ungroupButton,
                        title: ungrouping ? "UNGROUP ON" : "UNGROUP",
                        note: ungrouping ? "PINCH A GROUP" : "PINCH TO ENABLE",
                        on: ungrouping,
                    },
                ] : []),
            ].map(({ rect, title, note, on }) => (
                <g key={rect.y} textAnchor="middle">
                    <rect {...rect} rx={8} fillOpacity={0.4}
                        style={glow(on)}
                        fill={on ? "#123d32" : "#0b1220"}
                        stroke={on ? "#22c55e" : "#47708f"}
                        strokeWidth={on ? 2.5 : 1.5} />
                    <text x={rect.x + rect.width / 2} y={rect.y + 31}
                        fill={on ? "#bbf7d0" : "#bae6fd"} fontSize={11} fontWeight="900">
                        {title}
                    </text>
                    <text x={rect.x + rect.width / 2} y={rect.y + 49}
                        fill="#94a3b8" fontSize={7}>
                        {note}
                    </text>
                </g>
            ))}

            {/* Undo / Redo (Drawing Mode only) */}
            {drawingMode && [
                { rect: DRAWING_UI_LAYOUT.undoButton, icon: "↶", label: "UNDO" },
                { rect: DRAWING_UI_LAYOUT.redoButton, icon: "↷", label: "REDO" },
            ].map(({ rect, icon, label }) => (
                <g key={label} textAnchor="middle">
                    <rect {...rect} rx={8} fillOpacity={0.4}
                        fill="#0b1220" stroke="#47708f" strokeWidth={1.5} />
                    <text x={rect.x + rect.width / 2} y={rect.y + 38}
                        fill="#bae6fd" fontSize={20} fontWeight="900">{icon}</text>
                    <text x={rect.x + rect.width / 2} y={rect.y + 57}
                        fill="#94a3b8" fontSize={8}>{label}</text>
                </g>
            ))}

            {sceneButtons.map(({ id, rect, title, note, on }) => (
                <g key={id} textAnchor="middle" style={{ pointerEvents: "auto", cursor: "pointer" }} onClick={() => activateSceneControl(id)}>
                    <rect id={id} {...rect} rx={8} fill={on ? "#123d32" : "#0b1220"} fillOpacity={0.4}
                        stroke={on ? "#22c55e" : "#47708f"} strokeWidth={on ? 2.5 : 1.5} style={glow(on)} />
                    <text x={rect.x + rect.width / 2} y={rect.y + 31} fill={on ? "#bbf7d0" : "#bae6fd"} fontSize={10} fontWeight="900">{title}</text>
                    <text x={rect.x + rect.width / 2} y={rect.y + 49} fill="#94a3b8" fontSize={7}>{note}</text>
                </g>
            ))}

            {/* Status banner */}
            {banner && (
                <g textAnchor="middle">
                    <rect x={270} y={14} width={460} height={38} rx={19}
                        fill={banner.color} fillOpacity={0.94} />
                    <text x={500} y={39} fill="#fff" fontSize={15} fontWeight="900">
                        {banner.text}
                    </text>
                </g>
            )}

            {isDrawing && (
                <text
                    x={500}
                    y={38}
                    textAnchor="middle"
                    fill="#4ade80"
                    fontSize={18}
                    fontWeight="900"
                >
                    {selectedTool === "eraser" ? "ERASING" : "DRAWING"}
                </text>
            )}

            {lockedObjectNotice && (
                <g textAnchor="middle">
                    <rect
                        x={270}
                        y={62}
                        width={460}
                        height={36}
                        rx={9}
                        fill="#7f1d1d"
                        fillOpacity={0.96}
                        stroke="#fb7185"
                        strokeWidth={1.5}
                    />
                    <text
                        x={500}
                        y={85}
                        fill="#fff"
                        fontSize={13}
                        fontWeight={900}
                    >
                        {lockedObjectNotice}
                    </text>
                </g>
            )}

            {/* Expanded tool palette */}

            {drawingMode && paletteOpen && [
                { title: "DRAWING TOOLS", first: 0 },
                { title: "READY-MADE MESHES", first: DRAWING_TOOLS.length },
            ].map(({ title, first }) => {
                const rect = getDrawingToolBounds(first);
                return (
                    <text key={title} x={rect.x} y={rect.y - 8} fill="#e2e8f0"
                        stroke="#0b1220" strokeWidth={3} paintOrder="stroke"
                        fontSize={13} fontWeight="900">{title}</text>
                );
            })}

            {drawingMode && paletteOpen && PALETTE_TOOLS.map(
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
                                rx={8}
                                fill={selected ? "#14532d" : "#0b1220"}
                                fillOpacity={0.45}
                                style={glow(selected)}
                                stroke={selected ? "#22c55e" : "#42627f"}
                                strokeWidth={selected ? 2.5 : 1.5}
                            />

                            <text
                                x={rect.x + rect.width / 2}
                                y={rect.y + 35}
                                textAnchor="middle"
                                fill="#7dd3fc"
                                fontSize={22}
                            >
                                {tool.icon}
                            </text>

                            <text
                                x={rect.x + rect.width / 2}
                                y={rect.y + 60}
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

            {!drawingMode && !groupMode && !paletteOpen && handRings.map((ring, i) => (
                <g
                    key={i}
                    transform={`translate(${ring.x * DRAWING_UI_LAYOUT.viewBoxWidth} ${ring.y * DRAWING_UI_LAYOUT.viewBoxHeight})`}
                >
                    <circle
                        r={ring.pinching ? 13 : 28 - 18 * ring.strength}
                        stroke={ring.pinching ? "#22c55e" : "#22d3ee"}
                        strokeWidth={ring.pinching ? 4 : 2}
                        fill={ring.pinching ? "#22c55e" : "#22d3ee"}
                        fillOpacity={ring.pinching ? 0.35 : 0.08}
                    />
                    <circle r={4} fill={ring.pinching ? "#fff" : "#67e8f9"} />
                </g>
            ))}

            {(drawingMode || groupMode || paletteOpen) && pointer && (
                <g
                    transform={`translate(${pointer.x * DRAWING_UI_LAYOUT.viewBoxWidth} ${pointer.y * DRAWING_UI_LAYOUT.viewBoxHeight})`}
                >
                    {/* Ring closes in as the fingers approach a pinch. */}
                    <circle
                        r={pointer.pinching ? 13 : 28 - 18 * (pointer.strength ?? 0)}
                        stroke={isDrawing ? "#ef4444" : pointer.pinching ? "#22c55e" : "#22d3ee"}
                        strokeWidth={pointer.pinching ? 4 : 2}
                        fill={isDrawing ? "#ef4444" : "#22d3ee"}
                        fillOpacity={pointer.pinching ? 0.35 : 0.08}
                    />
                    <circle r={4} fill={pointer.pinching ? "#fff" : "#67e8f9"} />

                    {pointer.snapped && (
                        <>
                            <rect x={-18} y={-18} width={36} height={36} fill="none"
                                stroke="#facc15" strokeWidth={3} />
                            <text y={34} textAnchor="middle" fill="#facc15"
                                fontSize={11} fontWeight="900">
                                SNAP
                            </text>
                        </>
                    )}
                </g>
            )}
        </svg>
    );
}
