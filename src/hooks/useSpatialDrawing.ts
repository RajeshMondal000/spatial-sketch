import {
    useCallback,
    useRef,
    useState,
} from "react";

import type { NormalizedLandmark } from "@mediapipe/tasks-vision";

import { getHandScale } from "../utils/handGeometry";

import {
    buildSpatialDrawing,
    drawingPointDistance,
    DRAWING_UI_LAYOUT,
    DRAWING_TOOLS,
    getDrawingToolIndex,
    isInsideDrawingRect,
    type DrawingPointer,
    type SpatialDrawingTool,
    type SpatialDrawingRuntime,
    type SpatialDrawing,
} from "../vision/spatialDrawing";

import type { SpatialPoint } from "../vision/spatialMapping";

const DRAW_PINCH_START = 0.22;
const DRAW_PINCH_RELEASE = 0.38;

const DRAW_CONFIRM_MS = 90;
const RELEASE_CONFIRM_MS = 100;

const MIN_POINT_DISTANCE = 0.0025;
const MAX_POINT_DISTANCE = 0.18;

const ERASE_RADIUS = 0.045;

export function useSpatialDrawing(
    onDrawingsCommit: (drawings: SpatialDrawing[]) => void
) {
    const [selectedTool, setSelectedTool] =
        useState<SpatialDrawingTool | null>(null);
    // The application starts in Object Mode.
    const [drawingMode, setDrawingMode] =
        useState(false);

    const drawingModeRef = useRef(false);

    const [paletteOpen, setPaletteOpen] =
        useState(false);

    const [isDrawing, setIsDrawing] =
        useState(false);

    const [pointer, setPointer] =
        useState<DrawingPointer>(null);

    const drawingRuntimeRef = useRef<SpatialDrawingRuntime>({
        drawings: [],
        active: null,
    });

    const selectedToolRef =
        useRef<SpatialDrawingTool | null>(null);

    const paletteOpenRef = useRef(false);

    const suppressUntilOpenRef = useRef(false);
    // Prevent the Mode-switching pinch from being interpreted
    // as an object grab when returning to Object Mode.
    const modeTransitionPendingRef = useRef(false);

    const pinchRef = useRef({
        active: false,
        ratio: null as number | null,
        candidateAt: null as number | null,
        releaseAt: null as number | null,
    });

    const activeToolRef =
        useRef<SpatialDrawingTool | null>(null);

    const activeSamplesRef = useRef<SpatialPoint[]>([]);

    const activeStrokeIdRef = useRef("");

    const revisionRef = useRef(0);

    const lastPointerUpdateRef = useRef(0);

    const lastEraseAtRef = useRef(0);

    const idCounterRef = useRef(0);

    const handleDrawingFrame = useCallback(
        (
            hand: NormalizedLandmark[] | null,
            point: SpatialPoint | null,
            timestamp: number
        ): boolean => {
            const pinch = pinchRef.current;

            const setTool = (
                tool: SpatialDrawingTool | null
            ) => {
                selectedToolRef.current = tool;
                setSelectedTool(tool);
            };

            const setMenu = (open: boolean) => {
                paletteOpenRef.current = open;
                setPaletteOpen(open);
            };

            const changeMode = (nextMode: boolean) => {
                drawingModeRef.current = nextMode;
                setDrawingMode(nextMode);

                // When leaving Drawing Mode, promote all completed
                // strokes into normal scene objects.
                if (!nextMode) {
                    const completedDrawings = [
                        ...drawingRuntimeRef.current.drawings,
                    ];

                    if (completedDrawings.length > 0) {
                        onDrawingsCommit(completedDrawings);

                        // Clear only after successful conversion.
                        drawingRuntimeRef.current.drawings = [];
                    }
                }

                // Every new Drawing Mode starts with a fresh tool selection.
                setTool(null);
                setMenu(false);

                activeToolRef.current = null;
                activeSamplesRef.current = [];

                drawingRuntimeRef.current.active = null;

                setIsDrawing(false);
            };

            const finishStroke = () => {
                const tool = activeToolRef.current;

                if (
                    tool &&
                    tool !== "eraser" &&
                    activeSamplesRef.current.length >= 2
                ) {
                    const drawing = buildSpatialDrawing(
                        tool,
                        activeSamplesRef.current,
                        activeStrokeIdRef.current,
                        ++revisionRef.current
                    );

                    if (drawing) {
                        drawingRuntimeRef.current.drawings = [
                            ...drawingRuntimeRef.current.drawings,
                            drawing,
                        ];
                    }
                }

                drawingRuntimeRef.current.active = null;

                activeSamplesRef.current = [];
                activeToolRef.current = null;

                setIsDrawing(false);
            };

            const eraseNearestDrawing = (
                erasePoint: SpatialPoint
            ) => {
                const drawings =
                    drawingRuntimeRef.current.drawings;

                let nearestIndex = -1;
                let nearestDistance = Infinity;

                drawings.forEach((drawing, drawingIndex) => {
                    drawing.segments.forEach((segment) => {
                        if (segment.length === 1) {
                            const distance = Math.hypot(
                                erasePoint.x - segment[0].x,
                                erasePoint.y - segment[0].y,
                                erasePoint.z - segment[0].z
                            );

                            if (distance < nearestDistance) {
                                nearestDistance = distance;
                                nearestIndex = drawingIndex;
                            }

                            return;
                        }

                        for (let i = 1; i < segment.length; i++) {
                            const distance = drawingPointDistance(
                                erasePoint,
                                segment[i - 1],
                                segment[i]
                            );

                            if (distance < nearestDistance) {
                                nearestDistance = distance;
                                nearestIndex = drawingIndex;
                            }
                        }
                    });
                });

                if (
                    nearestIndex >= 0 &&
                    nearestDistance <= ERASE_RADIUS
                ) {
                    drawingRuntimeRef.current.drawings =
                        drawings.filter(
                            (_, index) => index !== nearestIndex
                        );
                }
            };

            const appendPoint = (nextPoint: SpatialPoint) => {
                const samples = activeSamplesRef.current;
                const previous = samples[samples.length - 1];

                if (previous) {
                    const distance = Math.hypot(
                        nextPoint.x - previous.x,
                        nextPoint.y - previous.y,
                        nextPoint.z - previous.z
                    );

                    if (distance < MIN_POINT_DISTANCE) return;

                    // Reject large one-frame tracking jumps.
                    if (distance > MAX_POINT_DISTANCE) return;
                }

                samples.push({ ...nextPoint });

                const tool = activeToolRef.current;

                if (!tool || tool === "eraser") return;

                const active = buildSpatialDrawing(
                    tool,
                    samples,
                    activeStrokeIdRef.current,
                    ++revisionRef.current
                );

                drawingRuntimeRef.current.active = active;
            };

            // --------------------------------------------------
            // HAND LOST
            // --------------------------------------------------

            if (!hand || hand.length < 21) {
                if (pinch.active) {
                    finishStroke();
                }

                pinch.active = false;
                pinch.ratio = null;
                pinch.candidateAt = null;
                pinch.releaseAt = null;

                suppressUntilOpenRef.current = false;
                modeTransitionPendingRef.current = false;

                setPointer(null);

                return (
                    drawingModeRef.current ||
                    selectedToolRef.current !== null ||
                    paletteOpenRef.current
                );
            }

            // --------------------------------------------------
            // POINTER POSITION
            // --------------------------------------------------

            const midpointX =
                (hand[4].x + hand[8].x) / 2;

            const midpointY =
                (hand[4].y + hand[8].y) / 2;

            // The webcam and landmark canvas are horizontally mirrored.
            // Convert raw camera coordinates into displayed screen coordinates.
            const displayX = 1 - midpointX;

            const uiX =
                displayX * DRAWING_UI_LAYOUT.viewBoxWidth;

            const uiY =
                midpointY * DRAWING_UI_LAYOUT.viewBoxHeight;

            if (
                timestamp - lastPointerUpdateRef.current >= 66
            ) {
                setPointer({
                    x: displayX,
                    y: midpointY,
                });

                lastPointerUpdateRef.current = timestamp;
            }

            // --------------------------------------------------
            // PINCH DETECTION
            // --------------------------------------------------

            const rawRatio =
                Math.hypot(
                    hand[4].x - hand[8].x,
                    hand[4].y - hand[8].y
                ) / getHandScale(hand);

            const smoothedRatio =
                pinch.ratio === null
                    ? rawRatio
                    : pinch.ratio +
                    0.45 * (rawRatio - pinch.ratio);

            pinch.ratio = smoothedRatio;

            let pinchStarted = false;
            let pinchEnded = false;

            if (!pinch.active) {
                pinch.releaseAt = null;

                if (smoothedRatio < DRAW_PINCH_START) {
                    if (pinch.candidateAt === null) {
                        pinch.candidateAt = timestamp;
                    }

                    if (
                        timestamp - pinch.candidateAt >=
                        DRAW_CONFIRM_MS
                    ) {
                        pinch.active = true;
                        pinchStarted = true;
                        pinch.candidateAt = null;
                    }
                } else {
                    pinch.candidateAt = null;
                }
            } else {
                pinch.candidateAt = null;

                if (smoothedRatio > DRAW_PINCH_RELEASE) {
                    if (pinch.releaseAt === null) {
                        pinch.releaseAt = timestamp;
                    }

                    if (
                        timestamp - pinch.releaseAt >=
                        RELEASE_CONFIRM_MS
                    ) {
                        pinch.active = false;
                        pinchEnded = true;
                        pinch.releaseAt = null;
                    }
                } else {
                    pinch.releaseAt = null;
                }
            }


            // --------------------------------------------------
            // MODE AND TOOL SELECTION
            // --------------------------------------------------

            let handledUiAction = false;

            if (pinchStarted) {
                // The Mode button works in both modes.
                const onModeToggle = isInsideDrawingRect(
                    uiX,
                    uiY,
                    DRAWING_UI_LAYOUT.modeToggle
                );

                if (onModeToggle) {
                    // Finalize any unfinished stroke before changing mode.
                    finishStroke();

                    changeMode(!drawingModeRef.current);

                    // Consume this pinch until the fingers open.
                    suppressUntilOpenRef.current = true;
                    modeTransitionPendingRef.current = true;

                    handledUiAction = true;
                } else if (drawingModeRef.current) {
                    // The Tools launcher exists only in Drawing Mode.
                    const onToolsToggle = isInsideDrawingRect(
                        uiX,
                        uiY,
                        DRAWING_UI_LAYOUT.toolsToggle
                    );

                    if (onToolsToggle) {
                        setMenu(!paletteOpenRef.current);

                        suppressUntilOpenRef.current = true;
                        handledUiAction = true;
                    } else if (paletteOpenRef.current) {
                        // Select a tool from the expanded palette.
                        const selectedIndex = getDrawingToolIndex(
                            uiX,
                            uiY
                        );

                        if (selectedIndex >= 0) {
                            setTool(
                                DRAWING_TOOLS[selectedIndex].id
                            );
                        }

                        setMenu(false);

                        suppressUntilOpenRef.current = true;
                        handledUiAction = true;
                    } else if (selectedToolRef.current) {
                        // Start a new stroke only when a tool
                        // has already been selected.
                        activeToolRef.current =
                            selectedToolRef.current;

                        activeSamplesRef.current = [];

                        activeStrokeIdRef.current =
                            `drawing-${Date.now()}-${++idCounterRef.current}`;

                        if (activeToolRef.current === "eraser") {
                            if (point) {
                                eraseNearestDrawing(point);
                            }

                            setIsDrawing(true);
                        } else {
                            if (point) {
                                appendPoint(point);
                            }

                            setIsDrawing(true);
                        }
                    }
                }
            }


            // --------------------------------------------------
            // DRAW WHILE PINCHING
            // --------------------------------------------------

            if (
                pinch.active &&
                !handledUiAction &&
                !suppressUntilOpenRef.current &&
                activeToolRef.current
            ) {
                if (activeToolRef.current === "eraser") {
                    if (
                        point &&
                        timestamp - lastEraseAtRef.current >= 100
                    ) {
                        eraseNearestDrawing(point);
                        lastEraseAtRef.current = timestamp;
                    }
                } else if (point) {
                    appendPoint(point);
                }
            }


            // --------------------------------------------------
            // RELEASE / PAUSE DRAWING
            // --------------------------------------------------

            let modeTransitionCompleted = false;

            if (pinchEnded) {
                finishStroke();

                modeTransitionCompleted =
                    modeTransitionPendingRef.current;

                suppressUntilOpenRef.current = false;
                modeTransitionPendingRef.current = false;
            }

            // When drawing mode is active, consume normal object gestures.
            return (
                drawingModeRef.current ||
                paletteOpenRef.current ||
                suppressUntilOpenRef.current ||
                modeTransitionPendingRef.current ||
                modeTransitionCompleted
            );
        },
        [onDrawingsCommit]
    );

    return {
        drawingMode,
        selectedTool,
        paletteOpen,
        isDrawing,
        pointer,

        drawingRuntimeRef,

        handleDrawingFrame,
    };
}