import {
    useCallback,
    useRef,
    useState,
    type MutableRefObject,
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
    GUIDED_SNAP_RADIUS_METERS,
    type DrawingPointer,
    type SpatialDrawingTool,
    type SpatialDrawingRuntime,
    type SpatialDrawing,
} from "../vision/spatialDrawing";

import {
    transformDrawingSegmentsToWorld,
    type SpatialSceneObject,
} from "../vision/spatialScene";

import type { SpatialPoint } from "../vision/spatialMapping";

const DRAW_PINCH_START = 0.22;
const DRAW_PINCH_RELEASE = 0.38;

const DRAW_CONFIRM_MS = 90;
const RELEASE_CONFIRM_MS = 100;

const MIN_POINT_DISTANCE = 0.0025;
const MAX_POINT_DISTANCE = 0.18;

const ERASE_RADIUS = 0.045;

export function useSpatialDrawing(
    onDrawingsCommit: (drawings: SpatialDrawing[]) => void,
    sceneObjectsRef: MutableRefObject<SpatialSceneObject[]>
) {
    const [selectedTool, setSelectedTool] =
        useState<SpatialDrawingTool | null>(null);
    // The application starts in Object Mode.
    const [drawingMode, setDrawingMode] =
        useState(false);

    const drawingModeRef = useRef(false);

    const [paletteOpen, setPaletteOpen] =
        useState(false);
    // Guided Snap is disabled by default.
    const [guidedSnap, setGuidedSnap] =
        useState(false);

    const guidedSnapRef = useRef(false);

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

    // Cache transformed drawing geometry. The cache is rebuilt
    // whenever scene objects or completed temporary strokes change.
    const snapGeometryCacheRef = useRef<{
        sceneObjects: SpatialSceneObject[];
        pendingDrawings: SpatialDrawing[];
        segments: {
            ownerId: string;
            points: SpatialPoint[];
        }[];
    } | null>(null);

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


            const setGuidedSnapMode = (enabled: boolean) => {
                guidedSnapRef.current = enabled;
                setGuidedSnap(enabled);
            };

            // --------------------------------------------------
            // GET EXISTING STRUCTURE GEOMETRY
            // --------------------------------------------------

            const getSnapTargetSegments = () => {
                const currentObjects = sceneObjectsRef.current;

                const pendingDrawings =
                    drawingRuntimeRef.current.drawings;

                const cached = snapGeometryCacheRef.current;

                if (
                    cached &&
                    cached.sceneObjects === currentObjects &&
                    cached.pendingDrawings === pendingDrawings
                ) {
                    return cached.segments;
                }

                // Existing scene structures, identified by their scene-object ID.
                const committedSegments = currentObjects
                    .filter(object =>
                        object.visible &&
                        object.type === "drawing" &&
                        Boolean(object.drawingSegments?.length)
                    )
                    .flatMap(object =>
                        transformDrawingSegmentsToWorld(object).map(points => ({
                            ownerId: object.id,
                            points,
                        }))
                    );

                // Temporary completed strokes, identified by their drawing ID.
                const pendingSegments = pendingDrawings.flatMap(
                    drawing =>
                        drawing.segments.map(points => ({
                            ownerId: drawing.id,
                            points,
                        }))
                );

                const segments = [
                    ...committedSegments,
                    ...pendingSegments,
                ];

                snapGeometryCacheRef.current = {
                    sceneObjects: currentObjects,
                    pendingDrawings,
                    segments,
                };

                return segments;
            };

            // --------------------------------------------------
            // FIND THE CLOSEST POINT ON EXISTING GEOMETRY
            // --------------------------------------------------


            const snapPointToStructure = (
                source: SpatialPoint
            ): {
                point: SpatialPoint;
                ownerId: string | null;
            } => {
                if (!guidedSnapRef.current) {
                    return {
                        point: { ...source },
                        ownerId: null,
                    };
                }

                const targets = getSnapTargetSegments();

                let closestPoint: SpatialPoint | null = null;
                let closestOwnerId: string | null = null;

                let closestDistance =
                    GUIDED_SNAP_RADIUS_METERS;

                for (const target of targets) {
                    const segment = target.points;

                    for (let i = 1; i < segment.length; i++) {
                        const a = segment[i - 1];
                        const b = segment[i];

                        const dx = b.x - a.x;
                        const dy = b.y - a.y;
                        const dz = b.z - a.z;

                        const lengthSquared =
                            dx * dx + dy * dy + dz * dz;

                        if (lengthSquared < 0.00000001) continue;

                        const t = Math.max(
                            0,
                            Math.min(
                                1,
                                (
                                    (source.x - a.x) * dx +
                                    (source.y - a.y) * dy +
                                    (source.z - a.z) * dz
                                ) / lengthSquared
                            )
                        );

                        const candidate: SpatialPoint = {
                            x: a.x + t * dx,
                            y: a.y + t * dy,
                            z: a.z + t * dz,
                        };

                        const distance = Math.hypot(
                            source.x - candidate.x,
                            source.y - candidate.y,
                            source.z - candidate.z
                        );

                        if (distance < closestDistance) {
                            closestDistance = distance;
                            closestPoint = candidate;
                            closestOwnerId = target.ownerId;
                        }
                    }
                }

                return {
                    point: closestPoint ?? { ...source },
                    ownerId: closestOwnerId,
                };
            };


            // --------------------------------------------------
            // SNAP STROKE ENDPOINTS
            // --------------------------------------------------


            const getGuidedSamples = (
                samples: SpatialPoint[]
            ): {
                samples: SpatialPoint[];
                snapConnections: string[];
            } => {
                const result = samples.map(point => ({ ...point }));

                const connections = new Set<string>();

                if (
                    !guidedSnapRef.current ||
                    result.length < 2
                ) {
                    return {
                        samples: result,
                        snapConnections: [],
                    };
                }

                // Snap the first endpoint.
                const startSnap = snapPointToStructure(result[0]);

                result[0] = startSnap.point;

                if (startSnap.ownerId) {
                    connections.add(startSnap.ownerId);
                }

                // Snap the last endpoint.
                const lastIndex = result.length - 1;

                const endSnap = snapPointToStructure(
                    result[lastIndex]
                );

                result[lastIndex] = endSnap.point;

                if (endSnap.ownerId) {
                    connections.add(endSnap.ownerId);
                }

                return {
                    samples: result,
                    snapConnections: [...connections],
                };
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
                    const guidedResult =
                        getGuidedSamples(activeSamplesRef.current);

                    const drawing = buildSpatialDrawing(
                        tool,
                        guidedResult.samples,
                        activeStrokeIdRef.current,
                        ++revisionRef.current
                    );

                    if (drawing) {
                        drawing.snapConnections =
                            guidedResult.snapConnections;

                        drawing.thickness = 0.003;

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

                const guidedResult = getGuidedSamples(samples);

                const active = buildSpatialDrawing(
                    tool,
                    guidedResult.samples,
                    activeStrokeIdRef.current,
                    ++revisionRef.current
                );

                if (active) {
                    active.snapConnections =
                        guidedResult.snapConnections;

                    active.thickness = 0.003;
                }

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
                    // Guided Snap can be toggled independently of the tool palette.
                    const onGuidedToggle = isInsideDrawingRect(
                        uiX,
                        uiY,
                        DRAWING_UI_LAYOUT.guidedToggle
                    );

                    // The Tools launcher exists only in Drawing Mode.
                    const onToolsToggle = isInsideDrawingRect(
                        uiX,
                        uiY,
                        DRAWING_UI_LAYOUT.toolsToggle
                    );

                    if (onGuidedToggle) {
                        setGuidedSnapMode(!guidedSnapRef.current);

                        suppressUntilOpenRef.current = true;
                        handledUiAction = true;
                    } else if (onToolsToggle) {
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
        [onDrawingsCommit, sceneObjectsRef]
    );


    const undoLastDrawing = useCallback((): boolean => {
        // Cancel an unfinished stroke first.
        if (
            activeSamplesRef.current.length > 0 ||
            drawingRuntimeRef.current.active
        ) {
            activeSamplesRef.current = [];
            activeToolRef.current = null;

            drawingRuntimeRef.current.active = null;

            pinchRef.current.active = false;
            pinchRef.current.candidateAt = null;
            pinchRef.current.releaseAt = null;

            suppressUntilOpenRef.current = true;

            setIsDrawing(false);

            return true;
        }

        // Otherwise remove the most recently completed temporary stroke.
        const completed =
            drawingRuntimeRef.current.drawings;

        if (completed.length === 0) return false;

        drawingRuntimeRef.current.drawings =
            completed.slice(0, -1);

        return true;
    }, []);


    return {
        drawingMode,
        guidedSnap,
        selectedTool,
        paletteOpen,
        isDrawing,
        pointer,

        drawingRuntimeRef,
        undoLastDrawing,

        handleDrawingFrame,
    };
}