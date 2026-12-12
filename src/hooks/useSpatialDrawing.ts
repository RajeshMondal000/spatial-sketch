import {
    useCallback,
    useEffect,
    useRef,
    useState,
    type MutableRefObject,
} from "react";

import type { NormalizedLandmark } from "@mediapipe/tasks-vision";

import { getHandScale } from "../utils/handGeometry";

import {
    buildSpatialDrawing,
    DRAWING_UI_LAYOUT,
    getDrawingToolIndex,
    PALETTE_TOOLS,
    isMeshTool,
    type MeshToolId,
    isInsideDrawingRect,
    type DrawingPointer,
    type SpatialDrawingTool,
    type SpatialDrawingRuntime,
    type SpatialDrawing,
} from "../vision/spatialDrawing";

import type { SpatialSceneObject } from "../vision/spatialScene";

import {
    closestOnScreen,
    getOutline,
    pickObject,
    type ScreenProjector,
} from "../vision/sceneInteraction";

import type { SpatialPoint } from "../vision/spatialMapping";

// Aspect-corrected thumb/index distance relative to hand size.
const DRAW_PINCH_START = 0.34;
const DRAW_PINCH_RELEASE = 0.52;

const DRAW_CONFIRM_MS = 50;
const RELEASE_CONFIRM_MS = 140;

// Screen distances, in overlay units (screen width = 1000).
const SNAP_RADIUS_UNITS = 32;
const ERASE_RADIUS_UNITS = 24;

const MIN_POINT_DISTANCE = 0.0025;
const MAX_POINT_DISTANCE = 0.18;


// Tolerate brief tracking dropouts without ending the stroke.
const HAND_LOST_GRACE_MS = 200;
// Consecutive "jumps" after which the new position is accepted as real.
const MAX_REJECTED_JUMPS = 2;
const MAX_DRAWING_HISTORY = 50;

export function useSpatialDrawing(
    onDrawingsCommit: (drawings: SpatialDrawing[]) => void,
    sceneObjectsRef: MutableRefObject<SpatialSceneObject[]>,
    actions: {
        group: (ids: string[]) => void;
        ungroup: (ids: string[]) => boolean;
        erase: (objectId: string, segmentIndex: number) => void;
        undo: () => boolean;
        redo: () => boolean;
        addPrimitive: (type: Exclude<MeshToolId, "mesh-cube"> | "cube") => void;
    }
) {
    const actionsRef = useRef(actions);
    useEffect(() => {
        actionsRef.current = actions;
    }, [actions]);

    const [groupMode, setGroupMode] = useState(false);
    const groupModeRef = useRef(false);
    const [groupSelection, setGroupSelection] = useState<string[]>([]);
    const groupSelectionRef = useRef<string[]>([]);
    const ungroupModeRef = useRef(false);
    const noticeRef = useRef({ text: "", until: 0 });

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

    const lastHandSeenAtRef = useRef(0);
    const rejectedJumpsRef = useRef(0);
    // Earlier states of the temporary strokes, used by Undo.
    const pendingHistoryRef = useRef<SpatialDrawing[][]>([]);

    const idCounterRef = useRef(0);

    // Cache transformed drawing geometry. The cache is rebuilt
    // whenever scene objects or completed temporary strokes change.
    const snapGeometryCacheRef = useRef<{
        sceneObjects: SpatialSceneObject[];
        pendingDrawings: SpatialDrawing[];
        targets: {
            ownerId: string;
            segments: SpatialPoint[][];
        }[];
    } | null>(null);

    const handleDrawingFrame = useCallback(
        (
            hand: NormalizedLandmark[] | null,
            point: SpatialPoint | null,
            timestamp: number,
            view: ScreenProjector | null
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
            // GUIDED SNAP (screen space: attach to what the user sees)
            // --------------------------------------------------

            const getSnapTargets = () => {
                const objects = sceneObjectsRef.current;
                const pending = drawingRuntimeRef.current.drawings;
                const cached = snapGeometryCacheRef.current;

                if (
                    cached &&
                    cached.sceneObjects === objects &&
                    cached.pendingDrawings === pending
                ) {
                    return cached.targets;
                }

                // Every visible object (drawings, solids, models)
                // and every temporary stroke.
                const targets = [
                    ...objects.filter(o => o.visible).map(o => ({
                        ownerId: o.id,
                        segments: getOutline(o),
                    })),
                    ...pending.map(d => ({
                        ownerId: d.id,
                        segments: d.segments,
                    })),
                ];

                snapGeometryCacheRef.current = {
                    sceneObjects: objects,
                    pendingDrawings: pending,
                    targets,
                };

                return targets;
            };

            const findSnap = (source: SpatialPoint) => {
                const screen = view?.project(source);
                if (!view || !screen) return null;

                let best: {
                    distance: number;
                    point: SpatialPoint;
                    ownerId: string;
                } | null = null;

                for (const target of getSnapTargets()) {
                    const hit = closestOnScreen(target.segments, screen, view);

                    if (
                        hit &&
                        hit.distance <= SNAP_RADIUS_UNITS &&
                        (!best || hit.distance < best.distance)
                    ) {
                        best = { ...hit, ownerId: target.ownerId };
                    }
                }

                return best;
            };

            const getGuidedSamples = (
                samples: SpatialPoint[],
                tool: SpatialDrawingTool
            ): {
                samples: SpatialPoint[];
                snapConnections: string[];
            } => {
                const result = samples.map(p => ({ ...p }));

                if (!guidedSnapRef.current || result.length < 2) {
                    return { samples: result, snapConnections: [] };
                }

                const last = result.length - 1;
                const start = findSnap(result[0]);
                const end = findSnap(result[last]);

                const startShift = start
                    ? start.point.z - result[0].z
                    : end ? end.point.z - result[last].z : 0;
                const endShift = end
                    ? end.point.z - result[last].z
                    : startShift;

                // Move the whole stroke to the targets' depth, along camera
                // rays so that it does not move on screen.
                result.forEach((p, i) => {
                    const t = tool === "pen" || tool === "polyline" || tool === "line"
                        ? i / last
                        : 0.5;
                    const z = p.z + startShift + (endShift - startShift) * t;
                    const k = z / p.z;
                    result[i] = { x: p.x * k, y: p.y * k, z };
                });

                if (start) result[0] = start.point;
                if (end) result[last] = end.point;

                return {
                    samples: result,
                    snapConnections: [...new Set(
                        [start?.ownerId, end?.ownerId].filter(
                            (id): id is string => Boolean(id)
                        )
                    )],
                };
            };

            const selectForGroup = (ids: string[]) => {
                groupSelectionRef.current = ids;
                setGroupSelection(ids);
            };

            const changeGroupMode = (enabled: boolean) => {
                groupModeRef.current = enabled;
                setGroupMode(enabled);
                ungroupModeRef.current = false;
                selectForGroup([]);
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

                    pendingHistoryRef.current = [];
                }

                // Every new Drawing Mode starts with a fresh tool selection.
                setTool(null);
                setMenu(false);

                activeToolRef.current = null;
                activeSamplesRef.current = [];

                drawingRuntimeRef.current.active = null;

                setIsDrawing(false);
            };

            const pushHistory = () => {
                pendingHistoryRef.current = [
                    ...pendingHistoryRef.current,
                    drawingRuntimeRef.current.drawings,
                ].slice(-MAX_DRAWING_HISTORY);
            };

            const finishStroke = () => {
                const tool = activeToolRef.current;

                if (
                    tool &&
                    tool !== "eraser" &&
                    activeSamplesRef.current.length >= 2
                ) {
                    const guidedResult =
                        getGuidedSamples(activeSamplesRef.current, tool);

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

                        pushHistory();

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

            // Erases what is under the pointer on screen: temporary strokes
            // and drawings already saved to the scene.
            const eraseNearestDrawing = (
                erasePoint: SpatialPoint
            ) => {
                const screen = view?.project(erasePoint);
                if (!view || !screen) return;

                const drawings = drawingRuntimeRef.current.drawings;

                for (const drawing of drawings) {
                    const hit = closestOnScreen(drawing.segments, screen, view);

                    if (hit && hit.distance <= ERASE_RADIUS_UNITS) {
                        pushHistory();
                        drawingRuntimeRef.current.drawings =
                            drawings.filter(d => d !== drawing);
                        return;
                    }
                }

                for (const object of sceneObjectsRef.current) {
                    if (!object.visible || object.type !== "drawing") continue;

                    const hit = closestOnScreen(getOutline(object), screen, view);

                    if (hit && hit.distance <= ERASE_RADIUS_UNITS) {
                        actionsRef.current.erase(object.id, hit.segment);
                        return;
                    }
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

                    // Reject brief tracking jumps. A position that persists is
                    // real movement; otherwise the stroke would freeze for good.
                    if (
                        distance > MAX_POINT_DISTANCE &&
                        rejectedJumpsRef.current < MAX_REJECTED_JUMPS
                    ) {
                        rejectedJumpsRef.current += 1;
                        return;
                    }
                }

                rejectedJumpsRef.current = 0;

                samples.push({ ...nextPoint });

                const tool = activeToolRef.current;

                if (!tool || tool === "eraser") return;

                const guidedResult = getGuidedSamples(samples, tool);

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
                if (
                    timestamp - lastHandSeenAtRef.current <
                    HAND_LOST_GRACE_MS
                ) {
                    return (
                        drawingModeRef.current ||
                        groupModeRef.current ||
                        paletteOpenRef.current ||
                        suppressUntilOpenRef.current
                    );
                }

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
                    groupModeRef.current ||
                    selectedToolRef.current !== null ||
                    paletteOpenRef.current
                );
            }

            lastHandSeenAtRef.current = timestamp;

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

            // --------------------------------------------------
            // PINCH DETECTION
            // --------------------------------------------------

            const aspect = view?.aspect ?? 16 / 9;
            const square = hand.map(p => ({ ...p, y: p.y / aspect }));

            const rawRatio =
                Math.hypot(
                    square[4].x - square[8].x,
                    square[4].y - square[8].y
                ) / getHandScale(square);

            const smoothedRatio =
                pinch.ratio === null
                    ? rawRatio
                    : pinch.ratio +
                    0.6 * (rawRatio - pinch.ratio);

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


            if (
                pinchStarted ||
                pinchEnded ||
                timestamp - lastPointerUpdateRef.current >= 40
            ) {
                setPointer({
                    x: displayX,
                    y: midpointY,
                    ungroup: ungroupModeRef.current,
                    notice: timestamp < noticeRef.current.until
                        ? noticeRef.current.text
                        : "",
                    pinching: pinch.active,
                    // 0 = fingers open, 1 = close enough to pinch.
                    strength: Math.max(0, Math.min(1,
                        (0.9 - smoothedRatio) / (0.9 - DRAW_PINCH_START))),
                    snapped: guidedSnapRef.current &&
                        drawingModeRef.current &&
                        Boolean(point && findSnap(point)),
                });

                lastPointerUpdateRef.current = timestamp;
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

                const notify = (text: string) => {
                    noticeRef.current = { text, until: timestamp + 1800 };
                };

                // Tools / Guided Snap leave group mode and act normally.
                if (groupModeRef.current && (
                    isInsideDrawingRect(uiX, uiY, DRAWING_UI_LAYOUT.toolsToggle) ||
                    isInsideDrawingRect(uiX, uiY, DRAWING_UI_LAYOUT.guidedToggle)
                )) {
                    changeGroupMode(false);
                }

                const onGroupToggle = drawingModeRef.current && isInsideDrawingRect(
                    uiX, uiY, DRAWING_UI_LAYOUT.groupToggle
                );

                if (onGroupToggle) {
                    finishStroke();

                    // Grouping works on saved objects: save the new strokes
                    // first, without leaving Drawing Mode.
                    const pending = drawingRuntimeRef.current.drawings;

                    if (pending.length > 0) {
                        onDrawingsCommit(pending);
                        drawingRuntimeRef.current.drawings = [];
                        pendingHistoryRef.current = [];
                    }

                    setMenu(false);

                    changeGroupMode(!groupModeRef.current);

                    suppressUntilOpenRef.current = true;
                    handledUiAction = true;
                } else if (
                    drawingModeRef.current && (
                        isInsideDrawingRect(uiX, uiY, DRAWING_UI_LAYOUT.undoButton) ||
                        isInsideDrawingRect(uiX, uiY, DRAWING_UI_LAYOUT.redoButton)
                    )
                ) {
                    // Undo / Redo: save pending strokes one by one so each stroke
                    // is its own history step, then step the scene history.
                    finishStroke();

                    const pending = drawingRuntimeRef.current.drawings;

                    if (pending.length > 0) {
                        pending.forEach(drawing => onDrawingsCommit([drawing]));
                        drawingRuntimeRef.current.drawings = [];
                        pendingHistoryRef.current = [];
                    }

                    const isUndo = isInsideDrawingRect(
                        uiX, uiY, DRAWING_UI_LAYOUT.undoButton
                    );
                    const done = isUndo
                        ? actionsRef.current.undo()
                        : actionsRef.current.redo();

                    notify(done
                        ? (isUndo ? "↶ UNDONE" : "↷ REDONE")
                        : (isUndo ? "NOTHING TO UNDO" : "NOTHING TO REDO"));

                    suppressUntilOpenRef.current = true;
                    handledUiAction = true;
                } else if (onModeToggle) {
                    changeGroupMode(false);

                    // Finalize any unfinished stroke before changing mode.
                    finishStroke();

                    changeMode(!drawingModeRef.current);

                    // Consume this pinch until the fingers open.
                    suppressUntilOpenRef.current = true;
                    modeTransitionPendingRef.current = true;

                    handledUiAction = true;
                } else if (groupModeRef.current) {
                    const selection = groupSelectionRef.current;
                    const inside = (rect: typeof DRAWING_UI_LAYOUT.mergeButton) =>
                        isInsideDrawingRect(uiX, uiY, rect);

                    if (inside(DRAWING_UI_LAYOUT.mergeButton)) {
                        if (selection.length >= 2) {
                            actionsRef.current.group(selection);
                            selectForGroup([]);
                            notify("✓ GROUPED");
                        } else {
                            notify("SELECT AT LEAST 2 OBJECTS");
                        }
                    } else if (inside(DRAWING_UI_LAYOUT.ungroupButton)) {
                        ungroupModeRef.current = !ungroupModeRef.current;
                        selectForGroup([]);
                    } else if (view) {
                        const objects = sceneObjectsRef.current;
                        const hit = pickObject(
                            objects, { x: displayX, y: midpointY }, view
                        );

                        if (hit && ungroupModeRef.current) {
                            const ids = objects
                                .filter(o => o.id === hit.id ||
                                    (hit.groupId && o.groupId === hit.groupId))
                                .map(o => o.id);

                            notify(actionsRef.current.ungroup(ids)
                                ? "✓ UNGROUPED"
                                : "THIS OBJECT IS NOT GROUPED");
                        } else if (hit) {
                            // A pinch toggles the object and its whole group.
                            const ids = objects
                                .filter(o => o.id === hit.id ||
                                    (hit.groupId && o.groupId === hit.groupId))
                                .map(o => o.id);

                            selectForGroup(selection.includes(hit.id)
                                ? selection.filter(id => !ids.includes(id))
                                : [...selection, ...ids]);
                        }
                    }

                    suppressUntilOpenRef.current = true;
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
                            const picked = PALETTE_TOOLS[selectedIndex];
                            if (isMeshTool(picked.id)) {
                                actionsRef.current.addPrimitive(picked.id === "mesh-cube" ? "cube" : picked.id);
                            } else {
                                setTool(picked.id as SpatialDrawingTool);
                            }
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
                        rejectedJumpsRef.current = 0;

                        activeStrokeIdRef.current =
                            `drawing-${Date.now()}-${++idCounterRef.current}`;

                        if (activeToolRef.current === "eraser") {
                            if (point) {
                                eraseNearestDrawing(point);
                                lastEraseAtRef.current = timestamp;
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
                // Fingers opening: do not record the release movement.
                pinch.releaseAt === null &&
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
                groupModeRef.current ||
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

            // The pinch stays active so it cannot restart until released.
            pinchRef.current.candidateAt = null;
            pinchRef.current.releaseAt = null;

            suppressUntilOpenRef.current = true;

            setIsDrawing(false);

            return true;
        }

        // Otherwise revert the last stroke addition or erase.
        const previous = pendingHistoryRef.current.pop();

        if (!previous) return false;

        drawingRuntimeRef.current.drawings = previous;

        return true;
    }, []);


    return {
        drawingMode,
        groupMode,
        groupSelection,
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