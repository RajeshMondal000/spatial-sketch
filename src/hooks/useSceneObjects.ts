import { getSceneControls, isSceneRotated } from "../state/sceneControls";
import { constrainScene } from "../vision/sceneInteraction";
import {
  useCallback,
  useRef,
  useState,
  type ChangeEvent,
  type Dispatch,
  type MutableRefObject,
  type SetStateAction,
} from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { ObjectGestureState, GrabbedObjectInfo } from "../types/app.types";
import { createObjectGestureState } from "../types/app.types";
import {
  createSpatialObjectId,
  createSpatialModelObject,
  createSpatialSceneObject,
  createSpatialDrawingObject,
  findObjectAwarePlacement,
  type SpatialPrimitiveType,
  transformDrawingSegmentsToWorld,
  type SpatialSceneObject,
} from "../vision/spatialScene";
import type { SpatialPoint } from "../vision/spatialMapping";
import type { SpatialDrawing } from "../vision/spatialDrawing";


function cloneSceneObjectSnapshot(
  object: SpatialSceneObject
): SpatialSceneObject {
  return {
    ...object,

    position: { ...object.position },
    rotation: { ...object.rotation },

    dimensions: object.dimensions
      ? { ...object.dimensions }
      : undefined,

    drawingSegments: object.drawingSegments?.map(
      segment => segment.map(point => ({ ...point }))
    ),

    drawingSegmentColors: object.drawingSegmentColors
      ? [...object.drawingSegmentColors]
      : undefined,

    drawingSegmentThicknesses:
      object.drawingSegmentThicknesses
        ? [...object.drawingSegmentThicknesses]
        : undefined,
  };
}


type UseSceneObjectsOptions = {
  objectsRef: MutableRefObject<SpatialSceneObject[]>;
  selectedIdRef: MutableRefObject<string | null>;
  hoveredIdsByHandRef: MutableRefObject<[string | null, string | null]>;
  gestureStateRef: MutableRefObject<[ObjectGestureState, ObjectGestureState]>;
  setObjects: Dispatch<SetStateAction<SpatialSceneObject[]>>;
  setSelectedId: Dispatch<SetStateAction<string | null>>;
  setHoveredIdsByHand: Dispatch<SetStateAction<[string | null, string | null]>>;
  setGrabFeedback: (next: GrabbedObjectInfo | null) => void;
  setInteractionMessage: Dispatch<SetStateAction<string>>;
  setModelImportBusy: Dispatch<SetStateAction<boolean>>;
  setModelImportMessage: Dispatch<SetStateAction<string>>;
};

/**
 * IMPROVEMENT: unique, human-friendly names. The old code numbered new
 * objects by the current object count, so after deleting an object the next
 * one could reuse an existing name ("Cube 2" twice).
 */
function createUniqueName(
  baseName: string,
  existing: SpatialSceneObject[]
): string {
  const names = new Set(existing.map(object => object.name));

  let counter = 1;
  while (names.has(`${baseName} ${counter}`)) counter++;

  return `${baseName} ${counter}`;
}

/** Owns scene collection edits and local GLB/self-contained GLTF imports. */
export function useSceneObjects({
  objectsRef, selectedIdRef, hoveredIdsByHandRef, gestureStateRef,
  setObjects, setSelectedId, setHoveredIdsByHand, setGrabFeedback,
  setInteractionMessage, setModelImportBusy, setModelImportMessage,
}: UseSceneObjectsOptions) {
  // --------------------------------------------------
  // SCENE UNDO HISTORY
  // --------------------------------------------------

  const undoStackRef =
    useRef<SpatialSceneObject[][]>([]);

  const [canUndo, setCanUndo] = useState(false);

  // Redo history; cleared by any new change.
  const redoStackRef = useRef<SpatialSceneObject[][]>([]);
  const [canRedo, setCanRedo] = useState(false);

  const lastUndoActionRef = useRef<{
    key: string;
    timestamp: number;
  } | null>(null);

  const recordUndoSnapshot = useCallback(
    (coalesceKey?: string) => {
      const now = Date.now();

      const previous = lastUndoActionRef.current;

      // Combine continuous changes to the same property into
      // one undo action instead of storing every slider frame.
      if (
        coalesceKey &&
        previous?.key === coalesceKey &&
        now - previous.timestamp < 1000
      ) {
        previous.timestamp = now;
        return;
      }

      const snapshot = objectsRef.current.map(
        cloneSceneObjectSnapshot
      );

      undoStackRef.current.push(snapshot);

      if (undoStackRef.current.length > 50) {
        undoStackRef.current.shift();
      }

      setCanUndo(true);
      redoStackRef.current = [];
      setCanRedo(false);

      lastUndoActionRef.current = coalesceKey
        ? { key: coalesceKey, timestamp: now }
        : null;
    },
    [objectsRef]
  );

  const applyHistory = useCallback((direction: "undo" | "redo") => {
    const from = direction === "undo" ? undoStackRef : redoStackRef;
    const to = direction === "undo" ? redoStackRef : undoStackRef;
    const previous = from.current.pop();

    if (!previous) return false;

    to.current.push(objectsRef.current.map(cloneSceneObjectSnapshot));

    const restored = previous.map(
      cloneSceneObjectSnapshot
    );

    objectsRef.current = restored;

    setObjects(restored);

    // Keep the previous selection if it still exists.
    const selectedStillExists = restored.some(
      object => object.id === selectedIdRef.current
    );

    const nextSelectedId = selectedStillExists
      ? selectedIdRef.current
      : restored.length > 0
        ? restored[restored.length - 1].id
        : null;

    selectedIdRef.current = nextSelectedId;
    setSelectedId(nextSelectedId);

    // Clear stale gesture references.
    hoveredIdsByHandRef.current = [null, null];
    setHoveredIdsByHand([null, null]);

    gestureStateRef.current = [
      createObjectGestureState(),
      createObjectGestureState(),
    ];

    setGrabFeedback(null);

    setCanUndo(undoStackRef.current.length > 0);
    setCanRedo(redoStackRef.current.length > 0);

    lastUndoActionRef.current = null;

    setInteractionMessage(direction === "undo"
      ? "Undid the previous scene operation."
      : "Redid the scene operation.");

    return true;
  }, [
    objectsRef,
    selectedIdRef,
    hoveredIdsByHandRef,
    gestureStateRef,
    setObjects,
    setSelectedId,
    setHoveredIdsByHand,
    setGrabFeedback,
    setInteractionMessage,
  ]);

  const undoSceneChange = useCallback(() => applyHistory("undo"), [applyHistory]);
  const redoSceneChange = useCallback(() => applyHistory("redo"), [applyHistory]);

  // Scene editing is disabled while the scene is rotated / in rotation mode.
  const editBlocked = () => {
    if (isSceneRotated() || getSceneControls().rotateMode) {
      setInteractionMessage("Return to Front view to edit the scene.");
      return true;
    }
    return false;
  };

  const updateSceneObject = useCallback((id: string, patch: Partial<SpatialSceneObject>) => {
    if (editBlocked() && !("locked" in patch)) return;
    // Locked objects ignore edits until unlocked.
    if (objectsRef.current.find(object => object.id === id)?.locked && !("locked" in patch)) return;
    recordUndoSnapshot(
      `${id}:${Object.keys(patch).sort().join(":")}`
    );
    const updated = constrainScene(
      objectsRef.current,
      objectsRef.current.map(object => object.id === id ? { ...object, ...patch } : object)
    );
    objectsRef.current = updated;
    setObjects(updated);
  }, [
    objectsRef,
    setObjects,
    recordUndoSnapshot,
  ]);

  const addSceneObject = useCallback((type: SpatialPrimitiveType) => {
    if (editBlocked()) return;
    const existing = objectsRef.current;

    const object = createSpatialSceneObject(
      type,
      existing.length
    );

    object.name = createUniqueName(
      object.name.replace(/\s+\d+$/, ""),
      existing
    );

    object.position = findObjectAwarePlacement(
      object,
      existing,
      selectedIdRef.current
    );

    recordUndoSnapshot();

    const next = [...existing, object];

    objectsRef.current = next;
    setObjects(next);

    selectedIdRef.current = object.id;
    setSelectedId(object.id);

    setInteractionMessage(
      `Created ${object.name} using object-aware placement.`
    );
  }, [
    objectsRef,
    selectedIdRef,
    setObjects,
    setSelectedId,
    setInteractionMessage,
    recordUndoSnapshot,
  ]);


  // --------------------------------------------------
  // CONVERT COMPLETED DRAWINGS INTO SCENE OBJECTS
  // --------------------------------------------------


  const addDrawingObjects = useCallback(
    (drawings: SpatialDrawing[]) => {
    if (editBlocked()) return;
      if (drawings.length === 0) return;

      recordUndoSnapshot();

      const existing = objectsRef.current;

      // --------------------------------------------------
      // 1. BUILD CONNECTION GRAPH
      // --------------------------------------------------

      const existingDrawings = existing.filter(
        object =>
          object.type === "drawing" &&
          Boolean(object.drawingSegments?.length)
      );

      const parent = new Map<string, string>();

      for (const object of existingDrawings) {
        parent.set(object.id, object.id);
      }

      for (const drawing of drawings) {
        parent.set(drawing.id, drawing.id);
      }

      const findRoot = (id: string): string => {
        const current = parent.get(id);

        if (!current) return id;

        if (current === id) return id;

        const root = findRoot(current);
        parent.set(id, root);

        return root;
      };

      const union = (a: string, b: string) => {
        if (!parent.has(a) || !parent.has(b)) return;

        const rootA = findRoot(a);
        const rootB = findRoot(b);

        if (rootA !== rootB) {
          parent.set(rootB, rootA);
        }
      };

      // Each snapped stroke connects to the object or
      // temporary stroke that it snapped to.
      for (const drawing of drawings) {
        for (const targetId of drawing.snapConnections ?? []) {
          union(drawing.id, targetId);
        }
      }

      // --------------------------------------------------
      // 2. BUILD CONNECTED COMPONENTS
      // --------------------------------------------------

      type DrawingComponent = {
        existing: SpatialSceneObject[];
        pending: SpatialDrawing[];
      };

      const components = new Map<string, DrawingComponent>();

      for (const object of existingDrawings) {
        const root = findRoot(object.id);

        if (!components.has(root)) {
          components.set(root, {
            existing: [],
            pending: [],
          });
        }

        components.get(root)!.existing.push(object);
      }

      for (const drawing of drawings) {
        const root = findRoot(drawing.id);

        if (!components.has(root)) {
          components.set(root, {
            existing: [],
            pending: [],
          });
        }

        components.get(root)!.pending.push(drawing);
      }

      // --------------------------------------------------
      // 3. CONVERT EACH COMPONENT TO ONE STRUCTURE
      // --------------------------------------------------

      const consumedExistingIds = new Set<string>();

      const created: SpatialSceneObject[] = [];

      for (const component of components.values()) {
        if (component.pending.length === 0) continue;

        const connected =
          component.existing.length > 0 ||
          component.pending.length > 1;

        const worldSegments: SpatialPoint[][] = [];
        const colors: string[] = [];
        const thicknesses: number[] = [];
        const parts: string[] = [];

        // Existing structures must be transformed back
        // into workspace coordinates before merging.
        for (const object of component.existing) {
          const transformed =
            transformDrawingSegmentsToWorld(object);

          transformed.forEach((segment, index) => {
            if (segment.length < 2) return;

            worldSegments.push(segment);
            parts.push(object.drawingSegmentParts?.[index] ?? object.id);

            colors.push(
              object.drawingSegmentColors?.[index] ??
              object.color
            );

            thicknesses.push(
              object.drawingSegmentThicknesses?.[index] ??
              object.drawingThickness ??
              0.003
            );
          });

          consumedExistingIds.add(object.id);
        }

        // New strokes already contain workspace coordinates.
        for (const drawing of component.pending) {
          drawing.segments.forEach(segment => {
            if (segment.length < 2) return;

            worldSegments.push(
              segment.map(point => ({ ...point }))
            );

            colors.push(drawing.color);
            parts.push(drawing.id);

            thicknesses.push(
              drawing.thickness ?? 0.003
            );
          });
        }

        if (worldSegments.length === 0) continue;

        const primaryColor =
          colors[0] ?? "#38bdf8";

        const structure = createSpatialDrawingObject(
          connected ? "structure" : component.pending[0].tool,
          worldSegments,
          primaryColor,
          colors,
          thicknesses
        );

        structure.name = createUniqueName(
          connected
            ? "Structure"
            : `${component.pending[0].tool.charAt(0).toUpperCase()}${component.pending[0].tool.slice(1)} Drawing`,
          [...existing, ...created]
        );

        structure.groupId = component.existing.find(o => o.groupId)?.groupId;

        structure.drawingSegmentParts = parts;

        structure.drawingThickness =
          component.pending[0].thickness ?? 0.003;

        created.push(structure);
      }

      // --------------------------------------------------
      // 4. UPDATE SCENE ATOMICALLY
      // --------------------------------------------------

      const next = [
        ...existing.filter(
          object => !consumedExistingIds.has(object.id)
        ),
        ...created,
      ];

      objectsRef.current = next;

      setObjects(next);

      const lastCreated = created[created.length - 1];

      if (lastCreated) {
        selectedIdRef.current = lastCreated.id;
        setSelectedId(lastCreated.id);
      }

      setInteractionMessage(
        created.length === 1
          ? `${lastCreated.name} added to the scene. Connected strokes are automatically combined.`
          : `${created.length} drawing structures added to the scene.`
      );
    },
    [
      objectsRef,
      selectedIdRef,
      setObjects,
      setSelectedId,
      setInteractionMessage,
      recordUndoSnapshot,
    ]
  );



  // --------------------------------------------------
  // GROUP MULTIPLE DRAWING OBJECTS
  // --------------------------------------------------

  const groupDrawingObjects = useCallback(
    (objectIds: string[]) => {
    if (editBlocked()) return;
      const selectedIds = new Set(objectIds);

      const existing = objectsRef.current;

      const selectedDrawings = existing.filter(
        object =>
          selectedIds.has(object.id) &&
          object.visible &&
          object.type === "drawing" &&
          Boolean(object.drawingSegments?.length)
      );

      if (selectedDrawings.length < 2) {
        setInteractionMessage(
          "Select at least two visible drawing objects to group."
        );
        return;
      }

      const worldSegments: SpatialPoint[][] = [];
      const worldSegmentColors: string[] = [];
      const worldSegmentThicknesses: number[] = [];
      const worldSegmentParts: string[] = [];

      // Convert all selected drawings into workspace coordinates.
      // This also supports grouping an existing grouped structure
      // with newly created drawing objects.
      for (const object of selectedDrawings) {
        const transformedSegments =
          transformDrawingSegmentsToWorld(object);

        transformedSegments.forEach((segment, index) => {
          if (segment.length < 2) return;

          worldSegments.push(segment);
          worldSegmentParts.push(object.drawingSegmentParts?.[index] ?? object.id);

          worldSegmentColors.push(
            object.drawingSegmentColors?.[index] ??
            object.color
          );

          worldSegmentThicknesses.push(
            object.drawingSegmentThicknesses?.[index] ??
            object.drawingThickness ??
            0.003
          );
        });
      }

      if (worldSegments.length === 0) return;

      recordUndoSnapshot();

      // Build one new object containing all selected geometry.
      const groupedObject = createSpatialDrawingObject(
        "group",
        worldSegments,
        selectedDrawings[0].color,
        worldSegmentColors,
        worldSegmentThicknesses
      );

      groupedObject.name = createUniqueName(
        "Structure",
        existing
      );

      groupedObject.drawingSegmentParts = worldSegmentParts;

      groupedObject.drawingThickness =
        selectedDrawings[0].drawingThickness ?? 0.003;

      // Replace the original drawings with the new structure.
      const removedIds = new Set(
        selectedDrawings.map(object => object.id)
      );

      const next = [
        ...existing.filter(object => !removedIds.has(object.id)),
        groupedObject,
      ];

      // Update the live scene synchronously.
      objectsRef.current = next;
      setObjects(next);

      // Select the new group.
      selectedIdRef.current = groupedObject.id;
      setSelectedId(groupedObject.id);

      // Clear stale hover/grab references to the old drawings.
      hoveredIdsByHandRef.current = [null, null];
      setHoveredIdsByHand([null, null]);

      gestureStateRef.current = [
        createObjectGestureState(),
        createObjectGestureState(),
      ];

      setGrabFeedback(null);

      setInteractionMessage(
        `${selectedDrawings.length} drawings grouped into ${groupedObject.name}.`
      );
    },
    [
      objectsRef,
      selectedIdRef,
      hoveredIdsByHandRef,
      gestureStateRef,
      setObjects,
      setSelectedId,
      setHoveredIdsByHand,
      setGrabFeedback,
      setInteractionMessage,
      recordUndoSnapshot,
    ]
  );



  // Gesture grouping: any object types, geometry stays editable.
  const groupObjects = useCallback((ids: string[]) => {
    if (editBlocked()) return;
    const picked = objectsRef.current.filter(object => ids.includes(object.id));
    if (picked.length < 2) return;

    recordUndoSnapshot();
    const groupId = createSpatialObjectId();
    const next = objectsRef.current.map(object =>
      ids.includes(object.id) ? { ...object, groupId, ...(picked.some(o => o.locked) ? { locked: true } : {}) } : object
    );
    objectsRef.current = next;
    setObjects(next);
    setInteractionMessage(`${picked.length} objects now act as one.`);
  }, [objectsRef, setObjects, setInteractionMessage, recordUndoSnapshot]);

  // Releases gesture groups first; otherwise splits merged drawing
  // structures back into their strokes. Returns false if neither applies.
  const ungroupObjects = useCallback((ids: string[]) => {
    if (editBlocked()) return false;
    const picked = objectsRef.current.filter(object => ids.includes(object.id));
    const partOf = (object: SpatialSceneObject, index: number) =>
      object.drawingSegmentParts?.[index] ??
      (object.drawingTool === "structure" || object.drawingTool === "group"
        ? String(index)
        : object.id);
    const partsOf = (object: SpatialSceneObject) =>
      [...new Set((object.drawingSegments ?? []).map((_, i) => partOf(object, i)))];

    const grouped = picked.some(object => object.groupId);
    const splittable = picked.filter(object => partsOf(object).length > 1);
    if (!grouped && splittable.length === 0) return false;

    recordUndoSnapshot();
    let next: SpatialSceneObject[];

    if (grouped) {
      next = objectsRef.current.map(object =>
        ids.includes(object.id) ? { ...object, groupId: undefined } : object
      );
    } else {
      next = objectsRef.current.filter(object => !splittable.includes(object));

      for (const object of splittable) {
        const world = transformDrawingSegmentsToWorld(object);

        for (const part of partsOf(object)) {
          const indices = world.map((_, i) => i).filter(i => partOf(object, i) === part);
          const stroke = createSpatialDrawingObject(
            "pen",
            indices.map(i => world[i]),
            object.color,
            indices.map(i => object.drawingSegmentColors?.[i] ?? object.color),
            indices.map(i => object.drawingSegmentThicknesses?.[i] ?? 0.003)
          );
          stroke.name = createUniqueName("Stroke", next);
          stroke.drawingSegmentParts = indices.map(() => part);
          next.push(stroke);
        }
      }
    }

    objectsRef.current = next;
    setObjects(next);
    if (!next.some(object => object.id === selectedIdRef.current)) {
      selectedIdRef.current = null;
      setSelectedId(null);
    }
    setInteractionMessage("Objects ungrouped.");
    return true;
  }, [objectsRef, selectedIdRef, setObjects, setSelectedId, setInteractionMessage, recordUndoSnapshot]);

  const eraseDrawingSegment = useCallback((id: string, index: number) => {
    if (editBlocked()) return;
    const target = objectsRef.current.find(object => object.id === id);
    if (!target?.drawingSegments) return;

    recordUndoSnapshot();
    // Merged structures lose one stroke; single shapes are removed whole.
    const partial =
      (target.drawingTool === "structure" || target.drawingTool === "group") &&
      target.drawingSegments.length > 1;
    const keep = <T,>(list?: T[]) => list?.filter((_, i) => i !== index);
    const next = partial
      ? objectsRef.current.map(object => object.id === id
        ? {
          ...object,
          // FIX: keep the id (selection/hover/gesture refs stay valid);
          // a revision bump makes renderers rebuild the geometry.
          geometryRevision: (object.geometryRevision ?? 0) + 1,
          drawingSegments: keep(object.drawingSegments),
          drawingSegmentColors: keep(object.drawingSegmentColors),
          drawingSegmentThicknesses: keep(object.drawingSegmentThicknesses),
          drawingSegmentParts: keep(object.drawingSegmentParts),
        }
        : object)
      : objectsRef.current.filter(object => object.id !== id);
    objectsRef.current = next;
    setObjects(next);

    // FIX: a removed object must not stay selected, hovered or grabbed.
    if (!partial) {
      if (selectedIdRef.current === id) {
        selectedIdRef.current = null;
        setSelectedId(null);
      }
      gestureStateRef.current = gestureStateRef.current.map(gesture =>
        gesture.grabbedObjectId === id ? createObjectGestureState() : gesture
      ) as [ObjectGestureState, ObjectGestureState];
      const hovered = hoveredIdsByHandRef.current;
      if (hovered[0] === id || hovered[1] === id) {
        const nextHovered: [string | null, string | null] = [
          hovered[0] === id ? null : hovered[0],
          hovered[1] === id ? null : hovered[1],
        ];
        hoveredIdsByHandRef.current = nextHovered;
        setHoveredIdsByHand(nextHovered);
      }
      setGrabFeedback(null);
    }
    setInteractionMessage("Erased.");
  }, [objectsRef, selectedIdRef, gestureStateRef, hoveredIdsByHandRef, setObjects, setSelectedId, setHoveredIdsByHand, setGrabFeedback, setInteractionMessage, recordUndoSnapshot]);

  const duplicateSceneObject = useCallback(() => {
    if (editBlocked()) return;
    const existing = objectsRef.current;

    const selected = existing.find(
      object => object.id === selectedIdRef.current
    );

    if (!selected) return;

    recordUndoSnapshot();

    const duplicate: SpatialSceneObject = {
      ...selected,
      id: createSpatialObjectId(),
      groupId: undefined,
      name: `${selected.name} Copy`,
      position: { ...selected.position },
      rotation: { ...selected.rotation },
      dimensions: selected.dimensions
        ? { ...selected.dimensions }
        : undefined,

      drawingSegments: selected.drawingSegments?.map(
        segment => segment.map(point => ({ ...point }))
      ),

      drawingSegmentColors: selected.drawingSegmentColors
        ? [...selected.drawingSegmentColors]
        : undefined,

      drawingSegmentThicknesses:
        selected.drawingSegmentThicknesses
          ? [...selected.drawingSegmentThicknesses]
          : undefined,

      drawingThickness: selected.drawingThickness,
    };

    duplicate.position = findObjectAwarePlacement(
      duplicate,
      existing,
      selected.id
    );

    const next = [...existing, duplicate];

    objectsRef.current = next;
    setObjects(next);

    selectedIdRef.current = duplicate.id;
    setSelectedId(duplicate.id);

    setInteractionMessage(
      `Duplicated ${selected.name} beside the original object.`
    );
  }, [
    objectsRef,
    selectedIdRef,
    setObjects,
    setSelectedId,
    setInteractionMessage,
    recordUndoSnapshot,
  ]);

  const deleteSelectedSceneObject = useCallback(() => {
    if (editBlocked()) return;
    const selectedId = selectedIdRef.current;
    if (!selectedId) return;
    const selectedObj = objectsRef.current.find(object => object.id === selectedId);
    const groupId = selectedObj?.groupId;
    // Locked if the object, or any member of its group, is locked.
    if (selectedObj?.locked || (groupId && objectsRef.current.some(o => o.groupId === groupId && o.locked))) return;

    recordUndoSnapshot();
    // A group is deleted as one object.
    const next = objectsRef.current.filter(
      object => object.id !== selectedId && !(groupId && object.groupId === groupId)
    );
    objectsRef.current = next;
    setObjects(next);
    const nextSelectedId = next[0]?.id ?? null;
    selectedIdRef.current = nextSelectedId;
    setSelectedId(nextSelectedId);

    // FIX: a deleted object could stay "grabbed" or "hovered", leaving a
    // hand stuck in a grab state that pointed at a missing object and a
    // highlight/feedback badge for something that no longer exists.
    gestureStateRef.current = gestureStateRef.current.map(gesture =>
      gesture.grabbedObjectId === selectedId
        ? createObjectGestureState()
        : gesture
    ) as [ObjectGestureState, ObjectGestureState];

    const hovered = hoveredIdsByHandRef.current;

    if (hovered[0] === selectedId || hovered[1] === selectedId) {
      const nextHovered: [string | null, string | null] = [
        hovered[0] === selectedId ? null : hovered[0],
        hovered[1] === selectedId ? null : hovered[1],
      ];

      hoveredIdsByHandRef.current = nextHovered;
      setHoveredIdsByHand(nextHovered);
    }

    setGrabFeedback(null);
  }, [
    objectsRef,
    selectedIdRef,
    gestureStateRef,
    hoveredIdsByHandRef,
    setObjects,
    setSelectedId,
    setHoveredIdsByHand,
    setGrabFeedback,
    recordUndoSnapshot,
  ]);

  const clearSceneObjects = useCallback(() => {
    if (editBlocked()) return;

    if (objectsRef.current.length === 0) return;

    recordUndoSnapshot();
    objectsRef.current = [];
    setObjects([]);
    selectedIdRef.current = null;
    setSelectedId(null);
    hoveredIdsByHandRef.current = [null, null];
    setHoveredIdsByHand([null, null]);
    setGrabFeedback(null);
    gestureStateRef.current = [createObjectGestureState(), createObjectGestureState()];
    setInteractionMessage("Scene cleared. Create a new object to begin.");
  }, [objectsRef, selectedIdRef, hoveredIdsByHandRef, gestureStateRef, setObjects, setSelectedId, setHoveredIdsByHand, setGrabFeedback, setInteractionMessage, recordUndoSnapshot]);

  const handleModelImport = useCallback(async (event: ChangeEvent<HTMLInputElement>) => {
    if (editBlocked()) return;
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;
    try {
      setModelImportBusy(true);
      setModelImportMessage(`Importing ${file.name}...`);
      const extension = file.name.split(".").pop()?.toLowerCase();
      if (extension !== "glb" && extension !== "gltf") throw new Error("Unsupported model format. Select a .glb or .gltf file.");
      if (file.size > 100 * 1024 * 1024) throw new Error("The model exceeds the 100 MB import limit.");
      let sourceData: ArrayBuffer | string;
      if (extension === "glb") sourceData = await file.arrayBuffer();
      else {
        const text = await file.text();
        const document = JSON.parse(text) as { buffers?: Array<{ uri?: string }>; images?: Array<{ uri?: string }> };
        const externalUris = [...(document.buffers ?? []), ...(document.images ?? [])]
          .map(resource => resource.uri)
          .filter((uri): uri is string => typeof uri === "string" && !uri.startsWith("data:"));
        if (externalUris.length) throw new Error("This GLTF references separate texture or binary files. Please export it as a self-contained GLB, or use a GLTF with embedded data resources.");
        sourceData = text;
      }
      const loader = new GLTFLoader();
      const importedScene = await new Promise<THREE.Object3D>((resolve, reject) => {
        loader.parse(sourceData, "", gltf => {
          const root = gltf.scene ?? gltf.scenes[0];
          if (!root) { reject(new Error("The imported file does not contain a 3D scene.")); return; }
          resolve(root);
        }, error => reject(error instanceof Error ? error : new Error(String(error))));
      });
      const modelObject = createSpatialModelObject(file.name, importedScene, objectsRef.current.length);
      modelObject.position = findObjectAwarePlacement(
        modelObject,
        objectsRef.current,
        selectedIdRef.current
      );
      recordUndoSnapshot();
      const next = [...objectsRef.current, modelObject];
      objectsRef.current = next;
      setObjects(next);
      selectedIdRef.current = modelObject.id;
      setSelectedId(modelObject.id);
      setModelImportMessage(`${file.name} imported successfully. Largest dimension normalized to 20 cm at scale 1.`);
      setInteractionMessage(`${modelObject.name} is ready. Select it or use pinch-to-grab.`);
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : String(cause);
      setModelImportMessage(`Import failed: ${message}`);
      console.error("SpatialSketch model import:", cause);
    } finally {
      setModelImportBusy(false);
      input.value = "";
    }
  }, [objectsRef, selectedIdRef, setObjects, setSelectedId, setInteractionMessage, setModelImportBusy, setModelImportMessage, recordUndoSnapshot]);

  return {
    addSceneObject,
    addDrawingObjects,
    groupDrawingObjects,
    groupObjects,
    ungroupObjects,
    eraseDrawingSegment,

    duplicateSceneObject,
    deleteSelectedSceneObject,
    clearSceneObjects,
    handleModelImport,
    updateSceneObject,

    canUndo,
    undoSceneChange,
    canRedo,
    redoSceneChange,
    recordUndoSnapshot,
  };
}
