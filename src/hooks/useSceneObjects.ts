import { useCallback, type ChangeEvent, type Dispatch, type MutableRefObject, type SetStateAction } from "react";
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
  const updateSceneObject = useCallback((id: string, patch: Partial<SpatialSceneObject>) => {
    const updated = objectsRef.current.map(object => object.id === id ? { ...object, ...patch } : object);
    objectsRef.current = updated;
    setObjects(updated);
  }, [objectsRef, setObjects]);

  const addSceneObject = useCallback((type: SpatialPrimitiveType) => {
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
  ]);


  // --------------------------------------------------
  // CONVERT COMPLETED DRAWINGS INTO SCENE OBJECTS
  // --------------------------------------------------

  const addDrawingObjects = useCallback(
    (drawings: SpatialDrawing[]) => {
      if (drawings.length === 0) return;

      const existing = objectsRef.current;

      const next = [...existing];

      const created: SpatialSceneObject[] = [];

      for (const drawing of drawings) {
        const object = createSpatialDrawingObject(
          drawing.tool,
          drawing.segments,
          drawing.color
        );

        const toolLabel =
          drawing.tool.charAt(0).toUpperCase() +
          drawing.tool.slice(1);

        object.name = createUniqueName(
          `${toolLabel} Drawing`,
          next
        );

        next.push(object);
        created.push(object);
      }

      // Update the ref synchronously so the real-time
      // camera pipeline sees the new objects immediately.
      objectsRef.current = next;

      setObjects(next);

      // Select the most recently committed drawing.
      const lastDrawing =
        created[created.length - 1];

      selectedIdRef.current = lastDrawing.id;

      setSelectedId(lastDrawing.id);

      setInteractionMessage(
        `${created.length} drawing ${created.length === 1 ? "object" : "objects"
        } added to the scene. Pinch to manipulate.`
      );
    },
    [
      objectsRef,
      selectedIdRef,
      setObjects,
      setSelectedId,
      setInteractionMessage,
    ]
  );


  // --------------------------------------------------
  // GROUP MULTIPLE DRAWING OBJECTS
  // --------------------------------------------------

  const groupDrawingObjects = useCallback(
    (objectIds: string[]) => {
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

      // Convert all selected drawings into workspace coordinates.
      // This also supports grouping an existing grouped structure
      // with newly created drawing objects.
      for (const object of selectedDrawings) {
        const transformedSegments =
          transformDrawingSegmentsToWorld(object);

        transformedSegments.forEach((segment, index) => {
          if (segment.length < 2) return;

          worldSegments.push(segment);

          worldSegmentColors.push(
            object.drawingSegmentColors?.[index] ??
            object.color
          );
        });
      }

      if (worldSegments.length === 0) return;

      // Build one new object containing all selected geometry.
      const groupedObject = createSpatialDrawingObject(
        "group",
        worldSegments,
        selectedDrawings[0].color,
        worldSegmentColors
      );

      groupedObject.name = createUniqueName(
        "Structure",
        existing
      );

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
    ]
  );



  const duplicateSceneObject = useCallback(() => {
    const existing = objectsRef.current;

    const selected = existing.find(
      object => object.id === selectedIdRef.current
    );

    if (!selected) return;

    const duplicate: SpatialSceneObject = {
      ...selected,
      id: createSpatialObjectId(),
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
  ]);

  const deleteSelectedSceneObject = useCallback(() => {
    const selectedId = selectedIdRef.current;
    if (!selectedId) return;
    const next = objectsRef.current.filter(object => object.id !== selectedId);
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
  ]);

  const clearSceneObjects = useCallback(() => {
    objectsRef.current = [];
    setObjects([]);
    selectedIdRef.current = null;
    setSelectedId(null);
    hoveredIdsByHandRef.current = [null, null];
    setHoveredIdsByHand([null, null]);
    setGrabFeedback(null);
    gestureStateRef.current = [createObjectGestureState(), createObjectGestureState()];
    setInteractionMessage("Scene cleared. Create a new object to begin.");
  }, [objectsRef, selectedIdRef, hoveredIdsByHandRef, gestureStateRef, setObjects, setSelectedId, setHoveredIdsByHand, setGrabFeedback, setInteractionMessage]);

  const handleModelImport = useCallback(async (event: ChangeEvent<HTMLInputElement>) => {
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
  }, [objectsRef, selectedIdRef, setObjects, setSelectedId, setInteractionMessage, setModelImportBusy, setModelImportMessage]);

  return {
    addSceneObject,
    addDrawingObjects,
    groupDrawingObjects,
    duplicateSceneObject,
    deleteSelectedSceneObject,
    clearSceneObjects,
    handleModelImport,
    updateSceneObject,
  };
}
