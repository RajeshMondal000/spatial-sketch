import { useCallback, useEffect, useRef, type Dispatch, type MutableRefObject, type SetStateAction } from "react";
import type { SpatialSceneObject } from "../vision/spatialScene";
import { getSceneControls, registerLockPicker, setSceneControls } from "../state/sceneControls";

type Options = {
  sceneObjectsRef: MutableRefObject<SpatialSceneObject[]>;
  setSceneObjects: Dispatch<SetStateAction<SpatialSceneObject[]>>;
  selectedSceneObjectId: string | null;
  setInteractionMessage: (message: string) => void;
  recordUndoSnapshot?: (key?: string) => void;
};

/** Lock mode: the next object picked (pinch or list click) is locked/unlocked. */
export function useObjectLock({
  sceneObjectsRef,
  setSceneObjects,
  selectedSceneObjectId,
  setInteractionMessage,
  recordUndoSnapshot,
}: Options) {
  const toggleLock = useCallback(
    (id: string) => {
      const target = sceneObjectsRef.current.find((o) => o.id === id);
      if (!target) return;
      const locked = !target.locked;
      recordUndoSnapshot?.();
      const groupId = target.groupId;
      const next = sceneObjectsRef.current.map((o) =>
        o.id === id || (groupId && o.groupId === groupId) ? { ...o, locked } : o
      );
      sceneObjectsRef.current = next;
      setSceneObjects(next);
      setSceneControls({ lockMode: false });
      setInteractionMessage(`${target.name} ${locked ? "locked" : "unlocked"}.`);
    },
    [sceneObjectsRef, setSceneObjects, setInteractionMessage, recordUndoSnapshot]
  );

  useEffect(() => {
    registerLockPicker(toggleLock);
    return () => registerLockPicker(null);
  }, [toggleLock]);

  // Clicking an object in the scene list while lock mode is on also picks it.
  const previousSelection = useRef(selectedSceneObjectId);
  useEffect(() => {
    if (previousSelection.current !== selectedSceneObjectId) {
      previousSelection.current = selectedSceneObjectId;
      if (selectedSceneObjectId && getSceneControls().lockMode) {
        toggleLock(selectedSceneObjectId);
      }
    }
  }, [selectedSceneObjectId, toggleLock]);
}
