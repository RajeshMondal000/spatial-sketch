import { useSyncExternalStore } from "react";

// Tiny shared store for the lock / scene-rotation controls so existing
// components do not need new props.
export type SceneControlsState = {
  lockMode: boolean;
  rotateMode: boolean;
  /** Scene yaw in degrees (unbounded). 0 = front view. */
  yaw: number;
};

let state: SceneControlsState = { lockMode: false, rotateMode: false, yaw: 0 };
let effectiveYaw = 0;
const subscribers = new Set<() => void>();

export const getSceneControls = () => state;

/** The smoothed yaw currently used by the renderer and all spatial transforms. */
export const getEffectiveSceneYaw = () => effectiveYaw;

/** Update the render yaw without notifying React subscribers every animation frame. */
export function setEffectiveSceneYaw(yaw: number) {
  if (Number.isFinite(yaw)) effectiveYaw = yaw;
}

export function setSceneControls(patch: Partial<SceneControlsState>) {
  state = { ...state, ...patch };
  subscribers.forEach((notify) => notify());
}

export function useSceneControls() {
  return useSyncExternalStore(
    (notify) => {
      subscribers.add(notify);
      return () => subscribers.delete(notify);
    },
    getSceneControls
  );
}

/** True when the scene is turned away from the front view. */
export function isSceneRotated() {
  const n = ((state.yaw % 360) + 360) % 360;
  return Math.min(n, 360 - n) > 2;
}

export type SceneControlId =
  | "sc-lock"
  | "sc-rotate"
  | "sc-reset"
  | "sc-unlock";

export function activateSceneControl(id: SceneControlId) {
  if (id === "sc-lock") {
    setSceneControls({
      lockMode: !state.lockMode,
      rotateMode: false,
    });
  } else if (id === "sc-rotate") {
    setSceneControls({
      rotateMode: !state.rotateMode,
      lockMode: false,
    });
  } else if (id === "sc-unlock") {
    unlockAllHandler?.();
    setSceneControls({ lockMode: false });
  } else {
    setSceneControls({
      yaw: Math.round(state.yaw / 360) * 360,
    });
  }
}

// Lock picking: the App-level hook registers the handler, gestures call it.
let lockPicker: ((id: string) => void) | null = null;
export const registerLockPicker = (fn: ((id: string) => void) | null) => {
  lockPicker = fn;
};

let unlockAllHandler: (() => void) | null = null;

export const registerUnlockAll = (
  handler: (() => void) | null
) => {
  unlockAllHandler = handler;
};
export const pickForLock = (id: string) => lockPicker?.(id);
