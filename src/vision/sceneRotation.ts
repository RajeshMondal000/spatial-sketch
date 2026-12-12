import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import {
  activateSceneControl,
  getSceneControls,
  isSceneRotated,
  setSceneControls,
  type SceneControlId,
} from "../state/sceneControls";

const DEGREES_PER_IMAGE_WIDTH = 240;
const DEAD_ZONE = 0.004; // normalized image width
const MAX_JUMP = 0.08;
let capturedNow = false;
export const isSceneControlCaptured = () => capturedNow;
const CONTROL_IDS: SceneControlId[] = [
  "sc-lock",
  "sc-unlock",
  "sc-rotate",
  "sc-reset",
];

type Hand = NormalizedLandmark[] | null | undefined;

const pinchOn = [false, false];
const capturedByUi = [false, false];
let rotateAnchorX: number | null = null;

function pinchRatio(h: NormalizedLandmark[]) {
  const scale = Math.hypot(h[0].x - h[9].x, h[0].y - h[9].y) || 1e-4;
  return Math.hypot(h[4].x - h[8].x, h[4].y - h[8].y) / scale;
}

function pinchScreenPoint(h: NormalizedLandmark[], video: HTMLVideoElement) {
  const r = video.getBoundingClientRect();
  const vw = video.videoWidth || r.width;
  const vh = video.videoHeight || r.height;
  const s = Math.min(r.width / vw, r.height / vh);
  const dw = vw * s;
  const dh = vh * s;
  return {
    x: r.left + (r.width - dw) / 2 + (1 - (h[4].x + h[8].x) / 2) * dw,
    y: r.top + (r.height - dh) / 2 + ((h[4].y + h[8].y) / 2) * dh,
  };
}

function controlAt(x: number, y: number): SceneControlId | null {
  for (const id of CONTROL_IDS) {
    const rect = document.getElementById(id)?.getBoundingClientRect();
    if (rect && x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom) return id;
  }
  return null;
}

/**
 * Runs once per camera frame. Handles pinch-clicks on the Lock / Scene
 * rotation buttons and the one-hand yaw drag. Returns true when normal
 * object interaction must be paused for this frame.
 */
export function updateSceneControlsFrame(
  hands: Hand[],
  video: HTMLVideoElement | null
): boolean {
  let dragX: number | null = null;
  capturedNow = false;

  for (let i = 0; i < 2; i++) {
    const h = hands[i];
    if (!h || h.length < 21) {
      pinchOn[i] = false;
      capturedByUi[i] = false;
      continue;
    }
    const ratio = pinchRatio(h);
    const wasOn = pinchOn[i];
    pinchOn[i] = ratio < (wasOn ? 0.5 : 0.32);

    if (pinchOn[i] && !wasOn && video) {
      const p = pinchScreenPoint(h, video);
      const id = controlAt(p.x, p.y);
      if (id) {
        capturedByUi[i] = true;
        activateSceneControl(id);
      }
    }
    if (!pinchOn[i]) capturedByUi[i] = false;

    if (pinchOn[i] && !capturedByUi[i] && dragX === null) {
      dragX = (h[4].x + h[8].x) / 2;
    }
  }

  capturedNow = capturedByUi[0] || capturedByUi[1];
  const { rotateMode, yaw } = getSceneControls();

  if (rotateMode && dragX !== null) {
    if (rotateAnchorX !== null) {
      const dx = dragX - rotateAnchorX;
      // Ignore tracking jumps (e.g. a hand re-detected elsewhere).
      if (Math.abs(dx) < MAX_JUMP) {
        if (Math.abs(dx) < DEAD_ZONE) return busy(); // jitter: keep anchor, no yaw change
        setSceneControls({ yaw: yaw + (dx - Math.sign(dx) * DEAD_ZONE) * DEGREES_PER_IMAGE_WIDTH });
      }
    }
    rotateAnchorX = dragX;
  } else {
    rotateAnchorX = null;
  }

  return busy();
}

function busy() {
  const { rotateMode } = getSceneControls();
  return rotateMode || isSceneRotated() || capturedByUi[0] || capturedByUi[1];
}
