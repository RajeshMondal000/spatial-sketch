import type { CSSProperties } from "react";
import { activateSceneControl, isSceneRotated, useSceneControls } from "../state/sceneControls";

const base: CSSProperties = {
  padding: "10px 16px",
  borderRadius: 10,
  fontWeight: 800,
  fontSize: 13,
  cursor: "pointer",
  border: "2px solid #47708f",
  background: "#172438",
  color: "#bae6fd",
};
const on: CSSProperties = { background: "#123d32", border: "2px solid #22c55e", color: "#bbf7d0" };

/** Lock and Scene-rotation buttons. Work with mouse click or hand pinch. */
export default function SceneControlsBar() {
  const { lockMode, rotateMode } = useSceneControls();
  return (
    <div
      style={{
        position: "fixed", bottom: 16, left: "50%", transform: "translateX(-50%)",
        zIndex: 60, display: "flex", gap: 10, alignItems: "center",
      }}
    >
      <button id="sc-lock" style={{ ...base, ...(lockMode ? on : {}) }} onClick={() => activateSceneControl("sc-lock")}>
        {lockMode ? "🔒 LOCK ON · pick object" : "🔒 Lock"}
      </button>
      <button id="sc-rotate" style={{ ...base, ...(rotateMode ? on : {}) }} onClick={() => activateSceneControl("sc-rotate")}>
        {rotateMode ? "⟳ Scene rotation ON · pinch & drag" : "⟳ Scene rotation"}
      </button>
      {isSceneRotated() && (
        <button id="sc-reset" style={base} onClick={() => activateSceneControl("sc-reset")}>
          Front view
        </button>
      )}
    </div>
  );
}
