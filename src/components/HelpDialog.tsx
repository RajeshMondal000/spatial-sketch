import { useRef } from "react";

const SECTIONS: [string, string[]][] = [
  ["Two-hand movements (select an object first)", [
    "↻ Rotate the line between your hands: Z-axis rotation",
    "↔ Tilt palms left or right: Y-axis rotation",
    "↕ Tilt palms forward or back: X-axis rotation",
    "◎ Move both hands: move and scale",
    "Two-hand movement keeps the object's depth. X and Y rotation are less precise than the manual axis controls.",
  ]],
  ["Depth (Z-axis) while dragging", [
    "Follow hand depth (default): move your hand nearer or farther to move the object in Z.",
    "Grab works only when your hand is near the object's depth. This needs Palm Calibration.",
    "Lock depth: objects move left, right, up and down only.",
    "Change this under Scene Objects & Movement.",
  ]],
  ["Palm calibration", [
    "Open Settings → Single-Camera Calibration.",
    "Enter the measured palm span, then capture Far, Middle and Near distances.",
    "For every distance, show both palms together. A five-second countdown gives you time to position your hands before capture.",
    "Keep both palms facing the camera and steady until the capture progress finishes. Each hand receives its own depth model.",
  ]],
  ["Drawing mode", [
    "Pinch MODE to enter or leave drawing mode.",
    "Pinch TOOLS, then pinch a drawing tool or a ready-made mesh.",
    "GUIDED SNAP joins stroke ends to nearby drawings.",
    "Pinch UNDO or REDO to step through changes.",
  ]],
  ["Grouping and view", [
    "GROUP: pinch objects, then MERGE. UNGROUP: pinch a group to split it.",
    "LOCK: turn it on, then pick an object.",
    "ROTATE: pinch and drag to rotate the scene. FRONT VIEW resets it.",
  ]],
];

export default function HelpDialog() {
  const ref = useRef<HTMLDialogElement>(null);
  return (
    <>
      <button type="button" className="secondary-button" onClick={() => ref.current?.showModal()}
        style={{ padding: "8px 10px", fontSize: 11, whiteSpace: "nowrap" }}>
        Help
      </button>
      <dialog ref={ref} className="help-dialog" aria-label="How to use SpatialSketch"
        onClick={(e) => { e.stopPropagation(); if (e.target === ref.current) ref.current?.close(); }}>
        <div className="help-dialog-body">
          <h2>How to use SpatialSketch</h2>
          {SECTIONS.map(([title, items]) => (
            <section key={title}>
              <h3>{title}</h3>
              <ul>{items.map((item) => <li key={item}>{item}</li>)}</ul>
            </section>
          ))}
          <button type="button" className="primary-button" onClick={() => ref.current?.close()}>Close</button>
        </div>
      </dialog>
    </>
  );
}
