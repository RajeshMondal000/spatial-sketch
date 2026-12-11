import type { Status, DebugData, GrabbedObjectInfo, WorkspaceMode } from "../types/app.types";
import type { SpatialSceneObject } from "../vision/spatialScene";
import type { SpatialPoint } from "../vision/spatialMapping";
import type { StereoCalibration } from "../vision/stereoReconstruction";
import SpatialAROverlay from "../vision/SpatialAROverlay";

import type { ExperimentalFeatures } from "../config/experimentalFeatures";
import type { MonocularCalibration } from "../vision/monocularCalibration";

import type {
  SpatialDrawingRuntime,
  SpatialDrawingTool,
  DrawingPointer,
  HandRing,
} from "../vision/spatialDrawing";

import DrawingControlsOverlay
  from "./DrawingControlsOverlay";

type PrimaryCameraWorkspaceProps = {
  cameraImageWidth: number;
  cameraAspectRatio: number;
  status: Status;
  debug: DebugData;
  grabbedObjectInfo: GrabbedObjectInfo | null;
  hoveredSceneObjects: (SpatialSceneObject | null)[];
  startCamera: () => Promise<void>;
  stopCamera: () => void;
  settingsOpen: boolean;
  setSettingsOpen: import("react").Dispatch<import("react").SetStateAction<boolean>>;
  videoRef: import("react").RefObject<HTMLVideoElement | null>;
  depthFrameRef: import("react").MutableRefObject<
    import("../vision/depthEstimation").DepthFrame | null
  >;

  personDepthRef: import("react").MutableRefObject<
    import("../vision/depthEstimation").PersonDepthEstimate | null
  >;
  landmarkCanvasRef: import("react").RefObject<HTMLCanvasElement | null>;
  activeSpatialPoint: SpatialPoint | null;
  calibratedFocalLengthPx: number | null;
  stereoCalibration: StereoCalibration | null;
  sceneObjects: SpatialSceneObject[];
  drawingRuntimeRef: import("react").MutableRefObject<SpatialDrawingRuntime>;
  drawingMode: boolean;
  groupMode: boolean;
  groupSelection: string[];
  guidedSnap: boolean;
  drawingTool: SpatialDrawingTool | null;
  drawingPaletteOpen: boolean;
  drawingActive: boolean;
  drawingPointer: DrawingPointer;
  handRings: HandRing[];
  selectedSceneObject: SpatialSceneObject;
  hoveredObjectIds: string[];
  experimentalFeatures: ExperimentalFeatures;

  monocularCalibration: MonocularCalibration | null;
  primaryActiveDeviceId: string;
  error: string;
  workspaceMode: WorkspaceMode;
  setWorkspaceMode: (mode: WorkspaceMode) => void;
  handSkeletonsRef: import("react").MutableRefObject<Array<SpatialPoint[] | null>>;
};

export function PrimaryCameraWorkspace({ cameraImageWidth, cameraAspectRatio, status, debug, grabbedObjectInfo, hoveredSceneObjects, startCamera, stopCamera, settingsOpen, setSettingsOpen, videoRef, depthFrameRef, personDepthRef, landmarkCanvasRef, activeSpatialPoint, calibratedFocalLengthPx, stereoCalibration, sceneObjects, selectedSceneObject, hoveredObjectIds, experimentalFeatures, monocularCalibration, primaryActiveDeviceId, drawingRuntimeRef, guidedSnap,
  drawingTool,
  drawingPaletteOpen,
  drawingActive,
  drawingPointer, handRings, drawingMode, groupMode, groupSelection, error, workspaceMode, setWorkspaceMode, handSkeletonsRef }: PrimaryCameraWorkspaceProps) {
  const isVirtual = workspaceMode === "virtual";

  const monocularCalibrationMatches =
    monocularCalibration !== null &&
    (
      !monocularCalibration.cameraDeviceId ||
      !primaryActiveDeviceId ||
      monocularCalibration.cameraDeviceId === primaryActiveDeviceId
    ) &&
    Math.abs(
      monocularCalibration.imageWidth /
      monocularCalibration.imageHeight -
      cameraAspectRatio
    ) < 0.015;

  const activeCameraMatrix =
    stereoCalibration
      ? stereoCalibration.camera1.matrix
      : monocularCalibrationMatches
        ? monocularCalibration.cameraMatrix
        : null;


  const activeCameraDistortion =
    stereoCalibration
      ? stereoCalibration.camera1.distortion
      : monocularCalibrationMatches
        ? monocularCalibration.distortionCoefficients
        : null;


  const activeCalibrationWidth =
    stereoCalibration?.imageWidth ??
    (monocularCalibrationMatches
      ? monocularCalibration.imageWidth
      : cameraImageWidth);

  const activeCalibrationHeight =
    stereoCalibration?.imageHeight ??
    (monocularCalibrationMatches
      ? monocularCalibration.imageHeight
      : Math.round(cameraImageWidth / cameraAspectRatio));

  const activeFocalLengthPx =
    stereoCalibration
      ? calibratedFocalLengthPx
      : monocularCalibrationMatches
        ? monocularCalibration.focalLengthPx.fx
        : calibratedFocalLengthPx;


  return (
    <section
      className="camera-panel primary-camera-panel"
      style={{
        position: "absolute",
        inset: 0,
        display: "flex",
        flexDirection: "column",
        minWidth: 0,
        minHeight: 0,
        padding: 0,
        border: 0,
        borderRadius: 0,
        background: "#03070d",
        overflow: "hidden",
      }}
    >
      <div
        onClick={(event) => event.stopPropagation()}
        style={{
          position: "absolute",
          top: 14,
          left: 16,
          right: 16,
          zIndex: 5,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          pointerEvents: "none",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 10,
            padding: "8px 11px",
            borderRadius: 10,
            background: "rgba(5, 12, 22, 0.72)",
            border: "1px solid rgba(100, 130, 160, 0.24)",
            backdropFilter: "blur(10px)",
          }}
        >
          <span className="eyebrow">CAM 01</span>
          <strong style={{ fontSize: 12 }}>Laptop camera</strong>
          <span style={{ color: "#8ea2bb", fontSize: 10 }}>
            {cameraImageWidth} × {Math.round(cameraImageWidth / cameraAspectRatio)}
          </span>
        </div>

        <div
          style={{ display: "flex", alignItems: "center", gap: 8, pointerEvents: "auto" }}
        >
          <span className={`detection-pill ${status === "running" ? "active" : ""}`}>
            {status === "running" ? (debug.detected ? "HAND DETECTED" : "TRACKING") : status === "starting" ? "CONNECTING" : status === "error" ? "ERROR" : "OFFLINE"}
          </span>

          {!grabbedObjectInfo &&
            hoveredSceneObjects.map((object, index) =>
              object ? (
                <div
                  key={`hand-range-${index}`}
                  role="status"
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 7,
                    padding: "9px 12px",
                    borderRadius: 9,
                    background: "rgba(54, 83, 20, 0.94)",
                    border: "1px solid #a3e635",
                    color: "#d9f99d",
                    fontSize: 10,
                    fontWeight: 850,
                    whiteSpace: "nowrap",
                  }}
                >
                  <span
                    style={{
                      width: 8,
                      height: 8,
                      borderRadius: "50%",
                      background: "#a3e635",
                    }}
                  />
                  HAND {index + 1} · IN RANGE · {object.name}
                </div>
              ) : null
            )}


          {grabbedObjectInfo && (
            <div
              role="status"
              aria-live="polite"
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 8,
                padding: "9px 13px",
                borderRadius: 9,
                background: "rgba(20, 83, 45, 0.92)",
                border: "1px solid #22c55e",
                color: "#bbf7d0",
                fontSize: 11,
                fontWeight: 800,
                boxShadow: "0 0 18px rgba(34,197,94,0.18)",
                maxWidth: 260,
              }}
            >
              <span
                style={{
                  width: 8,
                  height: 8,
                  borderRadius: "50%",
                  background: "#4ade80",
                  boxShadow: "0 0 10px #4ade80",
                  flexShrink: 0,
                }}
              />

              <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                GRABBED · {grabbedObjectInfo.objectName}
              </span>

              <span style={{ fontSize: 9, whiteSpace: "nowrap" }}>
                {grabbedObjectInfo.mode === "two-hand"
                  ? "2 HANDS"
                  : "1 HAND"}
              </span>
            </div>
          )}

          {/* Workspace mode: the camera keeps running in both; Virtual only hides the image. */}
          <button
            type="button"
            className="secondary-button"
            aria-pressed={isVirtual}
            title="Switch between the webcam view and a virtual room"
            onClick={(event) => {
              event.stopPropagation();
              setWorkspaceMode(isVirtual ? "camera" : "virtual");
            }}
            style={{ padding: "9px 13px" }}
          >
            {isVirtual ? "Camera Mode" : "Virtual Space"}
          </button>
          <button
            type="button"
            className="primary-button"
            onClick={(event) => {
              event.stopPropagation();
              void startCamera();
            }}
            disabled={status === "starting" || status === "running"}
            style={{ padding: "9px 13px" }}
          >
            {status === "starting" ? "Connecting..." : "Start camera"}
          </button>
          <button
            type="button"
            className="secondary-button"
            onClick={(event) => {
              event.stopPropagation();
              stopCamera();
            }}
            disabled={status !== "running" && status !== "starting"}
            style={{ padding: "9px 13px" }}
          >
            Stop
          </button>
        </div>
      </div>

      <div
        className={`camera-stage${isVirtual ? " virtual-mode" : ""}`}
        onClick={() => {
          if (settingsOpen) setSettingsOpen(false);
        }}
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          minHeight: 0,
          aspectRatio: "auto",
          border: 0,
          borderRadius: 0,
          background: isVirtual
            ? "radial-gradient(ellipse at 50% 35%, #12233d 0%, #070d18 70%)"
            : "#03070d",
          overflow: "hidden",
        }}
      >

        {/* Layer 1: Original camera image */}
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          className="camera-video"
          style={{
            position: "absolute",
            inset: 0,
            display: "block",
            width: "100%",
            height: "100%",
            objectFit: "contain",
            // Virtual Space: still playing (MediaPipe needs frames), just not shown.
            opacity: isVirtual ? 0 : 1,
            visibility: "visible",
            zIndex: 0,
            background: "transparent",
            backfaceVisibility: "hidden",
          }}
        />

        {/* Layer 2: Transparent hand landmark overlay */}
        <canvas
          ref={landmarkCanvasRef}
          className="landmark-canvas"
          style={{
            position: "absolute",
            inset: 0,
            display: "block",
            width: "100%",
            height: "100%",
            objectFit: "contain",
            background: "transparent",
            // The 3D skeleton replaces the 2D landmark overlay in Virtual Space.
            opacity: isVirtual ? 0 : 1,
            zIndex: 3,
            pointerEvents: "none",
          }}
        />


        {/* Layer 3: Live camera-registered 3D scene */}

        <SpatialAROverlay
          videoRef={videoRef}
          drawingRuntimeRef={drawingRuntimeRef}
          experimentalFeatures={experimentalFeatures}
          depthFrameRef={depthFrameRef}
          personDepthRef={personDepthRef}
          point={activeSpatialPoint}
          enabled={status === "running"}
          imageWidth={cameraImageWidth}
          imageHeight={Math.max(
            1,
            Math.round(cameraImageWidth / cameraAspectRatio)
          )}
          focalLengthPx={activeFocalLengthPx}
          cameraMatrix={activeCameraMatrix}
          cameraDistortion={activeCameraDistortion}
          calibrationImageWidth={activeCalibrationWidth}
          calibrationImageHeight={activeCalibrationHeight}
          objects={sceneObjects}
          selectedObjectId={selectedSceneObject?.id ?? null}
          hoveredObjectIds={sceneObjects
            // Highlight picked objects and every member of a hovered group.
            .filter(o => groupSelection.includes(o.id) ||
              hoveredObjectIds.includes(o.id) ||
              (o.groupId && sceneObjects.some(other => other.groupId === o.groupId &&
                (hoveredObjectIds.includes(other.id) ||
                  other.id === grabbedObjectInfo?.objectId))))
            .map(o => o.id)}
          grabbedObjectId={grabbedObjectInfo?.objectId ?? null}
          workspaceMode={workspaceMode}
          handSkeletonsRef={handSkeletonsRef}
        />

        {/* Gesture-controlled 3D drawing toolbar */}

        <DrawingControlsOverlay
          cameraActive={status === "running"}
          drawingMode={drawingMode}
          groupMode={groupMode}
          groupCount={groupSelection.length}
          guidedSnap={guidedSnap}
          selectedTool={drawingTool}
          paletteOpen={drawingPaletteOpen}
          isDrawing={drawingActive}
          pointer={drawingPointer}
          handRings={handRings}
        />

        {status !== "running" && (
          <div className="camera-placeholder" style={{ background: "#050a12" }}>
            <div className="camera-placeholder-icon">◎</div>
            <strong>
              {status === "starting" ? "Initializing laptop camera..." : "Camera is offline"}
            </strong>
            <span>
              {status === "idle" ? "Select your laptop camera in Settings, then start tracking." : error}
            </span>
            {status === "idle" && (
              <button
                type="button"
                className="primary-button"
                onClick={(event) => {
                  event.stopPropagation();
                  void startCamera();
                }}
              >
                Start camera
              </button>
            )}
          </div>
        )}
      </div>
      {status === "error" && (
        <p className="error-message" style={{ position: "absolute", left: 18, bottom: 10, zIndex: 6 }}>
          {error}
        </p>
      )}
    </section>
  );
}
