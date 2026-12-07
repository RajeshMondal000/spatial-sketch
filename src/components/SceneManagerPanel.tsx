import type { ChangeEvent } from "react";
import { createObjectGestureState, type ObjectGestureState } from "../types/app.types";
import type { SpatialPoint } from "../vision/spatialMapping";
import type { SpatialPrimitiveType, SpatialSceneObject } from "../vision/spatialScene";

type SceneManagerPanelProps = {
  sceneObjects: SpatialSceneObject[];
  addSceneObject: (type: SpatialPrimitiveType) => void;
  modelFileInputRef: import("react").RefObject<HTMLInputElement | null>;
  handleModelImport: (event: ChangeEvent<HTMLInputElement>) => Promise<void>;
  modelImportBusy: boolean;
  modelImportMessage: string;
  clearSceneObjects: () => void;
  selectedSceneObject: SpatialSceneObject;
  selectedSceneObjectIdRef: import("react").RefObject<string | null>;
  setSelectedSceneObjectId: import("react").Dispatch<import("react").SetStateAction<string | null>>;
  updateSceneObject: (id: string, patch: Partial<SpatialSceneObject>) => void;
  spatialPoint: SpatialPoint | null;
  setInteractionMessage: import("react").Dispatch<import("react").SetStateAction<string>>;
  duplicateSceneObject: () => void;
  deleteSelectedSceneObject: () => void;
  interactionMessage: string;
  gestureDepthMode: "locked" | "tracked";
  setGestureDepthMode: import("react").Dispatch<import("react").SetStateAction<"locked" | "tracked">>;
  objectGestureRef: import("react").RefObject<[ObjectGestureState, ObjectGestureState]>;
  twoHandActive: boolean;
  twoHandStatus: string;
};

export function SceneManagerPanel({ sceneObjects, addSceneObject, modelFileInputRef, handleModelImport, modelImportBusy, modelImportMessage, clearSceneObjects, selectedSceneObject, selectedSceneObjectIdRef, setSelectedSceneObjectId, updateSceneObject, spatialPoint, setInteractionMessage, duplicateSceneObject, deleteSelectedSceneObject, interactionMessage, gestureDepthMode, setGestureDepthMode, objectGestureRef, twoHandActive, twoHandStatus }: SceneManagerPanelProps) {
  return (
<section
              className="scene-manager-panel"
              style={{
                padding: 14,
                marginBottom: 14,
                background: "#101827",
                border: "1px solid #293a50",
                borderRadius: 12,
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 10,
                  marginBottom: 13,
                }}
              >
                <div>
                  <span className="eyebrow">
                    STAGE 03B / OBJECT CREATION
                  </span>

                  <h3 style={{ margin: "5px 0", fontSize: 16 }}>
                    3D Scene Manager
                  </h3>

                  <p
                    style={{
                      color: "#91a1b6",
                      fontSize: 10,
                      lineHeight: 1.5,
                      margin: 0,
                    }}
                  >
                    Create and manipulate objects in your live camera space.
                  </p>
                </div>

                <span className="detection-pill active">
                  {sceneObjects.length} OBJECTS
                </span>
              </div>

              {/* Primitive creation */}
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
                  gap: 7,
                }}
              >
                {(
                  [
                    ["cube", "Cube", "⬡"],
                    ["sphere", "Sphere", "●"],
                    ["cylinder", "Cylinder", "▤"],
                    ["cone", "Cone", "△"],
                    ["torus", "Torus", "◎"],
                  ] as const
                ).map(([type, label, icon]) => (
                  <button
                    key={type}
                    type="button"
                    onClick={() => addSceneObject(type)}
                    className="secondary-button"
                    style={{
                      minWidth: 0,
                      padding: "11px 7px",
                      display: "flex",
                      flexDirection: "column",
                      alignItems: "center",
                      gap: 5,
                      fontSize: 10,
                    }}
                  >
                    <span style={{ fontSize: 19 }}>{icon}</span>
                    {label}
                  </button>
                ))}
              </div>


              {/* Local GLB / GLTF model import */}
              <input
                ref={modelFileInputRef}
                type="file"
                accept=".glb,.gltf,model/gltf-binary,model/gltf+json"
                hidden
                onChange={(event) => void handleModelImport(event)}
              />

              <button
                type="button"
                className="primary-button"
                disabled={modelImportBusy}
                onClick={() => modelFileInputRef.current?.click()}
                style={{
                  width: "100%",
                  marginTop: 12,
                  padding: 12,
                  fontSize: 11,
                  opacity: modelImportBusy ? 0.6 : 1,
                }}
              >
                {modelImportBusy
                  ? "Importing 3D model..."
                  : "＋ Import GLB / GLTF Model"}
              </button>

              <p
                role="status"
                aria-live="polite"
                style={{
                  margin: "7px 0 0",
                  color: "#91a1b6",
                  fontSize: 10,
                  lineHeight: 1.6,
                  overflowWrap: "anywhere",
                }}
              >
                {modelImportMessage}
              </p>

              <small
                style={{
                  display: "block",
                  marginTop: 5,
                  color: "#71849c",
                  fontSize: 9,
                }}
              >
                GLB recommended. Self-contained GLTF supported.
                Imported models are normalized to 20 cm at scale 1.
              </small>


              {/* Object list */}
              <div style={{ marginTop: 17 }}>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    marginBottom: 9,
                  }}
                >
                  <strong style={{ fontSize: 11 }}>
                    Scene Objects
                  </strong>

                  <button
                    type="button"
                    className="secondary-button"
                    onClick={clearSceneObjects}
                    disabled={sceneObjects.length === 0}
                    style={{ padding: "6px 9px", fontSize: 9 }}
                  >
                    Clear scene
                  </button>
                </div>

                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    maxHeight: 190,
                    overflowY: "auto",
                  }}
                >
                  {sceneObjects.map((object) => {
                    const selected =
                      object.id === selectedSceneObject?.id;

                    return (
                      <div
                        key={object.id}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 7,
                          padding: 7,
                          borderRadius: 8,
                          background: selected
                            ? "#19344b"
                            : "#151f30",
                          border: `1px solid ${selected ? "#38bdf8" : "#293a50"
                            }`,
                        }}
                      >
                        <button
                          type="button"
                          onClick={() => {
                            selectedSceneObjectIdRef.current = object.id;
                            setSelectedSceneObjectId(object.id);
                          }}
                          style={{
                            flex: 1,
                            minWidth: 0,
                            display: "flex",
                            alignItems: "center",
                            gap: 9,
                            border: 0,
                            background: "transparent",
                            color: "#e2e8f0",
                            textAlign: "left",
                            cursor: "pointer",
                            padding: 3,
                          }}
                        >
                          <span
                            style={{
                              width: 10,
                              height: 10,
                              flexShrink: 0,
                              borderRadius: 3,
                              background: object.color,
                            }}
                          />

                          <span
                            style={{
                              display: "flex",
                              flexDirection: "column",
                              gap: 3,
                              minWidth: 0,
                            }}
                          >
                            <strong style={{ fontSize: 11 }}>
                              {object.name}
                            </strong>

                            <small style={{ color: "#91a1b6", fontSize: 9 }}>
                              {object.type === "model"
                                ? `MODEL · ${object.modelFileName ?? "Imported asset"} · Z ${(object.position.z * 100).toFixed(0)} cm`
                                : `${object.type.toUpperCase()} · Z ${(object.position.z * 100).toFixed(0)} cm`}
                            </small>
                          </span>
                        </button>

                        <button
                          type="button"
                          aria-label={
                            object.visible
                              ? `Hide ${object.name}`
                              : `Show ${object.name}`
                          }
                          title={
                            object.visible ? "Hide object" : "Show object"
                          }
                          onClick={() =>
                            updateSceneObject(object.id, {
                              visible: !object.visible,
                            })
                          }
                          style={{
                            width: 30,
                            height: 30,
                            flexShrink: 0,
                            border: "1px solid #35455c",
                            borderRadius: 7,
                            background: "#0b1220",
                            color: object.visible ? "#7dd3fc" : "#64748b",
                            cursor: "pointer",
                          }}
                        >
                          {object.visible ? "◉" : "○"}
                        </button>
                      </div>
                    );
                  })}

                  {sceneObjects.length === 0 && (
                    <p
                      style={{
                        padding: 13,
                        color: "#8495ab",
                        background: "#151f30",
                        borderRadius: 8,
                        textAlign: "center",
                        fontSize: 10,
                      }}
                    >
                      Your scene is empty. Create a primitive to begin.
                    </p>
                  )}
                </div>
              </div>

              {/* Selected object properties */}
              {selectedSceneObject && (
                <div style={{ marginTop: 17 }}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                      marginBottom: 10,
                    }}
                  >
                    <strong style={{ fontSize: 12 }}>
                      Object Properties
                    </strong>

                    <span
                      style={{
                        color: "#7dd3fc",
                        fontSize: 9,
                        textTransform: "uppercase",
                      }}
                    >
                      {selectedSceneObject.type}
                    </span>
                  </div>

                  {/* Position */}
                  <div style={{ marginBottom: 13 }}>
                    <span className="eyebrow">POSITION · METRES</span>

                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
                        gap: 8,
                        marginTop: 7,
                      }}
                    >
                      {(["x", "y", "z"] as const).map((axis) => (
                        <label
                          key={axis}
                          style={{
                            display: "flex",
                            flexDirection: "column",
                            gap: 5,
                            color: "#aabbd0",
                            fontSize: 10,
                          }}
                        >
                          {axis.toUpperCase()}

                          <input
                            type="number"
                            step="0.01"
                            min={axis === "z" ? 0.05 : -3}
                            max={3}
                            value={selectedSceneObject.position[axis]}
                            onChange={(event) => {
                              const value = Number(event.target.value);

                              if (!Number.isFinite(value)) return;

                              updateSceneObject(
                                selectedSceneObject.id,
                                {
                                  position: {
                                    ...selectedSceneObject.position,
                                    [axis]: value,
                                  },
                                }
                              );
                            }}
                          />
                        </label>
                      ))}
                    </div>
                  </div>


                  {/* Dedicated camera-relative depth placement */}
                  <div
                    style={{
                      marginTop: 13,
                      padding: 12,
                      background: "#151f30",
                      border: "1px solid #293a50",
                      borderRadius: 9,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                      }}
                    >
                      <strong style={{ fontSize: 11 }}>
                        Distance from camera
                      </strong>

                      <strong
                        style={{
                          color: "#7dd3fc",
                          fontSize: 14,
                          fontVariantNumeric: "tabular-nums",
                        }}
                      >
                        {(selectedSceneObject.position.z * 100).toFixed(0)} cm
                      </strong>
                    </div>

                    <input
                      type="range"
                      min={15}
                      max={300}
                      step={1}
                      value={Math.max(
                        15,
                        Math.min(
                          300,
                          selectedSceneObject.position.z * 100
                        )
                      )}
                      onChange={(event) => {
                        const depthCm = Number(event.target.value);

                        updateSceneObject(
                          selectedSceneObject.id,
                          {
                            position: {
                              ...selectedSceneObject.position,
                              z: depthCm / 100,
                            },
                          }
                        );
                      }}
                      style={{
                        width: "100%",
                        marginTop: 13,
                        accentColor: "#0ea5e9",
                        cursor: "pointer",
                      }}
                    />

                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        color: "#71849c",
                        fontSize: 9,
                      }}
                    >
                      <span>15 cm · Near</span>
                      <span>300 cm · Far</span>
                    </div>

                    <button
                      type="button"
                      className="secondary-button"
                      disabled={!spatialPoint}
                      onClick={() => {
                        if (!spatialPoint) {
                          setInteractionMessage(
                            "Show your hand to measure its current depth."
                          );
                          return;
                        }

                        updateSceneObject(
                          selectedSceneObject.id,
                          {
                            position: {
                              ...selectedSceneObject.position,
                              z: spatialPoint.z,
                            },
                          }
                        );

                        setInteractionMessage(
                          `Object depth matched to the tracked hand: ${(spatialPoint.z * 100).toFixed(1)} cm.`
                        );
                      }}
                      style={{
                        width: "100%",
                        marginTop: 12,
                        padding: 9,
                        fontSize: 10,
                      }}
                    >
                      Match current hand depth
                    </button>

                    <p
                      style={{
                        color: "#91a1b6",
                        fontSize: 9,
                        lineHeight: 1.6,
                        margin: "9px 0 0",
                      }}
                    >
                      Z represents the object's centre distance from Camera 1.
                      The hand-depth measurement is approximate and should not
                      be treated as a direct measurement of a physical surface.
                    </p>
                  </div>


                  {/* Rotation */}
                  <div style={{ marginBottom: 13 }}>
                    <span className="eyebrow">ROTATION · DEGREES</span>

                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
                        gap: 8,
                        marginTop: 7,
                      }}
                    >
                      {(["x", "y", "z"] as const).map((axis) => (
                        <label
                          key={axis}
                          style={{
                            display: "flex",
                            flexDirection: "column",
                            gap: 5,
                            color: "#aabbd0",
                            fontSize: 10,
                          }}
                        >
                          {axis.toUpperCase()}

                          <input
                            type="number"
                            min={-360}
                            max={360}
                            step="5"
                            value={selectedSceneObject.rotation[axis]}
                            onChange={(event) => {
                              const value = Number(event.target.value);

                              if (!Number.isFinite(value)) return;

                              updateSceneObject(
                                selectedSceneObject.id,
                                {
                                  rotation: {
                                    ...selectedSceneObject.rotation,
                                    [axis]: value,
                                  },
                                }
                              );
                            }}
                          />
                        </label>
                      ))}
                    </div>
                  </div>


                  {/* Model and primitive properties */}
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns:
                        selectedSceneObject.type === "model"
                          ? "1fr"
                          : "1fr 1fr",
                      gap: 12,
                    }}
                  >
                    <label
                      style={{
                        display: "flex",
                        flexDirection: "column",
                        gap: 7,
                        fontSize: 10,
                        color: "#aabbd0",
                      }}
                    >
                      Uniform Scale

                      <input
                        type="number"
                        min="0.1"
                        max="5"
                        step="0.1"
                        value={selectedSceneObject.scale}
                        onChange={(event) => {
                          const value = Number(event.target.value);

                          if (
                            !Number.isFinite(value) ||
                            value <= 0
                          ) {
                            return;
                          }

                          updateSceneObject(
                            selectedSceneObject.id,
                            { scale: Math.min(5, value) }
                          );
                        }}
                      />

                      {selectedSceneObject.type === "model" && (
                        <small style={{ color: "#71849c", lineHeight: 1.5 }}>
                          Scale 1 represents a 20 cm maximum model dimension.
                        </small>
                      )}
                    </label>

                    {selectedSceneObject.type !== "model" && (
                      <label
                        style={{
                          display: "flex",
                          flexDirection: "column",
                          gap: 7,
                          fontSize: 10,
                          color: "#aabbd0",
                        }}
                      >
                        Object Color

                        <input
                          type="color"
                          value={selectedSceneObject.color}
                          onChange={(event) =>
                            updateSceneObject(
                              selectedSceneObject.id,
                              { color: event.target.value }
                            )
                          }
                          style={{
                            width: "100%",
                            height: 34,
                            padding: 3,
                            cursor: "pointer",
                          }}
                        />
                      </label>
                    )}
                  </div>


                  {/* Object actions */}
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "1fr 1fr",
                      gap: 8,
                      marginTop: 15,
                    }}
                  >
                    <button
                      type="button"
                      className="secondary-button"
                      onClick={duplicateSceneObject}
                    >
                      Duplicate object
                    </button>

                    <button
                      type="button"
                      className="secondary-button"
                      onClick={deleteSelectedSceneObject}
                      style={{
                        color: "#fca5a5",
                        borderColor: "#7f3434",
                      }}
                    >
                      Delete object
                    </button>
                  </div>
                </div>
              )}

              {/* Gesture interaction status */}
              <div
                style={{
                  marginTop: 13,
                  padding: 10,
                  borderRadius: 8,
                  background: "#151f30",
                  color: "#9bb0c8",
                  fontSize: 10,
                  lineHeight: 1.6,
                }}
              >
                <strong style={{ color: "#7dd3fc" }}>
                  Gesture interaction
                </strong>

                <p style={{ margin: "5px 0 0" }}>
                  {interactionMessage}
                </p>


                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 7,
                    marginTop: 9,
                  }}
                >
                  <label
                    htmlFor="gesture-depth-mode"
                    style={{
                      color: "#aabbd0",
                      fontSize: 10,
                    }}
                  >
                    Z-axis movement during dragging
                  </label>

                  <select
                    id="gesture-depth-mode"
                    value={gestureDepthMode}
                    onChange={(event) => {
                      const mode = event.target.value as "locked" | "tracked";

                      setGestureDepthMode(mode);

                      objectGestureRef.current = [
                        createObjectGestureState(),
                        createObjectGestureState(),
                      ];

                      setInteractionMessage(
                        mode === "locked"
                          ? "Depth locked. Objects move on their existing Z plane."
                          : "Hand depth enabled. Object Z follows monocular estimation."
                      );
                    }}
                    style={{
                      width: "100%",
                      padding: 9,
                      color: "#e2e8f0",
                      background: "#0b1220",
                      border: "1px solid #35455c",
                      borderRadius: 7,
                      fontSize: 10,
                    }}
                  >
                    <option value="locked">
                      Lock depth · Recommended
                    </option>

                    <option value="tracked">
                      Follow estimated hand depth
                    </option>
                  </select>

                  <small style={{ color: "#91a1b6", fontSize: 9, lineHeight: 1.6 }}>
                    Locked mode moves objects horizontally and vertically
                    while preserving their Z position. Tracked mode also
                    follows the approximate monocular hand-depth estimate.
                  </small>
                </div>


                {/* Two-hand manipulation instructions */}
                <div
                  style={{
                    marginTop: 12,
                    padding: 12,
                    background: "#13243a",
                    border: "1px solid #28506b",
                    borderRadius: 9,
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                    }}
                  >
                    <strong
                      style={{
                        fontSize: 11,
                        color: "#7dd3fc",
                      }}
                    >
                      Two-Hand Transform
                    </strong>

                    <span
                      className={`detection-pill ${twoHandActive ? "active" : ""
                        }`}
                    >
                      {twoHandActive
                        ? "ACTIVE"
                        : "READY"}
                    </span>
                  </div>

                  <p
                    style={{
                      color: "#e2e8f0",
                      fontSize: 10,
                      lineHeight: 1.6,
                      margin: "9px 0 5px",
                    }}
                  >
                    {twoHandStatus}
                  </p>

                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "1fr 1fr",
                      gap: 7,
                      marginTop: 9,
                    }}
                  >
                    {[
                      ["↻", "Rotate hand line", "Z axis"],
                      ["↔", "Tilt palms left/right", "Y axis"],
                      ["↕", "Tilt palms forward/back", "X axis"],
                      ["◎", "Move both hands", "Translate / scale"],
                    ].map(([symbol, label, description]) => (
                      <div
                        key={label}
                        style={{
                          padding: 9,
                          background: "#101827",
                          border: "1px solid #293a50",
                          borderRadius: 7,
                        }}
                      >
                        <strong
                          style={{
                            display: "block",
                            color: "#7dd3fc",
                            fontSize: 16,
                          }}
                        >
                          {symbol}
                        </strong>

                        <span
                          style={{
                            display: "block",
                            marginTop: 4,
                            fontSize: 10,
                            color: "#e2e8f0",
                          }}
                        >
                          {label}
                        </span>

                        <small
                          style={{
                            display: "block",
                            marginTop: 3,
                            fontSize: 9,
                            color: "#8498b2",
                          }}
                        >
                          {description}
                        </small>
                      </div>
                    ))}
                  </div>

                  <small
                    style={{
                      display: "block",
                      color: "#91a1b6",
                      fontSize: 9,
                      lineHeight: 1.6,
                      marginTop: 10,
                    }}
                  >
                    Select an object in the Scene Manager before starting.
                    Two-hand translation preserves its original Z depth.
                    Z rotation follows the image-plane hand angle.
                    X/Y rotations use the estimated 3D direction between both hands.
                    These estimates are less reliable than manual axis controls.
                  </small>
                </div>


              </div>

            </section>
  );
}
