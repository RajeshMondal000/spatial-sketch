
import type { SpatialSceneObject } from "../vision/spatialScene";

interface PersonLayerSettingsProps {
    selectedSceneObject: SpatialSceneObject | null;
    updateSceneObject: (
        id: string,
        patch: Partial<SpatialSceneObject>
    ) => void;
}

export function PersonLayerSettings({
    selectedSceneObject,
    updateSceneObject,
}: PersonLayerSettingsProps) {
    if (!selectedSceneObject) return null;

    const isAutomatic =
        selectedSceneObject.personLayerMode !== "manual";

    const isFront =
        selectedSceneObject.personLayer === "front";

    return (
        <div
            style={{
                marginTop: 10,
                padding: 12,
                background: "#111d30",
                border: "1px solid #35455c",
                borderRadius: 9,
            }}
        >
            <strong style={{ fontSize: 11 }}>
                Person-relative layering
            </strong>

            <p
                style={{
                    color: "#91a1b6",
                    fontSize: 9,
                    lineHeight: 1.5,
                    margin: "5px 0 10px",
                }}
            >
                Configure how the selected object is rendered
                relative to the person segmentation layer.
            </p>

            <div
                style={{
                    color: "#cbd5e1",
                    fontSize: 10,
                    marginBottom: 9,
                }}
            >
                Selected object:{" "}
                <strong>{selectedSceneObject.name}</strong>
            </div>

            <div
                style={{
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr",
                    gap: 7,
                }}
            >
                <button
                    type="button"
                    className="secondary-button"
                    onClick={() =>
                        updateSceneObject(
                            selectedSceneObject.id,
                            { personLayerMode: "auto" }
                        )
                    }
                    style={{
                        borderColor: isAutomatic
                            ? "#22c55e"
                            : "#35455c",
                        background: isAutomatic
                            ? "#173629"
                            : "#0b1220",
                    }}
                >
                    Automatic
                </button>

                <button
                    type="button"
                    className="secondary-button"
                    onClick={() =>
                        updateSceneObject(
                            selectedSceneObject.id,
                            { personLayerMode: "manual" }
                        )
                    }
                    style={{
                        borderColor: !isAutomatic
                            ? "#a78bfa"
                            : "#35455c",
                        background: !isAutomatic
                            ? "#30244a"
                            : "#0b1220",
                    }}
                >
                    Manual
                </button>
            </div>

            <div
                style={{
                    marginTop: 10,
                    padding: 9,
                    background: "#0b1220",
                    borderRadius: 7,
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    fontSize: 10,
                }}
            >
                <span style={{ color: "#91a1b6" }}>
                    Current layer
                </span>

                <strong
                    style={{
                        color: isFront
                            ? "#c4b5fd"
                            : "#7dd3fc",
                    }}
                >
                    {isFront ? "IN FRONT" : "BEHIND"}
                </strong>
            </div>

            {!isAutomatic && (
                <div
                    style={{
                        display: "grid",
                        gridTemplateColumns: "1fr 1fr",
                        gap: 7,
                        marginTop: 9,
                    }}
                >
                    <button
                        type="button"
                        className="secondary-button"
                        onClick={() =>
                            updateSceneObject(
                                selectedSceneObject.id,
                                { personLayer: "behind" }
                            )
                        }
                    >
                        Behind person
                    </button>

                    <button
                        type="button"
                        className="secondary-button"
                        onClick={() =>
                            updateSceneObject(
                                selectedSceneObject.id,
                                { personLayer: "front" }
                            )
                        }
                    >
                        In front
                    </button>
                </div>
            )}
        </div>
    );
}
