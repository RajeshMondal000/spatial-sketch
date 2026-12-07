import type { ChangeEvent } from "react";
import type { StereoCalibration } from "../vision/stereoReconstruction";
import type { OneEuroFilter3D, SpatialPoint } from "../vision/spatialMapping";
import type { StereoRuntimeDiagnostics } from "../types/app.types";
import { Metric } from "./UtilityWindows";

type StereoRuntimePanelProps = {
  stereoCalibration: StereoCalibration | null;
  stereoCalibrationFileInputRef: import("react").RefObject<HTMLInputElement | null>;
  handleStereoCalibrationFile: (event: ChangeEvent<HTMLInputElement>) => Promise<void>;
  stereoCalibrationFileName: string;
  stereoCalibrationError: string;
  spatialInputMode: "monocular" | "stereo";
  setSpatialInputMode: import("react").Dispatch<import("react").SetStateAction<"monocular" | "stereo">>;
  stereoFilterRef: import("react").RefObject<OneEuroFilter3D>;
  spatialFilterRef: import("react").RefObject<OneEuroFilter3D>;
  lastStereoPairKeyRef: import("react").RefObject<string>;
  setStereoSpatialPoint: import("react").Dispatch<import("react").SetStateAction<SpatialPoint | null>>;
  stereoSpatialPoint: SpatialPoint | null;
  stereoDiagnostics: StereoRuntimeDiagnostics;
};

export function StereoRuntimePanel({ stereoCalibration, stereoCalibrationFileInputRef, handleStereoCalibrationFile, stereoCalibrationFileName, stereoCalibrationError, spatialInputMode, setSpatialInputMode, stereoFilterRef, spatialFilterRef, lastStereoPairKeyRef, setStereoSpatialPoint, stereoSpatialPoint, stereoDiagnostics }: StereoRuntimePanelProps) {
  return (
<section className="stereo-runtime-panel">

              <div className="stereo-runtime-heading">
                <div>
                  <span className="eyebrow">
                    STAGE 02D / STEREO RECONSTRUCTION
                  </span>

                  <h3>3D Spatial Input</h3>

                  <p>
                    Choose between your existing monocular tracking
                    and calibrated dual-camera reconstruction.
                  </p>
                </div>

                <span className={`detection-pill ${stereoCalibration ? "active" : ""
                  }`}>
                  {stereoCalibration ? "CALIBRATED" : "NOT LOADED"}
                </span>
              </div>

              {/* Calibration JSON loader */}
              <input
                ref={stereoCalibrationFileInputRef}
                type="file"
                accept=".json,application/json"
                hidden
                onChange={(event) =>
                  void handleStereoCalibrationFile(event)
                }
              />

              <div className="stereo-calibration-file">
                <div>
                  <strong>Stereo Calibration</strong>

                  <small>
                    {stereoCalibrationFileName ||
                      "No calibration file selected"}
                  </small>
                </div>

                <button
                  type="button"
                  className="secondary-button"
                  onClick={() =>
                    stereoCalibrationFileInputRef.current?.click()
                  }
                >
                  {stereoCalibration
                    ? "Replace JSON"
                    : "Load Calibration JSON"}
                </button>
              </div>

              {stereoCalibrationError && (
                <p className="error-message">
                  {stereoCalibrationError}
                </p>
              )}

              {/* Loaded calibration information */}
              {stereoCalibration && (
                <div className="stereo-calibration-summary">
                  <Metric
                    label="Stereo Baseline"
                    value={`${stereoCalibration.baselineMm.toFixed(2)} mm`}
                    description="Camera separation"
                  />

                  <Metric
                    label="Stereo RMS"
                    value={`${stereoCalibration.stereoRmsPx.toFixed(3)} px`}
                    description="Calibration reprojection error"
                  />

                  <Metric
                    label="Camera 2 Transform"
                    value={stereoCalibration.camera2ImageTransform}
                    description="Raw image orientation"
                  />

                  <Metric
                    label="Resolution"
                    value={`${stereoCalibration.imageWidth} × ${stereoCalibration.imageHeight}`}
                    description="Calibration reference"
                  />
                </div>
              )}

              {/* Tracking source selection */}
              <div className="stereo-mode-control">

                <label htmlFor="spatial-input-mode">
                  Active 3D Tracking Source
                </label>

                <select
                  id="spatial-input-mode"
                  value={spatialInputMode}
                  onChange={(event) => {
                    const mode =
                      event.target.value as "monocular" | "stereo";

                    setSpatialInputMode(mode);

                    stereoFilterRef.current.reset();
                    spatialFilterRef.current.reset();

                    lastStereoPairKeyRef.current = "";

                    setStereoSpatialPoint(null);
                  }}
                >
                  <option value="monocular">
                    Single Camera · Laptop
                  </option>

                  <option value="stereo" disabled>
                    Dual Camera · Reserved for a later stage
                  </option>
                </select>

                <small>
                  {spatialInputMode === "monocular"
                    ? "Using the existing monocular depth reconstruction."
                    : "Using calibrated stereo triangulation."}
                </small>

              </div>

              {/* Live reconstruction status */}
              <div className="stereo-live-status">

                <div className="stereo-live-status-heading">
                  <strong>Stereo Diagnostics</strong>

                  <span className={`detection-pill ${stereoSpatialPoint ? "active" : ""
                    }`}>
                    {stereoSpatialPoint
                      ? "3D POINT VALID"
                      : "WAITING"}
                  </span>
                </div>

                <p className="stereo-status-message">
                  {stereoDiagnostics.status}
                </p>

                <div className="stereo-calibration-summary">

                  <Metric
                    label="Frame Pair Skew"
                    value={
                      stereoDiagnostics.pairSkewMs === null
                        ? "--"
                        : `${stereoDiagnostics.pairSkewMs.toFixed(1)} ms`
                    }
                    description="Processing timestamp difference"
                  />

                  <Metric
                    label="Ray Separation"
                    value={
                      stereoDiagnostics.rayGapMm === null
                        ? "--"
                        : `${stereoDiagnostics.rayGapMm.toFixed(1)} mm`
                    }
                    description="Closest ray-point distance"
                  />

                  <Metric
                    label="Reprojection Error"
                    value={
                      stereoDiagnostics.reprojectionErrorPx === null
                        ? "--"
                        : `${stereoDiagnostics.reprojectionErrorPx.toFixed(2)} px`
                    }
                    description="Current reconstruction error"
                  />

                  <Metric
                    label="Stereo Depth"
                    value={
                      stereoDiagnostics.depthCm === null
                        ? "--"
                        : `${stereoDiagnostics.depthCm.toFixed(1)} cm`
                    }
                    description="Camera-relative depth"
                  />

                </div>
              </div>

              <div className="technical-note">
                <strong>Tracking information</strong>

                <p>
                  Stereo mode requires both cameras to detect the same
                  hand. Frame pairing uses browser processing timestamps,
                  not hardware-synchronized camera exposure timestamps.
                  Begin testing with slow hand movements.
                </p>
              </div>

            </section>
  );
}
