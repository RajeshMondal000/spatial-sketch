import type { Status, CameraStreamMetrics } from "../types/app.types";
import type { InferenceDelegate } from "../vision/handLandmarker";
import { Metric } from "./UtilityWindows";

type DualCameraPanelProps = {
  refreshCameraDevices: () => Promise<void>;
  status: Status;
  primaryCameraId: string;
  setPrimaryCameraId: import("react").Dispatch<import("react").SetStateAction<string>>;
  cameraDevices: MediaDeviceInfo[];
  primaryCameraLabel: string;
  primaryReportedFps: number | null;
  secondaryStatus: Status;
  secondaryCameraId: string;
  setSecondaryCameraId: import("react").Dispatch<import("react").SetStateAction<string>>;
  secondaryPreviewMirrored: boolean;
  setSecondaryPreviewMirrored: import("react").Dispatch<import("react").SetStateAction<boolean>>;
  secondaryCameraLabel: string;
  startSecondaryCamera: () => Promise<void>;
  primaryActiveDeviceId: string;
  stopSecondaryCamera: () => void;
  secondaryMetrics: CameraStreamMetrics;
  secondaryHandDetected: boolean;
  secondaryDelegate: InferenceDelegate | null;
};

export function DualCameraPanel({ refreshCameraDevices, status, primaryCameraId, setPrimaryCameraId, cameraDevices, primaryCameraLabel, primaryReportedFps, secondaryStatus, secondaryCameraId, setSecondaryCameraId, secondaryPreviewMirrored, setSecondaryPreviewMirrored, secondaryCameraLabel, startSecondaryCamera, primaryActiveDeviceId, stopSecondaryCamera, secondaryMetrics, secondaryHandDetected, secondaryDelegate }: DualCameraPanelProps) {
  return (
<section className="dual-camera-panel">
              <div className="dual-camera-heading">
                <div>
                  <span className="eyebrow">
                    STAGE 02A / DUAL CAMERA INPUT
                  </span>

                  <h3>Camera Configuration</h3>

                  <p>
                    Select your laptop webcam and Motorola DroidCam
                    stream independently.
                  </p>
                </div>

                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => void refreshCameraDevices()}
                >
                  Refresh devices
                </button>
              </div>

              <div className="camera-device-grid">

                {/* Primary camera selection */}
                <div className="camera-device-card">
                  <div className="camera-device-title">
                    <strong>Camera 1 · Primary</strong>

                    <span className={`detection-pill ${status === "running" ? "active" : ""
                      }`}>
                      {status === "running" ? "ACTIVE" : "OFFLINE"}
                    </span>
                  </div>

                  <label htmlFor="primary-camera-select">
                    Laptop camera
                  </label>

                  <select
                    id="primary-camera-select"
                    value={primaryCameraId}
                    disabled={status === "running" || status === "starting"}
                    onChange={(event) =>
                      setPrimaryCameraId(event.target.value)
                    }
                  >
                    <option value="">Choose primary camera</option>

                    {cameraDevices.map((device, index) => (
                      <option
                        key={device.deviceId}
                        value={device.deviceId}
                      >
                        {device.label || `Camera ${index + 1}`}
                      </option>
                    ))}
                  </select>

                  <small>
                    Active source: {primaryCameraLabel || "Not started"}
                  </small>

                  <small>
                    Reported FPS: {primaryReportedFps !== null
                      ? primaryReportedFps.toFixed(1)
                      : "--"}
                  </small>

                  <small>
                    Select a different camera after stopping the primary stream.
                  </small>
                </div>

                {/* Secondary camera selection */}
                <div className="camera-device-card">
                  <div className="camera-device-title">
                    <strong>Camera 2 · Secondary</strong>

                    <span className={`detection-pill ${secondaryStatus === "running" ? "active" : ""
                      }`}>
                      {secondaryStatus === "running"
                        ? "ACTIVE"
                        : secondaryStatus === "starting"
                          ? "CONNECTING"
                          : "OFFLINE"}
                    </span>
                  </div>

                  <label htmlFor="secondary-camera-select">
                    Smartphone camera
                  </label>

                  <select
                    id="secondary-camera-select"
                    value={secondaryCameraId}
                    disabled={
                      secondaryStatus === "running" ||
                      secondaryStatus === "starting"
                    }
                    onChange={(event) =>
                      setSecondaryCameraId(event.target.value)
                    }
                  >
                    <option value="">Choose secondary camera</option>

                    {cameraDevices.map((device, index) => (
                      <option
                        key={device.deviceId}
                        value={device.deviceId}
                      >
                        {device.label || `Camera ${index + 1}`}
                      </option>
                    ))}
                  </select>

                  <label className="camera-mirror-toggle">
                    <input
                      type="checkbox"
                      checked={secondaryPreviewMirrored}
                      onChange={(event) =>
                        setSecondaryPreviewMirrored(event.target.checked)
                      }
                    />

                    Mirror phone preview horizontally
                  </label>

                  <small>
                    Display correction only. Does not modify raw stereo input frames.
                  </small>

                  <small>
                    Active source: {secondaryCameraLabel || "Not started"}
                  </small>

                  <div className="camera-device-controls">
                    <button
                      type="button"
                      className="primary-button"
                      onClick={() => void startSecondaryCamera()}
                      disabled={
                        secondaryStatus === "starting" ||
                        secondaryStatus === "running" ||
                        !secondaryCameraId ||
                        secondaryCameraId === primaryCameraId ||
                        secondaryCameraId === primaryActiveDeviceId
                      }
                    >
                      {secondaryStatus === "starting"
                        ? "Connecting..."
                        : "Start phone camera"}
                    </button>

                    <button
                      type="button"
                      className="secondary-button"
                      onClick={stopSecondaryCamera}
                      disabled={secondaryStatus !== "running"}
                    >
                      Stop
                    </button>
                  </div>
                </div>
              </div>

              {/* Secondary stream diagnostics */}
              <div className="secondary-metrics-grid">
                <Metric
                  label="Phone Resolution"
                  value={
                    secondaryMetrics.width > 0
                      ? `${secondaryMetrics.width} × ${secondaryMetrics.height}`
                      : "--"
                  }
                  description="Actual video dimensions"
                />

                <Metric
                  label="Reported FPS"
                  value={
                    secondaryMetrics.reportedFps !== null
                      ? secondaryMetrics.reportedFps.toFixed(1)
                      : "--"
                  }
                  description="Camera track setting"
                />

                <Metric
                  label="Observed FPS"
                  value={secondaryMetrics.observedFps.toFixed(1)}
                  description="Browser video frame updates"
                />

                <Metric
                  label="Frame Arrival Gap"
                  value={
                    secondaryMetrics.frameArrivalGapMs !== null
                      ? `${secondaryMetrics.frameArrivalGapMs.toFixed(1)} ms`
                      : "--"
                  }
                  description="Approximate browser update-time difference"
                />
                <Metric
                  label="Secondary Hand"
                  value={secondaryHandDetected ? "Detected" : "Not detected"}
                  description="MediaPipe detection on Camera 2"
                />

                <Metric
                  label="Secondary Inference FPS"
                  value={secondaryMetrics.inferenceFps.toFixed(1)}
                  description={`MediaPipe ${secondaryDelegate ?? "Not initialized"}`}
                />
              </div>

              <div className="technical-note">
                <strong>Synchronization status</strong>

                <p>
                  Both cameras are currently streamed independently.
                  Frame arrival timing is only a browser-side diagnostic;
                  it does not represent the actual difference between
                  camera exposure timestamps. Stereo synchronization
                  and triangulation will be implemented in the next stage.
                </p>
              </div>
            </section>
  );
}
