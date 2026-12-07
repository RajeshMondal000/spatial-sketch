import { buildDepthCalibration } from "../vision/depthCalibration";
import type { DepthSample } from "../vision/depthCalibration";
import { STORAGE_KEY, PALM_SPAN_STORAGE_KEY } from "../config/appConfig";

export function loadSavedCalibration() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);

    if (!saved) {
      return {
        calibration: null,
        backgroundDistance: "",
        physicalPalmSpanCm: "",
      };
    }

    const parsed = JSON.parse(saved) as {
      samples?: DepthSample[];
      backgroundDistance?: string;
    };

    const calibration = Array.isArray(parsed.samples)
      ? buildDepthCalibration(parsed.samples)
      : null;

    const savedPalmSpan = localStorage.getItem(
      PALM_SPAN_STORAGE_KEY
    );

    return {
      calibration,
      backgroundDistance:
        typeof parsed.backgroundDistance === "string"
          ? parsed.backgroundDistance
          : "",
      physicalPalmSpanCm: savedPalmSpan ?? "",
    };
  } catch (cause) {
    console.warn("Could not restore calibration:", cause);

    return {
      calibration: null,
      backgroundDistance: "",
      physicalPalmSpanCm: "",
    };
  }
}
