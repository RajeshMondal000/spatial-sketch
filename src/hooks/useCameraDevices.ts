import { useCallback, useEffect, useState } from "react";

/**
 * Owns camera-device discovery and the user's primary/secondary selections.
 * Stream creation and MediaPipe inference remain in App until their own
 * lifecycle boundaries are extracted.
 */
export function useCameraDevices() {
  const [cameraDevices, setCameraDevices] = useState<MediaDeviceInfo[]>([]);
  const [primaryCameraId, setPrimaryCameraId] = useState("");
  const [secondaryCameraId, setSecondaryCameraId] = useState("");

  const refreshCameraDevices = useCallback(async () => {
    try {
      if (!navigator.mediaDevices?.enumerateDevices) {
        throw new Error("Browser camera discovery is unavailable.");
      }

      const devices = await navigator.mediaDevices.enumerateDevices();
      const cameras = devices.filter(
        (device) =>
          device.kind === "videoinput" &&
          device.deviceId.length > 0,
      );

      setCameraDevices(cameras);

      // Prefer the integrated laptop camera as Camera 1.
      const preferredPrimary =
        cameras.find(
          (device) =>
            /camera sensor|integrated|built-in|webcam/i.test(device.label) &&
            !/droidcam/i.test(device.label),
        ) ??
        cameras.find((device) => !/droidcam/i.test(device.label)) ??
        cameras[0];

      const selectedPrimary = cameras.some(
        (device) => device.deviceId === primaryCameraId,
      )
        ? primaryCameraId
        : preferredPrimary?.deviceId ?? "";

      setPrimaryCameraId(selectedPrimary);

      // Prefer DroidCam as Camera 2.
      const preferredSecondary =
        cameras.find(
          (device) =>
            /droidcam/i.test(device.label) &&
            device.deviceId !== selectedPrimary,
        ) ??
        cameras.find((device) => device.deviceId !== selectedPrimary);

      setSecondaryCameraId((current) => {
        const currentExists = cameras.some(
          (device) => device.deviceId === current,
        );

        if (currentExists && current !== selectedPrimary) {
          return current;
        }

        return preferredSecondary?.deviceId ?? "";
      });
    } catch (cause) {
      console.error("Camera enumeration failed:", cause);
    }
  }, [primaryCameraId]);

  useEffect(() => {
    const handleDeviceChange = () => {
      void refreshCameraDevices();
    };

    navigator.mediaDevices?.addEventListener(
      "devicechange",
      handleDeviceChange,
    );

    return () => {
      navigator.mediaDevices?.removeEventListener(
        "devicechange",
        handleDeviceChange,
      );
    };
  }, [refreshCameraDevices]);

  return {
    cameraDevices,
    primaryCameraId,
    setPrimaryCameraId,
    secondaryCameraId,
    setSecondaryCameraId,
    refreshCameraDevices,
  };
}
