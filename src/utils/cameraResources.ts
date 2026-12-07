/**
 * Shared browser media-stream utilities.
 *
 * Keep camera policy (device selection, constraints, inference delegate)
 * in the calling hook/component; these helpers only manage browser resources.
 */
export async function requestCameraStream(
  constraints: MediaStreamConstraints,
): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Camera access requires localhost or HTTPS.");
  }

  return navigator.mediaDevices.getUserMedia(constraints);
}

export async function attachCameraStream(
  video: HTMLVideoElement | null,
  stream: MediaStream,
  missingElementMessage = "Video element not found.",
): Promise<HTMLVideoElement> {
  if (!video) {
    throw new Error(missingElementMessage);
  }

  video.srcObject = stream;
  await video.play();
  return video;
}

export function stopCameraStream(stream: MediaStream | null): void {
  stream?.getTracks().forEach((track) => track.stop());
}

export function detachCameraVideo(
  video: HTMLVideoElement | null,
  pause = false,
): void {
  if (!video) return;
  if (pause) video.pause();
  video.srcObject = null;
}

export function clearCameraCanvas(
  canvas: HTMLCanvasElement | null,
): void {
  if (!canvas) return;
  canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
}
