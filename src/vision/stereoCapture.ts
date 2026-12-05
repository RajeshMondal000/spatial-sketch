
interface WritableFile {
    write(data: Blob | string): Promise<void>;
    close(): Promise<void>;
}

interface StereoFileHandle {
    createWritable(): Promise<WritableFile>;
}

interface StereoDirectoryHandle {
    readonly name: string;

    getFileHandle(
        name: string,
        options?: { create?: boolean }
    ): Promise<StereoFileHandle>;
}

interface DirectoryPickerWindow extends Window {
    showDirectoryPicker?: (options?: {
        mode?: "readwrite";
    }) => Promise<StereoDirectoryHandle>;
}

export interface StereoCaptureFolder {
    directory: StereoDirectoryHandle;
    name: string;
}

export interface StereoCaptureConfig {
    innerCornersColumns: number;
    innerCornersRows: number;
    squareSizeMm: number;
    nominalBaselineMm: number;
}

function assertVideoReady(
    video: HTMLVideoElement,
    label: string
) {
    if (
        video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
        video.videoWidth <= 0 ||
        video.videoHeight <= 0
    ) {
        throw new Error(`${label} is not providing valid video frames.`);
    }
}

function videoToCanvas(video: HTMLVideoElement): HTMLCanvasElement {
    const canvas = document.createElement("canvas");

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    if (!context) {
        throw new Error("Unable to create capture canvas.");
    }

    // Draw raw video pixels.
    // CSS mirroring is NOT applied by drawImage().
    context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    return canvas;
}

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob> {
    return new Promise((resolve, reject) => {
        canvas.toBlob(
            (blob) => {
                if (!blob) {
                    reject(new Error("Could not encode camera frame."));
                    return;
                }

                resolve(blob);
            },
            "image/png"
        );
    });
}

async function writeFile(
    directory: StereoDirectoryHandle,
    name: string,
    content: Blob | string
) {
    const file = await directory.getFileHandle(name, {
        create: true,
    });

    const writable = await file.createWritable();

    try {
        await writable.write(content);
        await writable.close();
    } catch (error) {
        throw new Error(`Failed writing ${name}.`, { cause: error });
    }
}

export async function chooseStereoCaptureFolder(): Promise<StereoCaptureFolder> {
    const pickerWindow =
        window as DirectoryPickerWindow;

    if (!pickerWindow.showDirectoryPicker) {
        throw new Error(
            "Folder selection is not supported. Use Chrome or Edge on localhost."
        );
    }

    const directory = await pickerWindow.showDirectoryPicker({
        mode: "readwrite",
    });

    return {
        directory,
        name: directory.name,
    };
}

export async function captureStereoPairFiles(
    primaryVideo: HTMLVideoElement,
    secondaryVideo: HTMLVideoElement,
    folder: StereoCaptureFolder,
    pairIndex: number,
    config: StereoCaptureConfig
) {
    assertVideoReady(primaryVideo, "Laptop camera");
    assertVideoReady(secondaryVideo, "Phone camera");

    const startTimeMs = performance.now();

    // Capture both decoded frames synchronously before
    // awaiting image encoding or file writing.
    const primaryCanvas = videoToCanvas(primaryVideo);
    const primaryCaptureTimeMs = performance.now();

    const secondaryCanvas = videoToCanvas(secondaryVideo);
    const secondaryCaptureTimeMs = performance.now();

    const [primaryBlob, secondaryBlob] = await Promise.all([
        canvasToBlob(primaryCanvas),
        canvasToBlob(secondaryCanvas),
    ]);

    const id = String(pairIndex).padStart(4, "0");

    const primaryFilename = `pair_${id}_cam1.png`;
    const secondaryFilename = `pair_${id}_cam2.png`;

    const metadataFilename = `pair_${id}.json`;

    await Promise.all([
        writeFile(
            folder.directory,
            primaryFilename,
            primaryBlob
        ),
        writeFile(
            folder.directory,
            secondaryFilename,
            secondaryBlob
        ),
    ]);

    const primaryTrack =
        (primaryVideo.srcObject as MediaStream | null)
            ?.getVideoTracks()[0];

    const secondaryTrack =
        (secondaryVideo.srcObject as MediaStream | null)
            ?.getVideoTracks()[0];

    const metadata = {
        pairIndex,

        captureStartedAtMs: startTimeMs,
        primaryCapturedAtMs: primaryCaptureTimeMs,
        secondaryCapturedAtMs: secondaryCaptureTimeMs,

        primaryVideoTime: primaryVideo.currentTime,
        secondaryVideoTime: secondaryVideo.currentTime,

        primaryImage: {
            filename: primaryFilename,
            width: primaryCanvas.width,
            height: primaryCanvas.height,
            cameraLabel: primaryTrack?.label ?? "Camera 1",
        },

        secondaryImage: {
            filename: secondaryFilename,
            width: secondaryCanvas.width,
            height: secondaryCanvas.height,
            cameraLabel: secondaryTrack?.label ?? "Camera 2",
        },

        calibration: config,

        note:
            "Raw camera pixels captured without CSS preview mirroring. Keep the checkerboard stationary while capturing each pair.",
    };

    await writeFile(
        folder.directory,
        metadataFilename,
        new Blob(
            [JSON.stringify(metadata, null, 2)],
            { type: "application/json" }
        )
    );

    // Store the configuration alongside the calibration dataset.
    await writeFile(
        folder.directory,
        "stereo_config.json",
        new Blob(
            [JSON.stringify({
                ...config,
                camera1: "Laptop webcam",
                camera2: "Moto G62 DroidCam",
                coordinateConvention:
                    "Raw unmirrored camera image coordinates",
            }, null, 2)],
            { type: "application/json" }
        )
    );

    return {
        pairIndex,
        primaryFilename,
        secondaryFilename,
    };
}
