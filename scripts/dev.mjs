
import { spawn } from "node:child_process";
import { resolve } from "node:path";

const pythonCommand =
    process.platform === "win32" ? "python" : "python3";

const calibrationServer = spawn(
    pythonCommand,
    [resolve("tools/monocular_calibration_server.py")],
    {
        stdio: "inherit",
        windowsHide: true,
    }
);

calibrationServer.on("error", (error) => {
    console.error(
        "[SpatialSketch] Python calibration service could not start:",
        error.message
    );
    console.error(
        "Make sure Python, OpenCV and NumPy are installed."
    );
});

const vite = spawn(
    process.execPath,
    [resolve("node_modules/vite/bin/vite.js")],
    {
        stdio: "inherit",
    }
);

vite.on("error", (error) => {
    console.error("Vite failed to start:", error.message);
    calibrationServer.kill();
    process.exitCode = 1;
});

function shutdown() {
    calibrationServer.kill();
    vite.kill();
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
