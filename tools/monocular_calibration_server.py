
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import threading

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_SCRIPT = ROOT / "tools" / "monocular_calibrate.py"
OUTPUT_FILE = ROOT / "camera_intrinsics.json"

HOST = "127.0.0.1"
PORT = 8765
MAX_REQUEST_BYTES = 80 * 1024 * 1024

calibration_lock = threading.Lock()


class CalibrationHandler(BaseHTTPRequestHandler):

    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        print("[Calibration Service]", format % args)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {
                "ok": True,
                "service": "SpatialSketch Monocular Calibration",
                "opencv_runner": CALIBRATION_SCRIPT.exists(),
            })
            return

        self.send_json(404, {"error": "Endpoint not found"})

    def do_POST(self):
        if self.path != "/calibrate":
            self.send_json(404, {"error": "Endpoint not found"})
            return

        if not calibration_lock.acquire(blocking=False):
            self.send_json(409, {
                "error": "Another calibration is already running."
            })
            return

        try:
            self.run_calibration()
        except Exception as error:
            self.send_json(500, {
                "ok": False,
                "error": str(error),
            })
        finally:
            calibration_lock.release()

    def run_calibration(self):
        length = int(self.headers.get("Content-Length", 0))

        if length <= 0 or length > MAX_REQUEST_BYTES:
            self.send_json(413, {
                "error": "Invalid calibration upload size."
            })
            return

        payload = json.loads(self.rfile.read(length))

        images = payload.get("images", [])
        columns = int(payload.get("columns", 9))
        rows = int(payload.get("rows", 6))
        square_mm = float(payload.get("squareSizeMm", 22))

        if not 20 <= len(images) <= 30:
            self.send_json(400, {
                "error": "Capture between 20 and 30 images."
            })
            return

        if not 3 <= columns <= 20 or not 3 <= rows <= 20:
            self.send_json(400, {
                "error": "Invalid checkerboard dimensions."
            })
            return

        if not 5 <= square_mm <= 100:
            self.send_json(400, {
                "error": "Invalid checkerboard square size."
            })
            return

        if not CALIBRATION_SCRIPT.exists():
            self.send_json(500, {
                "error": "OpenCV calibration script was not found."
            })
            return

        with tempfile.TemporaryDirectory(
            prefix="spatial-sketch-calibration-"
        ) as temporary:

            image_folder = Path(temporary) / "images"
            image_folder.mkdir()

            for index, item in enumerate(images, start=1):
                encoded = item.get("data", "")

                if "," in encoded:
                    encoded = encoded.split(",", 1)[1]

                image_bytes = base64.b64decode(
                    encoded,
                    validate=True
                )

                if not image_bytes:
                    raise ValueError(
                        f"Calibration image {index} is empty."
                    )

                image_path = image_folder / (
                    f"checker_{index:03d}.jpg"
                )

                image_path.write_bytes(image_bytes)

            temporary_output = (
                Path(temporary) / "camera_intrinsics.json"
            )

            command = [
                sys.executable,
                str(CALIBRATION_SCRIPT),
                "--input", str(image_folder),
                "--columns", str(columns),
                "--rows", str(rows),
                "--square-mm", str(square_mm),
                "--output", str(temporary_output),
                "--min-images", "15",
                "--max-view-error", "2.0",
            ]

            process = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )

            if process.returncode != 0:
                self.send_json(422, {
                    "ok": False,
                    "error": (
                        process.stderr.strip()
                        or process.stdout.strip()
                        or "OpenCV calibration failed."
                    ),
                })
                return

            if not temporary_output.exists():
                raise RuntimeError(
                    "Calibration completed without producing JSON."
                )

            calibration = json.loads(
                temporary_output.read_text(encoding="utf-8")
            )

            # Only replace the existing file after successful calibration.
            shutil.copy2(temporary_output, OUTPUT_FILE)

            self.send_json(200, {
                "ok": True,
                "fileName": OUTPUT_FILE.name,
                "outputPath": str(OUTPUT_FILE),
                "calibration": calibration,
                "log": process.stdout,
            })


if __name__ == "__main__":
    server = ThreadingHTTPServer(
        (HOST, PORT),
        CalibrationHandler
    )

    print(
        f"SpatialSketch calibration service running "
        f"at http://{HOST}:{PORT}"
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
