# Spatial Sketch

[**Live Demo**](https://spatial-sketch.rjmn.workers.dev/)

A browser-based 3D spatial interaction studio that lets you draw, create, and manipulate objects in a virtual 3D environment using real-time hand tracking and camera input.

![Spatial Sketch — Main Interface(Virtual Mode)](public/images/main-page-virtual.png)

## ✨ Features

- **Real-Time Hand Tracking** — Track hand movements and gestures using your camera.
- **3D Object Manipulation** — Grab, move, rotate, and scale objects using one or both hands.
- **Spatial Drawing** — Draw directly in 3D space using gestures.
- **Drawing Tools** — Pen, line, circle, rectangle, square, triangle, ellipse, arc, polyline, spiral, and eraser.
- **3D Primitives** — Create cubes, spheres, cylinders, cones, and toruses.
- **3D Model Import** — Import GLB and self-contained GLTF models.
- **Two-Hand Interaction** — Move, scale, and rotate objects using coordinated two-hand gestures.
- **Object Management** — Select, duplicate, delete, group, ungroup, lock, and unlock objects.
- **Guided Snap** — Automatically connect nearby drawing endpoints.
- **Virtual Workspace** — Work with objects inside a virtual 3D environment.
- **Depth Estimation** — Optional experimental depth estimation and foreground segmentation.
- **Camera Calibration** — Monocular and palm-based calibration options, with experimental stereo calibration support.

## 🚀 Getting Started

### 1. Open the Application

Visit the [Spatial Sketch Live Demo](https://spatial-sketch.rjmn.workers.dev/) using a modern browser.

### 2. Enable Camera Access

- Allow camera permissions when prompted.
- Select your preferred camera from Settings if multiple cameras are available.
- Click **Start Camera** to begin hand tracking.

### 3. Interact with Objects

- Move your index fingertip over an object to enter its grab range.
- Pinch your fingers together to grab the object.
- Move your hand to reposition it.
- Release the pinch to drop the object.
- Use both hands to move, scale, and rotate an object.

### 4. Start Drawing

1. Pinch **MODE** to enter Drawing Mode.
2. Pinch **TOOLS** to open the drawing palette.
3. Select a drawing tool or a ready-made 3D primitive.
4. Use the pinch gesture to draw in space.
5. Use **UNDO** and **REDO** to manage your changes.

### 5. Manage Your Scene

- Use **LOCK** and **UNLOCK** to protect or edit objects.
- Use **GROUP** and **MERGE** to combine drawings.
- Use **UNGROUP** to separate grouped objects.
- Use the Scene Manager to import, duplicate, delete, and manage objects.
- Use **ROTATE** and **FRONT VIEW** to control the scene view.

## 🎮 Two-Hand Controls

After selecting an object, use both hands for additional transformations:

| Hand Movement | Action |
|---|---|
| Move both hands | Move and scale |
| Rotate the line between your hands | Z-axis rotation |
| Tilt palms left or right | Y-axis rotation |
| Tilt palms forward or backward | X-axis rotation |

## ⚙️ Calibration and Settings

Open Settings using the settings menu to access camera and tracking options.

- **Palm Calibration:** Enter your measured palm span and capture Far, Middle, and Near positions with both palms visible.
- **Camera Calibration:** Load supported camera calibration data to improve camera projection.
- **Experimental Depth:** Enable depth estimation and inspect the depth map and foreground mask.
- **Stereo Calibration:** Load stereo calibration data and inspect reconstruction diagnostics. Dual-camera tracking is currently experimental.

For additional instructions, use the in-app **Help** button.

## 🛠️ Tech Stack

- React
- TypeScript
- Vite
- Three.js
- MediaPipe Tasks Vision
- Hugging Face Transformers.js
- ONNX Runtime Web
- Cloudflare Workers

## 📦 Run Locally

```bash
# Clone the repository
git clone https://github.com/RajeshMondal000/spatial-sketch.git

# Navigate into the project
cd spatial-sketch

# Install dependencies
npm install

# Start the development environment
npm run dev
```

Open the local URL displayed in your terminal.

To create a production build:

```bash
npm run build
```

## 📄 License

See the [LICENSE](LICENSE) file for license information.