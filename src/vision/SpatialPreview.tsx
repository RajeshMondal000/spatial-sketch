
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { SpatialPoint } from "../vision/spatialMapping";

interface SpatialPreviewProps {
    point: SpatialPoint | null;
    sourceLabel: string;
    workspaceDepthCm: number;
    horizontalFovDeg: number;
    focalLengthPx: number | null;
    imageWidth: number;
    imageAspectRatio: number;
}

interface PreviewObjects {
    marker: THREE.Mesh;
    trailGeometry: THREE.BufferGeometry;
    trailPositions: Float32Array;
    trailCount: number;
    lastPoint: THREE.Vector3 | null;
    lastAppendTime: number;
}

export default function SpatialPreview({
    point,
    sourceLabel,
    workspaceDepthCm,
    horizontalFovDeg,
    focalLengthPx,
    imageWidth,
    imageAspectRatio,
}: SpatialPreviewProps) {
    const mountRef = useRef<HTMLDivElement>(null);
    const objectsRef = useRef<PreviewObjects | null>(null);

    const [renderError, setRenderError] = useState("");

    // Create the Three.js scene.
    useEffect(() => {
        const host = mountRef.current;
        if (!host) return;

        let renderer: THREE.WebGLRenderer;

        try {
            renderer = new THREE.WebGLRenderer({
                antialias: true,
                alpha: true,
                powerPreference: "low-power",
            });
        } catch (error) {
            console.error("WebGL initialization failed:", error);
            const errorFrame = requestAnimationFrame(() => {
                if (host.isConnected) {
                    setRenderError("WebGL is unavailable in this browser.");
                }
            });
            return () => cancelAnimationFrame(errorFrame);
        }

        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x0b1220);

        const width = Math.max(host.clientWidth, 1);
        const height = Math.max(host.clientHeight, 1);

        const camera = new THREE.PerspectiveCamera(
            45,
            width / height,
            0.01,
            20
        );

        const maxDepth = Math.max(
            0.8,
            Math.min(workspaceDepthCm / 100, 4)
        );

        const nearDepth = 0.2;

        const safeImageWidth = Math.max(imageWidth, 1);

        const safeAspectRatio =
            Number.isFinite(imageAspectRatio) &&
                imageAspectRatio > 0
                ? imageAspectRatio
                : 4 / 3;

        // Use calibrated focal length when available.
        const fallbackFovRadians =
            (horizontalFovDeg * Math.PI) / 180;

        const effectiveFocalLength =
            focalLengthPx !== null &&
                Number.isFinite(focalLengthPx) &&
                focalLengthPx > 0
                ? focalLengthPx
                : safeImageWidth /
                (2 * Math.tan(fallbackFovRadians / 2));

        // Calculate the physical camera-space workspace dimensions.
        const halfWidth =
            (maxDepth * safeImageWidth) /
            (2 * effectiveFocalLength);

        const halfHeight =
            halfWidth / safeAspectRatio;

        const workspaceCenterZ =
            (nearDepth + maxDepth) / 2;

        // Front-facing camera.
        //
        // X is now horizontal.
        // Y is now vertical.
        // Z extends into the scene.
        camera.position.set(
            0,
            0,
            -maxDepth * 0.85
        );

        camera.up.set(0, 1, 0);

        camera.lookAt(
            0,
            0,
            workspaceCenterZ
        );

        renderer.setPixelRatio(
            Math.min(window.devicePixelRatio || 1, 1.5)
        );

        renderer.setSize(width, height);

        renderer.outputColorSpace = THREE.SRGBColorSpace;

        host.appendChild(renderer.domElement);

        // Interactive orbit, zoom and pan.
        const controls = new OrbitControls(
            camera,
            renderer.domElement
        );

        controls.enableDamping = true;
        controls.dampingFactor = 0.07;
        controls.target.set(0, 0, workspaceCenterZ);
        controls.minDistance = 0.3;
        controls.maxDistance = 10;
        controls.update();

        // Lighting.
        scene.add(new THREE.AmbientLight(0xffffff, 1.4));

        const directionalLight = new THREE.DirectionalLight(
            0xffffff,
            1.5
        );

        directionalLight.position.set(2, 4, 3);
        scene.add(directionalLight);

        // Camera origin marker.
        const cameraMarker = new THREE.Mesh(
            new THREE.SphereGeometry(0.035, 16, 12),
            new THREE.MeshBasicMaterial({ color: 0xfacc15 })
        );

        cameraMarker.position.set(0, 0, 0);
        scene.add(cameraMarker);

        // XYZ axes.
        const axes = new THREE.AxesHelper(0.5);
        scene.add(axes);

        // Workspace bounding box.
        const boxGeometry = new THREE.BoxGeometry(
            halfWidth * 2,
            halfHeight * 2,
            maxDepth - nearDepth
        );

        const boxEdges = new THREE.EdgesGeometry(boxGeometry);

        const workspaceBox = new THREE.LineSegments(
            boxEdges,
            new THREE.LineBasicMaterial({
                color: 0x3b82f6,
                transparent: true,
                opacity: 0.8,
            })
        );

        workspaceBox.position.set(
            0,
            0,
            workspaceCenterZ
        );

        scene.add(workspaceBox);

        // Floor grid.
        const grid = new THREE.GridHelper(
            halfWidth * 2,
            20,
            0x2563eb,
            0x26364c
        );

        grid.position.set(
            0,
            -halfHeight,
            workspaceCenterZ
        );

        scene.add(grid);

        // Far background reference plane.
        const farPlane = new THREE.Mesh(
            new THREE.PlaneGeometry(
                halfWidth * 2,
                halfHeight * 2
            ),
            new THREE.MeshBasicMaterial({
                color: 0x2563eb,
                transparent: true,
                opacity: 0.055,
                side: THREE.DoubleSide,
                depthWrite: false,
            })
        );

        farPlane.position.z = maxDepth;
        scene.add(farPlane);

        // Fingertip marker.
        const marker = new THREE.Mesh(
            new THREE.SphereGeometry(0.025, 20, 16),
            new THREE.MeshStandardMaterial({
                color: 0x38bdf8,
                emissive: 0x0369a1,
                emissiveIntensity: 1.8,
                roughness: 0.3,
            })
        );

        marker.visible = false;
        scene.add(marker);

        // Dynamic movement trail.
        const trailCapacity = 400;
        const trailPositions = new Float32Array(
            trailCapacity * 3
        );

        const trailGeometry = new THREE.BufferGeometry();

        const trailAttribute = new THREE.BufferAttribute(
            trailPositions,
            3
        );

        trailAttribute.setUsage(THREE.DynamicDrawUsage);

        trailGeometry.setAttribute("position", trailAttribute);
        trailGeometry.setDrawRange(0, 0);

        const trail = new THREE.Line(
            trailGeometry,
            new THREE.LineBasicMaterial({
                color: 0x22d3ee,
                transparent: true,
                opacity: 0.9,
            })
        );

        scene.add(trail);

        objectsRef.current = {
            marker,
            trailGeometry,
            trailPositions,
            trailCount: 0,
            lastPoint: null,
            lastAppendTime: 0,
        };

        // Responsive rendering.
        const resizeObserver = new ResizeObserver(() => {
            if (!host.isConnected) return;

            const w = Math.max(host.clientWidth, 1);
            const h = Math.max(host.clientHeight, 1);

            camera.aspect = w / h;
            camera.updateProjectionMatrix();

            renderer.setSize(w, h);
        });

        resizeObserver.observe(host);

        let animationId = 0;

        const animate = () => {
            animationId = requestAnimationFrame(animate);

            controls.update();
            renderer.render(scene, camera);
        };

        animate();

        return () => {
            cancelAnimationFrame(animationId);
            resizeObserver.disconnect();

            controls.dispose();

            renderer.dispose();

            boxGeometry.dispose();
            boxEdges.dispose();
            trailGeometry.dispose();
            trail.material.dispose();

            scene.traverse((object) => {
                if (object instanceof THREE.Mesh) {
                    object.geometry.dispose();

                    const materials = Array.isArray(object.material)
                        ? object.material
                        : [object.material];

                    materials.forEach((material) => material.dispose());
                }

                if (object instanceof THREE.LineSegments) {
                    object.geometry.dispose();
                    const materials = Array.isArray(object.material)
                        ? object.material
                        : [object.material];

                    materials.forEach((material) => material.dispose());
                }
            });

            if (renderer.domElement.parentElement === host) {
                host.removeChild(renderer.domElement);
            }

            objectsRef.current = null;
        };
    }, [
        workspaceDepthCm,
        horizontalFovDeg,
        focalLengthPx,
        imageWidth,
        imageAspectRatio,
    ]);

    // Update the marker without rebuilding the scene.
    useEffect(() => {
        const objects = objectsRef.current;
        if (!objects) return;

        const { marker, trailGeometry, trailPositions } = objects;

        if (!point) {
            marker.visible = false;
            return;
        }

        const nextPoint = new THREE.Vector3(
            point.x,
            point.y,
            point.z
        );

        marker.visible = true;
        marker.position.copy(nextPoint);

        const now = performance.now();

        const movedEnough =
            !objects.lastPoint ||
            objects.lastPoint.distanceTo(nextPoint) > 0.008;

        const intervalElapsed =
            now - objects.lastAppendTime >= 50;

        if (movedEnough && intervalElapsed) {
            const capacity = trailPositions.length / 3;

            if (objects.trailCount >= capacity) {
                trailPositions.copyWithin(0, 3);

                objects.trailCount = capacity - 1;
            }

            const index = objects.trailCount * 3;

            trailPositions[index] = point.x;
            trailPositions[index + 1] = point.y;
            trailPositions[index + 2] = point.z;

            objects.trailCount++;

            trailGeometry.setDrawRange(0, objects.trailCount);

            const attribute = trailGeometry.getAttribute(
                "position"
            ) as THREE.BufferAttribute;

            attribute.needsUpdate = true;

            trailGeometry.computeBoundingSphere();

            objects.lastPoint = nextPoint.clone();
            objects.lastAppendTime = now;
        }
    }, [
        point,
        workspaceDepthCm,
        horizontalFovDeg,
        focalLengthPx,
        imageWidth,
        imageAspectRatio,
    ]);


    const clearWorkspace = () => {
        const objects = objectsRef.current;

        if (!objects) return;

        // Remove all accumulated trail points.
        objects.trailPositions.fill(0);

        objects.trailCount = 0;

        objects.trailGeometry.setDrawRange(0, 0);

        const positionAttribute =
            objects.trailGeometry.getAttribute(
                "position"
            ) as THREE.BufferAttribute;

        positionAttribute.needsUpdate = true;

        objects.trailGeometry.computeBoundingSphere();

        // Keep the live marker, but make the next trail
        // start from the current position rather than
        // reconnecting to the previous trail.
        objects.lastPoint = point
            ? new THREE.Vector3(
                point.x,
                point.y,
                point.z
            )
            : null;

        objects.lastAppendTime = performance.now();
    };


    return (
        <section className="spatial-preview-panel">
            <div className="spatial-preview-heading">
                <div>
                    <span className="eyebrow">
                        LIVE 3D RECONSTRUCTION · {sourceLabel}
                    </span>
                    <h3>Spatial Workspace</h3>
                </div>

                <div className="spatial-preview-actions">
                    <button
                        type="button"
                        className="clear-workspace-button"
                        onClick={clearWorkspace}
                        title="Clear the accumulated fingertip movement trail"
                    >
                        Clear workspace
                    </button>

                    <span className="detection-pill active">
                        XYZ VIEW
                    </span>
                </div>
            </div>

            <div
                ref={mountRef}
                className="spatial-preview-canvas"
            />

            {renderError && (
                <p className="error-message">{renderError}</p>
            )}

            <div className="spatial-preview-help">
                <span><b className="axis-x">X</b> Horizontal</span>
                <span><b className="axis-y">Y</b> Vertical</span>
                <span><b className="axis-z">Z</b> Depth</span>
            </div>

            <p className="spatial-preview-instructions">
                Drag to rotate · Scroll to zoom · Right-drag to pan.
                The yellow sphere marks the camera origin.
            </p>

            <div className="spatial-coordinate-readout">
                <div>
                    <span>X</span>
                    <strong>{point ? `${point.x.toFixed(3)} m` : "--"}</strong>
                </div>

                <div>
                    <span>Y</span>
                    <strong>{point ? `${point.y.toFixed(3)} m` : "--"}</strong>
                </div>

                <div>
                    <span>Z</span>
                    <strong>{point ? `${point.z.toFixed(3)} m` : "--"}</strong>
                </div>
            </div>

            <p className="spatial-preview-note">
                Position source: {sourceLabel}. Coordinates are camera-relative
                and require independent physical validation.
            </p>
        </section>
    );
}
