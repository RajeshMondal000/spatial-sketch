
import { useEffect, useRef } from "react";
import * as THREE from "three";
import type { SpatialPoint } from "./spatialMapping";

interface SpatialAROverlayProps {
    point: SpatialPoint | null;
    enabled: boolean;

    imageWidth: number;
    imageHeight: number;

    focalLengthPx: number | null;

    cameraMatrix?: number[][] | null;
    calibrationImageWidth?: number;
    calibrationImageHeight?: number;

    showTestCube?: boolean;
}

interface ARObjects {
    marker: THREE.Mesh;
    testCube: THREE.Group | null;
}

function getIntrinsics(
    props: SpatialAROverlayProps
) {
    const fallbackFx =
        props.focalLengthPx ??
        props.imageWidth /
        (2 * Math.tan((65 * Math.PI) / 360));

    const matrix = props.cameraMatrix;

    if (!matrix) {
        return {
            fx: fallbackFx,
            fy: fallbackFx,
            skew: 0,
            cx: props.imageWidth / 2,
            cy: props.imageHeight / 2,
        };
    }

    const referenceWidth =
        props.calibrationImageWidth ?? props.imageWidth;

    const referenceHeight =
        props.calibrationImageHeight ?? props.imageHeight;

    const sx = props.imageWidth / referenceWidth;
    const sy = props.imageHeight / referenceHeight;

    return {
        fx: matrix[0][0] * sx,
        fy: matrix[1][1] * sy,
        skew: (matrix[0][1] ?? 0) * sx,
        cx: matrix[0][2] * sx,
        cy: matrix[1][2] * sy,
    };
}

function configureProjection(
    camera: THREE.Camera,
    width: number,
    height: number,
    intrinsics: ReturnType<typeof getIntrinsics>
) {
    const near = 0.02;
    const far = 10;

    const { fx, fy, skew, cx, cy } = intrinsics;

    camera.matrixAutoUpdate = false;
    camera.matrix.identity();
    camera.matrixWorld.identity();
    camera.matrixWorldInverse.identity();

    camera.projectionMatrix.set(
        2 * fx / width,
        -2 * skew / width,
        1 - 2 * cx / width,
        0,

        0,
        2 * fy / height,
        2 * cy / height - 1,
        0,

        0,
        0,
        -(far + near) / (far - near),
        -(2 * far * near) / (far - near),

        0,
        0,
        -1,
        0
    );

    camera.projectionMatrixInverse
        .copy(camera.projectionMatrix)
        .invert();
}

export default function SpatialAROverlay({
    point,
    enabled,
    imageWidth,
    imageHeight,
    focalLengthPx,
    cameraMatrix = null,
    calibrationImageWidth,
    calibrationImageHeight,
    showTestCube = true,
}: SpatialAROverlayProps) {
    const hostRef = useRef<HTMLDivElement>(null);
    const objectsRef = useRef<ARObjects | null>(null);
    const pointRef = useRef(point);

    // Keep the newest point available to the render loop.
    useEffect(() => {
        pointRef.current = point;
    }, [point]);

    useEffect(() => {
        const host = hostRef.current;

        if (!host || !enabled) return;

        if (
            imageWidth <= 0 ||
            imageHeight <= 0
        ) {
            return;
        }

        let renderer: THREE.WebGLRenderer;

        try {
            renderer = new THREE.WebGLRenderer({
                alpha: true,
                antialias: true,
                premultipliedAlpha: false,
                powerPreference: "low-power",
            });
        } catch (error) {
            console.error(
                "SpatialAROverlay WebGL initialization failed:",
                error
            );
            return;
        }

        renderer.setPixelRatio(
            Math.min(window.devicePixelRatio || 1, 1.5)
        );

        renderer.setClearColor(0x000000, 0);
        renderer.autoClear = true;

        const canvas = renderer.domElement;

        Object.assign(canvas.style, {
            position: "absolute",
            display: "block",
            pointerEvents: "none",
            zIndex: "1",

            // The primary camera preview is horizontally mirrored.
            // Mirror the AR projection to match it.
            transform: "scaleX(-1)",
            transformOrigin: "center center",
        });

        host.appendChild(canvas);

        const scene = new THREE.Scene();
        scene.background = null;

        // OpenCV camera coordinates:
        // +X right, +Y down, +Z forward.
        //
        // Three.js camera coordinates:
        // +X right, +Y up, -Z forward.
        //
        // Rotate the entire scene to convert between them.
        const cameraSpace = new THREE.Group();

        cameraSpace.rotation.x = Math.PI;
        scene.add(cameraSpace);

        // Custom camera projection based on OpenCV intrinsics.
        const camera = new THREE.Camera();

        const intrinsics = getIntrinsics({
            point: null,
            enabled: true,
            imageWidth,
            imageHeight,
            focalLengthPx,
            cameraMatrix,
            calibrationImageWidth,
            calibrationImageHeight,
        });

        configureProjection(
            camera,
            imageWidth,
            imageHeight,
            intrinsics
        );

        // Live fingertip marker.
        const marker = new THREE.Mesh(
            new THREE.SphereGeometry(0.012, 16, 12),
            new THREE.MeshBasicMaterial({
                color: 0xfacc15,
                transparent: true,
                opacity: 0.95,
            })
        );

        marker.visible = false;
        cameraSpace.add(marker);

        // Temporary test asset to verify camera registration.
        let testCube: THREE.Group | null = null;

        if (showTestCube) {
            testCube = new THREE.Group();

            const geometry = new THREE.BoxGeometry(
                0.08,
                0.08,
                0.08
            );

            const body = new THREE.Mesh(
                geometry,
                new THREE.MeshBasicMaterial({
                    color: 0x38bdf8,
                    transparent: true,
                    opacity: 0.12,
                    side: THREE.DoubleSide,
                    depthWrite: false,
                })
            );

            const edges = new THREE.LineSegments(
                new THREE.EdgesGeometry(geometry),
                new THREE.LineBasicMaterial({
                    color: 0x38bdf8,
                    transparent: true,
                    opacity: 0.95,
                })
            );

            testCube.add(body);
            testCube.add(edges);

            // Initial position: directly in front of Camera 1,
            // approximately 60 cm away.
            testCube.position.set(0, 0, 0.6);

            cameraSpace.add(testCube);
        }

        objectsRef.current = {
            marker,
            testCube,
        };

        // Keep the AR rendering viewport exactly aligned with
        // the contained camera image, including letterbox offsets.
        const resize = () => {
            if (!host.isConnected) return;

            const hostWidth = Math.max(host.clientWidth, 1);
            const hostHeight = Math.max(host.clientHeight, 1);

            const imageAspect = imageWidth / imageHeight;
            const hostAspect = hostWidth / hostHeight;

            let displayWidth: number;
            let displayHeight: number;

            if (hostAspect > imageAspect) {
                displayHeight = hostHeight;
                displayWidth = displayHeight * imageAspect;
            } else {
                displayWidth = hostWidth;
                displayHeight = displayWidth / imageAspect;
            }

            const left = (hostWidth - displayWidth) / 2;
            const top = (hostHeight - displayHeight) / 2;

            renderer.setSize(
                Math.max(1, Math.round(displayWidth)),
                Math.max(1, Math.round(displayHeight)),
                false
            );

            Object.assign(canvas.style, {
                left: `${left}px`,
                top: `${top}px`,
                width: `${displayWidth}px`,
                height: `${displayHeight}px`,
            });
        };

        const observer = new ResizeObserver(resize);
        observer.observe(host);

        resize();

        let animationId = 0;

        const animate = () => {
            animationId = requestAnimationFrame(animate);

            const currentPoint = pointRef.current;

            if (currentPoint) {
                marker.visible = true;

                // Convert SpatialSketch convention back to
                // raw OpenCV Camera 1 coordinates.
                marker.position.set(
                    -currentPoint.x,
                    -currentPoint.y,
                    currentPoint.z
                );
            } else {
                marker.visible = false;
            }

            renderer.render(scene, camera);
        };

        animate();

        return () => {
            cancelAnimationFrame(animationId);
            observer.disconnect();

            objectsRef.current = null;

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

            renderer.dispose();

            if (canvas.parentElement === host) {
                host.removeChild(canvas);
            }
        };
    }, [
        enabled,
        imageWidth,
        imageHeight,
        focalLengthPx,
        cameraMatrix,
        calibrationImageWidth,
        calibrationImageHeight,
        showTestCube,
    ]);

    return (
        <div
            ref={hostRef}
            aria-hidden="true"
            style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
                pointerEvents: "none",
                overflow: "hidden",
                zIndex: 2,
            }}
        />
    );
}
