
import { useEffect, useRef } from "react";
import * as THREE from "three";
import {
    clone as cloneSkeleton,
} from "three/addons/utils/SkeletonUtils.js";

import type { SpatialPoint } from "./spatialMapping";
import type { SpatialSceneObject } from "./spatialScene";

interface SpatialAROverlayProps {
    point: SpatialPoint | null;
    enabled: boolean;

    imageWidth: number;
    imageHeight: number;

    focalLengthPx: number | null;

    cameraMatrix?: number[][] | null;
    calibrationImageWidth?: number;
    calibrationImageHeight?: number;

    objects: SpatialSceneObject[];
    selectedObjectId: string | null;
}

interface ObjectVisual {
    root: THREE.Group;

    body?: THREE.Mesh<
        THREE.BufferGeometry,
        THREE.MeshBasicMaterial
    >;

    bodyMaterial?: THREE.MeshBasicMaterial;

    edges?: THREE.LineSegments<
        THREE.EdgesGeometry,
        THREE.LineBasicMaterial
    >;

    edgeMaterial?: THREE.LineBasicMaterial;

    modelRoot?: THREE.Object3D;
    outline?: THREE.BoxHelper;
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

function createPrimitiveGeometry(
    type: SpatialSceneObject["type"]
): THREE.BufferGeometry {
    switch (type) {
        case "cube":
            return new THREE.BoxGeometry(
                0.12,
                0.12,
                0.12
            );

        case "sphere":
            return new THREE.SphereGeometry(
                0.065,
                28,
                20
            );

        case "cylinder":
            return new THREE.CylinderGeometry(
                0.05,
                0.05,
                0.14,
                28
            );

        case "cone":
            return new THREE.ConeGeometry(
                0.065,
                0.14,
                28
            );

        case "torus":
            return new THREE.TorusGeometry(
                0.055,
                0.016,
                12,
                36
            );

        default:
            return new THREE.BoxGeometry(
                0.12,
                0.12,
                0.12
            );
    }
}

function cloneModelScene(
    source: THREE.Object3D
): THREE.Object3D {
    const clone = cloneSkeleton(source);

    // Clone materials so each imported model can have
    // its own selection and visibility lifecycle.
    clone.traverse((child) => {
        if (child instanceof THREE.Mesh) {
            child.material = Array.isArray(child.material)
                ? child.material.map((material) => material.clone())
                : child.material.clone();
        }
    });

    return clone;
}

function createObjectVisual(
    object: SpatialSceneObject
): ObjectVisual {
    const root = new THREE.Group();

    // Imported GLB/GLTF model.
    if (object.type === "model" && object.modelScene) {
        const modelRoot = cloneModelScene(
            object.modelScene
        );

        root.add(modelRoot);

        // Highlight the selected model without destroying
        // its original materials or textures.
        const outline = new THREE.BoxHelper(
            modelRoot,
            0xfacc15
        );

        outline.visible = false;

        // Important:
        // Do not add the BoxHelper to the transformed model root.
        // Its geometry is calculated in world coordinates.

        return {
            root,
            modelRoot,
            outline,
        };
    }

    // Existing primitive geometry.
    const geometry = createPrimitiveGeometry(
        object.type
    );

    const bodyMaterial = new THREE.MeshBasicMaterial({
        color: object.color,
        transparent: true,
        opacity: 0.22,
        side: THREE.DoubleSide,
        depthWrite: false,
    });

    const body = new THREE.Mesh(
        geometry,
        bodyMaterial
    );

    const edgeGeometry = new THREE.EdgesGeometry(
        geometry
    );

    const edgeMaterial = new THREE.LineBasicMaterial({
        color: object.color,
        transparent: true,
        opacity: 0.98,
    });

    const edges = new THREE.LineSegments(
        edgeGeometry,
        edgeMaterial
    );

    root.add(body);
    root.add(edges);

    return {
        root,
        body,
        bodyMaterial,
        edges,
        edgeMaterial,
    };
}

function disposeVisual(visual: ObjectVisual) {
    if (visual.body) {
        visual.body.geometry.dispose();
    }

    if (visual.bodyMaterial) {
        visual.bodyMaterial.dispose();
    }

    if (visual.edges) {
        visual.edges.geometry.dispose();
    }

    if (visual.edgeMaterial) {
        visual.edgeMaterial.dispose();
    }

    // Dispose the cloned model geometry and materials.
    // Textures are shared by cloned materials and are not
    // disposed here.
    if (visual.modelRoot) {
        visual.modelRoot.traverse((child) => {
            if (child instanceof THREE.Mesh) {
                child.geometry.dispose();

                const materials = Array.isArray(child.material)
                    ? child.material
                    : [child.material];

                materials.forEach((material) => {
                    material.dispose();
                });
            }
        });
    }

    if (visual.outline) {
        visual.outline.geometry.dispose();

        const materials = Array.isArray(
            visual.outline.material
        )
            ? visual.outline.material
            : [visual.outline.material];

        materials.forEach((material) => {
            material.dispose();
        });
    }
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
    objects,
    selectedObjectId,
}: SpatialAROverlayProps) {
    const hostRef = useRef<HTMLDivElement>(null);

    const objectsRef = useRef(objects);
    const selectedObjectIdRef = useRef(selectedObjectId);
    const pointRef = useRef(point);

    useEffect(() => {
        objectsRef.current = objects;
    }, [objects]);

    useEffect(() => {
        selectedObjectIdRef.current = selectedObjectId;
    }, [selectedObjectId]);

    useEffect(() => {
        pointRef.current = point;
    }, [point]);

    useEffect(() => {
        const host = hostRef.current;

        if (
            !host ||
            !enabled ||
            imageWidth <= 0 ||
            imageHeight <= 0
        ) {
            return;
        }

        let renderer: THREE.WebGLRenderer;

        try {
            renderer = new THREE.WebGLRenderer({
                alpha: true,
                antialias: false,
                premultipliedAlpha: false,
                powerPreference: "low-power",
            });
        } catch (error) {
            console.error(
                "Spatial AR WebGL initialization failed:",
                error
            );
            return;
        }

        renderer.setPixelRatio(
            Math.min(window.devicePixelRatio || 1, 1.5)
        );

        // Correct colour-space output for imported GLTF textures.
        renderer.outputColorSpace = THREE.SRGBColorSpace;

        renderer.setClearColor(0x000000, 0);
        renderer.setClearAlpha(0);

        const canvas = renderer.domElement;

        Object.assign(canvas.style, {
            position: "absolute",
            display: "block",
            pointerEvents: "none",
            zIndex: "1",
            transform: "scaleX(-1)",
            transformOrigin: "center center",
        });

        host.appendChild(canvas);

        const scene = new THREE.Scene();
        scene.background = null;


        // Lighting for imported GLTF/PBR materials.
        const hemisphereLight = new THREE.HemisphereLight(
            0xffffff,
            0x64748b,
            2.0
        );

        scene.add(hemisphereLight);

        const ambientLight = new THREE.AmbientLight(
            0xffffff,
            1.0
        );

        scene.add(ambientLight);

        const keyLight = new THREE.DirectionalLight(
            0xffffff,
            2.5
        );

        keyLight.position.set(-1.5, 2.5, 3);
        scene.add(keyLight);

        const fillLight = new THREE.DirectionalLight(
            0xffffff,
            1.2
        );

        fillLight.position.set(2, 0.5, 2);
        scene.add(fillLight);


        const cameraSpace = new THREE.Group();
        cameraSpace.rotation.x = Math.PI;

        scene.add(cameraSpace);

        const camera = new THREE.Camera();

        configureProjection(
            camera,
            imageWidth,
            imageHeight,
            getIntrinsics({
                point: null,
                enabled: true,
                imageWidth,
                imageHeight,
                focalLengthPx,
                cameraMatrix,
                calibrationImageWidth,
                calibrationImageHeight,
                objects: [],
                selectedObjectId: null,
            })
        );

        // Camera-relative fingertip marker.
        const markerGeometry = new THREE.SphereGeometry(
            0.012,
            16,
            12
        );

        const markerMaterial = new THREE.MeshBasicMaterial({
            color: 0xfacc15,
            transparent: true,
            opacity: 0.95,
        });

        const marker = new THREE.Mesh(
            markerGeometry,
            markerMaterial
        );

        marker.visible = false;

        cameraSpace.add(marker);

        const visuals = new Map<string, ObjectVisual>();

        const syncSceneObjects = () => {
            const currentObjects = objectsRef.current;
            const currentIds = new Set<string>();

            for (const object of currentObjects) {
                currentIds.add(object.id);

                let visual = visuals.get(object.id);

                if (!visual) {
                    visual = createObjectVisual(object);

                    visuals.set(object.id, visual);

                    cameraSpace.add(visual.root);

                    // BoxHelper uses world-space vertices.
                    // Keep it directly under the scene.
                    if (visual.outline) {
                        scene.add(visual.outline);
                    }
                }

                const selected =
                    object.id === selectedObjectIdRef.current;

                // SpatialSketch coordinates to raw camera coordinates.
                visual.root.position.set(
                    -object.position.x,
                    -object.position.y,
                    object.position.z
                );

                visual.root.rotation.set(
                    THREE.MathUtils.degToRad(
                        -object.rotation.x
                    ),
                    THREE.MathUtils.degToRad(
                        object.rotation.y
                    ),
                    THREE.MathUtils.degToRad(
                        -object.rotation.z
                    )
                );

                visual.root.scale.setScalar(
                    Math.max(0.05, Math.min(5, object.scale))
                );

                visual.root.visible = object.visible;

                if (
                    visual.bodyMaterial &&
                    visual.edgeMaterial
                ) {
                    visual.bodyMaterial.color.set(object.color);
                    visual.bodyMaterial.opacity = selected
                        ? 0.3
                        : 0.2;

                    visual.edgeMaterial.color.set(
                        selected ? "#facc15" : object.color
                    );

                    visual.edgeMaterial.opacity = selected
                        ? 1
                        : 0.85;
                }

                if (visual.modelRoot && visual.outline) {
                    // Update the complete parent hierarchy first.
                    cameraSpace.updateMatrixWorld(true);

                    visual.outline.visible =
                        selected && object.visible;

                    if (visual.outline.visible) {
                        // Recalculate the model's actual world-space bounds.
                        visual.outline.update();
                    }
                }
            }

            // Remove deleted objects and release their GPU resources.
            for (const [id, visual] of visuals) {
                if (!currentIds.has(id)) {
                    cameraSpace.remove(visual.root);

                    if (visual.outline) {
                        scene.remove(visual.outline);
                    }

                    disposeVisual(visual);
                    visuals.delete(id);
                }
            }
        };

        // Align the transparent rendering viewport with the
        // contained camera image and its letterbox boundaries.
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

                marker.position.set(
                    -currentPoint.x,
                    -currentPoint.y,
                    currentPoint.z
                );
            } else {
                marker.visible = false;
            }

            syncSceneObjects();

            renderer.render(scene, camera);
        };

        animate();

        return () => {
            cancelAnimationFrame(animationId);
            observer.disconnect();

            for (const visual of visuals.values()) {
                cameraSpace.remove(visual.root);

                if (visual.outline) {
                    scene.remove(visual.outline);
                }

                disposeVisual(visual);
            }

            visuals.clear();

            marker.geometry.dispose();
            marker.material.dispose();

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
