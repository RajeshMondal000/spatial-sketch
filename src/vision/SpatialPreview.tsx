
import { getEffectiveSceneYaw } from "../state/sceneControls";
import { sceneToCamera } from "./sceneTransform";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { SpatialPoint } from "../vision/spatialMapping";
import type { SpatialSceneObject } from "./spatialScene";
import type { PersonDepthEstimate } from "./depthEstimation";
import {
    clone as cloneSkeleton,
} from "three/addons/utils/SkeletonUtils.js";
import {
    createDrawingTubeGeometry,
} from "./drawingGeometry";
export interface SpatialHandPosition {
    id: string;
    label: string;
    point: SpatialPoint;
    color: string;
}

interface SpatialPreviewProps {
    point: SpatialPoint | null;
    sourceLabel: string;

    workspaceDepthCm: number;
    horizontalFovDeg: number;
    focalLengthPx: number | null;

    imageWidth: number;
    imageAspectRatio: number;

    sceneObjects: SpatialSceneObject[];
    selectedObjectId: string | null;
    hoveredObjectIds: string[];
    grabbedObjectId: string | null;

    handPoints: SpatialHandPosition[];

    personDepthRef: React.MutableRefObject<
        PersonDepthEstimate | null
    >;
    showPersonReference?: boolean;

    // When false the render loop idles (window hidden).
    active?: boolean;
}

interface PreviewObjects {
    marker: THREE.Mesh;
    trailGeometry: THREE.BufferGeometry;
    trailPositions: Float32Array;
    trailCount: number;
    lastPoint: THREE.Vector3 | null;
    lastAppendTime: number;
    scene: THREE.Scene;

    sceneObjectVisuals: Map<
        string,
        PreviewSceneObjectVisual
    >;

    handMarkers: Map<
        string,
        THREE.Mesh<
            THREE.SphereGeometry,
            THREE.MeshBasicMaterial
        >
    >;
}

interface PreviewSceneObjectVisual {
    root: THREE.Group;
    outline: THREE.BoxHelper;
    dispose: () => void;
    drawingMaterials?: THREE.MeshBasicMaterial[];
    drawingGeometryKey?: string;
    primitiveMaterials?: THREE.Material[];
    lockedState?: boolean;
}

type SavedPreviewMaterialAppearance = {
    color: THREE.Color | null;
    emissive: THREE.Color | null;
    emissiveIntensity: number | null;
};

const SAVED_PREVIEW_APPEARANCE_KEY =
    "spatialSketchUnlockedAppearance";

function applyPreviewModelLockAppearance(
    modelRoot: THREE.Object3D,
    locked: boolean
) {
    modelRoot.traverse((child) => {
        if (!(child instanceof THREE.Mesh)) return;

        const materials = Array.isArray(child.material)
            ? child.material
            : [child.material];

        materials.forEach((material) => {
            const color =
                "color" in material &&
                material.color instanceof THREE.Color
                    ? material.color
                    : null;
            const standardMaterial =
                material instanceof THREE.MeshStandardMaterial
                    ? material
                    : null;
            let saved = material.userData[
                SAVED_PREVIEW_APPEARANCE_KEY
            ] as SavedPreviewMaterialAppearance | undefined;

            if (!saved) {
                saved = {
                    color: color?.clone() ?? null,
                    emissive: standardMaterial?.emissive.clone() ?? null,
                    emissiveIntensity:
                        standardMaterial?.emissiveIntensity ?? null,
                };
                material.userData[SAVED_PREVIEW_APPEARANCE_KEY] = saved;
            }

            if (locked) {
                color?.set("#ef4444");
                standardMaterial?.emissive.set("#7f1d1d");
                if (standardMaterial) {
                    standardMaterial.emissiveIntensity = 0.5;
                }
            } else {
                if (color && saved.color) {
                    color.copy(saved.color);
                }
                if (standardMaterial && saved.emissive) {
                    standardMaterial.emissive.copy(saved.emissive);
                    standardMaterial.emissiveIntensity =
                        saved.emissiveIntensity ?? 0;
                }
            }
        });
    });
}


function createPreviewGeometry(
    type: SpatialSceneObject["type"]
): THREE.BufferGeometry {
    switch (type) {
        case "cube":
            return new THREE.BoxGeometry(
                0.12, 0.12, 0.12
            );

        case "sphere":
            return new THREE.SphereGeometry(
                0.065, 24, 18
            );

        case "cylinder":
            return new THREE.CylinderGeometry(
                0.05, 0.05, 0.14, 24
            );

        case "cone":
            return new THREE.ConeGeometry(
                0.065, 0.14, 24
            );

        case "torus":
            return new THREE.TorusGeometry(
                0.055, 0.016, 10, 32
            );

        default:
            return new THREE.BoxGeometry(
                0.12, 0.12, 0.12
            );
    }
}

function getDrawingGeometryKey(
    object: SpatialSceneObject
): string {
    return [
        object.geometryRevision ?? 0,
        object.drawingSegments?.length ?? 0,
        object.drawingThickness ?? 0.003,
        ...(object.drawingSegmentThicknesses ?? []),
    ].join("|");
}

function createPreviewObjectVisual(
    object: SpatialSceneObject
): PreviewSceneObjectVisual {
    const root = new THREE.Group();

    const ownedGeometries: THREE.BufferGeometry[] = [];
    const ownedMaterials: THREE.Material[] = [];
    const drawingMaterials: THREE.MeshBasicMaterial[] = [];
    let primitiveMaterials: THREE.Material[] | undefined;


    if (
        object.type === "drawing" &&
        object.drawingSegments
    ) {
        object.drawingSegments.forEach(
            (segment, segmentIndex) => {
                if (segment.length < 2) return;

                const points = segment.map(
                    point =>
                        new THREE.Vector3(
                            point.x,
                            point.y,
                            point.z
                        )
                );

                const thickness =
                    object.drawingSegmentThicknesses?.[segmentIndex] ??
                    object.drawingThickness ??
                    0.003;

                const geometry = createDrawingTubeGeometry(
                    points,
                    thickness
                );

                if (!geometry) return;

                const material = new THREE.MeshBasicMaterial({
                    color:
                        object.drawingSegmentColors?.[segmentIndex] ??
                        object.color,

                    transparent: true,
                    opacity: 0.96,
                    side: THREE.DoubleSide,
                });
                const mesh = new THREE.Mesh(
                    geometry,
                    material
                );

                mesh.frustumCulled = false;

                ownedGeometries.push(geometry);
                ownedMaterials.push(material);
                drawingMaterials.push(material);

                root.add(mesh);
            }
        );
    }
    else if (
        object.type === "model" &&
        object.modelScene
    ) {
        // Existing imported-model rendering.
        const model = cloneSkeleton(object.modelScene);

        model.traverse((child) => {
            if (child instanceof THREE.Mesh) {
                child.geometry = child.geometry.clone();

                ownedGeometries.push(child.geometry);

                child.material = Array.isArray(child.material)
                    ? child.material.map((material) => {
                        const cloned = material.clone();
                        ownedMaterials.push(cloned);
                        return cloned;
                    })
                    : (() => {
                        const cloned = child.material.clone();
                        ownedMaterials.push(cloned);
                        return cloned;
                    })();
            }
        });

        root.add(model);
    } else {
        // Existing primitive rendering.
        const geometry = createPreviewGeometry(object.type);

        const bodyMaterial = new THREE.MeshStandardMaterial({
            color: object.color,
            transparent: true,
            opacity: 0.28,
            roughness: 0.5,
            metalness: 0.05,
        });

        const body = new THREE.Mesh(
            geometry,
            bodyMaterial
        );

        ownedGeometries.push(geometry);
        ownedMaterials.push(bodyMaterial);

        root.add(body);

        const edgesGeometry = new THREE.EdgesGeometry(geometry);

        const edgesMaterial = new THREE.LineBasicMaterial({
            color: object.color,
        });

        const edges = new THREE.LineSegments(
            edgesGeometry,
            edgesMaterial
        );

        ownedGeometries.push(edgesGeometry);
        ownedMaterials.push(edgesMaterial);
        primitiveMaterials = [bodyMaterial, edgesMaterial];

        root.add(edges);
    }

    // Keep the BoxHelper outside the transformed object root.
    const outline = new THREE.BoxHelper(
        root,
        0xfacc15
    );

    outline.visible = false;

    return {
        root,
        outline,
        drawingMaterials:
            object.type === "drawing"
                ? drawingMaterials
                : undefined,

        drawingGeometryKey:
            object.type === "drawing"
                ? getDrawingGeometryKey(object)
                : undefined,
        primitiveMaterials,

        dispose: () => {
            ownedGeometries.forEach(geometry =>
                geometry.dispose()
            );

            ownedMaterials.forEach(material =>
                material.dispose()
            );

            outline.geometry.dispose();

            const materials = Array.isArray(outline.material)
                ? outline.material
                : [outline.material];

            materials.forEach(material =>
                material.dispose()
            );
        },
    };
}

function syncPreviewSceneObjects(
    runtime: PreviewObjects,
    sceneObjects: SpatialSceneObject[],
    selectedObjectId: string | null,
    hoveredObjectIds: string[],
    grabbedObjectId: string | null
) {
    const scene = runtime.scene;

    const activeIds = new Set<string>();

    for (const object of sceneObjects) {
        activeIds.add(object.id);

        let visual = runtime.sceneObjectVisuals.get(
            object.id
        );

        // Rebuild geometry if the drawing thickness changes.
        if (
            visual &&
            object.type === "drawing" &&
            visual.drawingGeometryKey !== getDrawingGeometryKey(object)
        ) {
            scene.remove(visual.root);
            scene.remove(visual.outline);

            visual.dispose();

            runtime.sceneObjectVisuals.delete(object.id);

            visual = undefined;
        }

        if (!visual) {
            visual = createPreviewObjectVisual(object);

            runtime.sceneObjectVisuals.set(
                object.id,
                visual
            );

            scene.add(visual.root);
            scene.add(visual.outline);
        }

        if (
            object.type === "model" &&
            visual.lockedState !== Boolean(object.locked)
        ) {
            applyPreviewModelLockAppearance(
                visual.root,
                Boolean(object.locked)
            );
        }
        visual.lockedState = Boolean(object.locked);

        const sceneYaw = getEffectiveSceneYaw();
        const placed = sceneToCamera(object.position, sceneYaw);
        visual.root.position.set(placed.x, placed.y, placed.z);

        visual.root.rotation.set(
            THREE.MathUtils.degToRad(object.rotation.x),

            THREE.MathUtils.degToRad(
                object.type === "drawing"
                    ? -object.rotation.y
                    : object.rotation.y
            ),

            THREE.MathUtils.degToRad(
                object.type === "drawing"
                    ? -object.rotation.z
                    : object.rotation.z
            )
        );
        // Match the main overlay: the whole scene is yawed about the pivot.
        visual.root.quaternion.premultiply(
            new THREE.Quaternion().setFromAxisAngle(
                new THREE.Vector3(0, 1, 0),
                THREE.MathUtils.degToRad(sceneYaw)
            )
        );

        visual.root.scale.setScalar(
            Math.max(0.05, Math.min(5, object.scale))
        );

        visual.root.visible = object.visible;

        scene.updateMatrixWorld(true);

        const isSelected =
            object.id === selectedObjectId;

        const isGrabbed =
            object.id === grabbedObjectId;
        const isHovered =
            hoveredObjectIds.includes(object.id);

        const interactionColor = object.locked
            ? "#ef4444"
            : isGrabbed
                ? "#22c55e"
            : isHovered
                ? "#a3e635"
                : isSelected
                    ? "#facc15"
                    : object.color;

        if (visual.drawingMaterials) {
            visual.drawingMaterials.forEach((material, index) => {
                const originalColor =
                    object.drawingSegmentColors?.[index] ??
                    object.color;

                material.color.set(
                    object.locked || isSelected || isHovered || isGrabbed
                        ? interactionColor
                        : originalColor
                );
            });
        }
        visual.primitiveMaterials?.forEach((material) => {
            if (
                material instanceof THREE.MeshStandardMaterial ||
                material instanceof THREE.LineBasicMaterial
            ) {
                material.color.set(
                    object.locked ? "#ef4444" : object.color
                );
            }
        });
        visual.outline.visible =
            object.visible &&
            (isSelected || isHovered || isGrabbed || Boolean(object.locked));

        if (visual.outline.visible) {
            const outlineMaterial = visual.outline.material;

            outlineMaterial.color.set(
                object.locked
                    ? "#f43f5e"
                    : isGrabbed
                        ? "#22c55e"
                        : isHovered
                            ? "#a3e635"
                            : "#facc15"
            );

            visual.outline.update();
        }
    }

    // Delete visual representations of removed objects.
    for (const [id, visual] of runtime.sceneObjectVisuals) {
        if (!activeIds.has(id)) {
            scene.remove(visual.root);
            scene.remove(visual.outline);

            visual.dispose();

            runtime.sceneObjectVisuals.delete(id);
        }
    }
}

function syncPreviewHandMarkers(
    runtime: PreviewObjects,
    handPoints: SpatialHandPosition[]
) {
    const scene = runtime.scene;

    const activeIds = new Set<string>();

    for (const hand of handPoints) {
        activeIds.add(hand.id);

        let marker = runtime.handMarkers.get(hand.id);

        if (!marker) {
            marker = new THREE.Mesh(
                new THREE.SphereGeometry(
                    0.025,
                    16,
                    12
                ),
                new THREE.MeshBasicMaterial({
                    color: hand.color,
                })
            );

            runtime.handMarkers.set(hand.id, marker);
            scene.add(marker);
        }

        marker.position.set(
            hand.point.x,
            hand.point.y,
            hand.point.z
        );

        marker.material.color.set(hand.color);
        marker.visible = true;
    }

    for (const [id, marker] of runtime.handMarkers) {
        if (!activeIds.has(id)) {
            scene.remove(marker);

            marker.geometry.dispose();
            marker.material.dispose();

            runtime.handMarkers.delete(id);
        }
    }
}

function createPersonReference() {
    const person = new THREE.Group();
    person.name = "PersonReference";

    const bodyMaterial = new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        roughness: 0.7,
        metalness: 0.05,
        transparent: true,
        opacity: 0.82,
    });

    const jointMaterial = new THREE.MeshStandardMaterial({
        color: 0x7dd3fc,
        roughness: 0.55,
    });

    const torso = new THREE.Mesh(
        new THREE.CapsuleGeometry(0.105, 0.28, 5, 12),
        bodyMaterial
    );
    torso.position.y = 0.38;
    person.add(torso);

    const head = new THREE.Mesh(
        new THREE.SphereGeometry(0.085, 20, 16),
        jointMaterial
    );
    head.position.y = 0.68;
    person.add(head);

    const makeLimb = (
        start: THREE.Vector3,
        end: THREE.Vector3,
        radius: number
    ) => {
        const direction = new THREE.Vector3().subVectors(end, start);
        const length = direction.length();

        const limb = new THREE.Mesh(
            new THREE.CylinderGeometry(radius, radius, length, 12),
            bodyMaterial
        );

        limb.position.copy(start).add(end).multiplyScalar(0.5);
        limb.quaternion.setFromUnitVectors(
            new THREE.Vector3(0, 1, 0),
            direction.normalize()
        );

        person.add(limb);
    };

    // Arms.
    makeLimb(
        new THREE.Vector3(-0.11, 0.49, 0),
        new THREE.Vector3(-0.25, 0.22, 0),
        0.035
    );

    makeLimb(
        new THREE.Vector3(0.11, 0.49, 0),
        new THREE.Vector3(0.25, 0.22, 0),
        0.035
    );

    // Legs.
    makeLimb(
        new THREE.Vector3(-0.055, 0.22, 0),
        new THREE.Vector3(-0.07, -0.18, 0),
        0.045
    );

    makeLimb(
        new THREE.Vector3(0.055, 0.22, 0),
        new THREE.Vector3(0.07, -0.18, 0),
        0.045
    );

    // Foot markers.
    const footGeometry = new THREE.BoxGeometry(0.09, 0.035, 0.15);

    for (const x of [-0.07, 0.07]) {
        const foot = new THREE.Mesh(footGeometry, jointMaterial);
        foot.position.set(x, -0.19, 0.035);
        person.add(foot);
    }

    return person;
}

export default function SpatialPreview({
    point,
    workspaceDepthCm,
    horizontalFovDeg,
    focalLengthPx,
    imageWidth,
    imageAspectRatio,
    sceneObjects,
    selectedObjectId,
    hoveredObjectIds,
    grabbedObjectId,
    handPoints,
    personDepthRef,
    showPersonReference = false,
    active = true,
}: SpatialPreviewProps) {
    const activeRef = useRef(active);
    const mountRef = useRef<HTMLDivElement>(null);
    const objectsRef = useRef<PreviewObjects | null>(null);

    const [renderError, setRenderError] = useState("");
    // Live data for the diagnostic 3D scene.
    const sceneObjectsInputRef = useRef(sceneObjects);
    const selectedObjectIdInputRef = useRef(selectedObjectId);
    const hoveredObjectIdsInputRef = useRef(hoveredObjectIds);
    const grabbedObjectIdInputRef = useRef(grabbedObjectId);
    const handPointsInputRef = useRef(handPoints);

    useEffect(() => {
        activeRef.current = active;
        sceneObjectsInputRef.current = sceneObjects;
        selectedObjectIdInputRef.current = selectedObjectId;
        hoveredObjectIdsInputRef.current = hoveredObjectIds;
        grabbedObjectIdInputRef.current = grabbedObjectId;
        handPointsInputRef.current = handPoints;
    }, [
        sceneObjects,
        selectedObjectId,
        hoveredObjectIds,
        grabbedObjectId,
        handPoints,
        active,
        personDepthRef,
    ]);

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

        // The person mannequin is an opt-in experimental reference only.
        // The default 3D workspace contains spatial objects and hand markers.
        const personReference = showPersonReference
            ? createPersonReference()
            : null;

        if (personReference) {
            personReference.position.set(0, -0.35, workspaceCenterZ);
            scene.add(personReference);
        }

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
            scene,

            marker,

            trailGeometry,
            trailPositions,
            trailCount: 0,

            lastPoint: null,
            lastAppendTime: 0,

            sceneObjectVisuals: new Map(),
            handMarkers: new Map(),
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

            // FIX: skip all scene sync and GPU work while the window is hidden.
            if (!activeRef.current) return;

            const runtime = objectsRef.current;

            if (runtime) {
                // Synchronize all 3D objects.
                syncPreviewSceneObjects(
                    runtime,
                    sceneObjectsInputRef.current,
                    selectedObjectIdInputRef.current,
                    hoveredObjectIdsInputRef.current,
                    grabbedObjectIdInputRef.current
                );

                // Synchronize both tracked hand positions.
                syncPreviewHandMarkers(
                    runtime,
                    handPointsInputRef.current
                );

                if (personReference) {
                    const estimate = personDepthRef.current;

                    if (
                        estimate &&
                        performance.now() - estimate.timestamp < 2500 &&
                        estimate.confidence >= 0.25
                    ) {
                        personReference.position.z =
                            0.20 + estimate.relativeDepth * (maxDepth - 0.20);
                    } else {
                        personReference.position.z = workspaceCenterZ;
                    }
                }
            }

            controls.update();
            renderer.render(scene, camera);
        };

        animate();

        return () => {
            cancelAnimationFrame(animationId);
            resizeObserver.disconnect();

            // Remove and dispose scene-object visual copies.
            for (const visual of objectsRef.current?.sceneObjectVisuals.values() ?? []) {
                scene.remove(visual.root);
                scene.remove(visual.outline);

                visual.dispose();
            }

            // Remove hand-coordinate markers.
            for (const marker of objectsRef.current?.handMarkers.values() ?? []) {
                scene.remove(marker);

                marker.geometry.dispose();
                marker.material.dispose();
            }

            objectsRef.current?.sceneObjectVisuals.clear();
            objectsRef.current?.handMarkers.clear();

            controls.dispose();

            if (personReference) {
                personReference.traverse((child) => {
                    if (child instanceof THREE.Mesh) {
                        child.geometry.dispose();

                        const materials = Array.isArray(child.material)
                            ? child.material
                            : [child.material];

                        materials.forEach((material) => material.dispose());
                    }
                });

                scene.remove(personReference);
            }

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
        personDepthRef,
        showPersonReference,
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
            <div className="spatial-stage">
                <div ref={mountRef} className="spatial-preview-canvas" />
                <button type="button" className="clear-workspace-button" onClick={clearWorkspace}
                    title="Clear the fingertip movement trail">
                    Clear
                </button>
            </div>

            {renderError && <p className="error-message">{renderError}</p>}

            <div className="hand-readout">
                {["Hand 1", "Hand 2"].map((label) => {
                    const hand = handPoints.find((h) => h.label === label);
                    return (
                        <div key={label}>
                            <strong style={{ color: hand?.color }}>{label}</strong>
                            {(["x", "y", "z"] as const).map((axis) => (
                                <span key={axis}>
                                    <b className={`axis-${axis}`}>{axis.toUpperCase()}</b>
                                    {hand ? hand.point[axis].toFixed(3) : "--"}
                                </span>
                            ))}
                        </div>
                    );
                })}
            </div>
        </section>
    );
}
