
import { useEffect, useRef } from "react";
import * as THREE from "three";
import {
    FilesetResolver,
    ImageSegmenter,
} from "@mediapipe/tasks-vision";

import {
    createDrawingTubeGeometry,
} from "./drawingGeometry";
import type { RefObject } from "react";
import {
    clone as cloneSkeleton,
} from "three/addons/utils/SkeletonUtils.js";

import type { SpatialPoint } from "./spatialMapping";
import type { SpatialSceneObject } from "./spatialScene";

import type {
    SpatialDrawingRuntime,
} from "./spatialDrawing";

import type { ExperimentalFeatures } from "../config/experimentalFeatures";
import type { MutableRefObject } from "react";
import type { WorkspaceMode } from "../types/app.types";
import { createHandSkeletons, createVirtualRoom, disposeObject3D } from "./virtualSpace";
import { getSceneControls, getEffectiveSceneYaw, setEffectiveSceneYaw } from "../state/sceneControls";
import { SCENE_PIVOT_Z, sceneToCamera } from "./sceneTransform";
import { createRotationAxisIndicator } from "./rotationAxisIndicator";
import type {
    DepthFrame,
    PersonDepthEstimate,
} from "./depthEstimation";
import {
    scaleCameraIntrinsics,
    type CameraIntrinsics,
} from "./cameraGeometry";
interface SpatialAROverlayProps {
    videoRef: RefObject<HTMLVideoElement | null>;

    point: SpatialPoint | null;
    enabled: boolean;

    imageWidth: number;
    imageHeight: number;

    focalLengthPx: number | null;

    cameraMatrix?: number[][] | null;
    calibrationImageWidth?: number;
    calibrationImageHeight?: number;

    objects: SpatialSceneObject[];
    drawingRuntimeRef: MutableRefObject<SpatialDrawingRuntime>;
    selectedObjectId: string | null;
    hoveredObjectIds: string[];
    grabbedObjectId: string | null;

    experimentalFeatures: ExperimentalFeatures;
    depthFrameRef: MutableRefObject<DepthFrame | null>;
    personDepthRef: MutableRefObject<PersonDepthEstimate | null>;
    cameraDistortion?: number[] | null;

    // Virtual Space hides the webcam and shows a virtual room + 3D hand skeletons.
    workspaceMode?: WorkspaceMode;
    handSkeletonsRef?: MutableRefObject<Array<SpatialPoint[] | null>>;
}

interface ObjectVisual {
    root: THREE.Group;

    body?: THREE.Mesh<
        THREE.BufferGeometry,
        THREE.Material | THREE.Material[]
    >;

    bodyMaterials?: THREE.Material[];
    faceTextures?: THREE.Texture[];
    drawingGeometryKey?: string;

    edges?: THREE.LineSegments<
        THREE.EdgesGeometry,
        THREE.LineBasicMaterial
    >;

    edgeMaterial?: THREE.LineBasicMaterial;

    // Independent line geometries belonging to a drawing object.
    drawingLines?: THREE.Mesh[];
    drawingMaterials?: THREE.MeshBasicMaterial[];

    modelRoot?: THREE.Object3D;
    outline?: THREE.BoxHelper;
    lockedState?: boolean;
}


const DISTORTION_VERTEX_SHADER = `
    varying vec2 vUv;

    void main() {
        vUv = uv;
        gl_Position = projectionMatrix *
                      modelViewMatrix *
                      vec4(position, 1.0);
    }
`;

const DISTORTION_FRAGMENT_SHADER = `
    uniform sampler2D uSource;
    uniform vec2 uResolution;

    // fx, fy, cx, cy in image pixels.
    uniform vec4 uIntrinsics;
    uniform float uSkew;

    // k1, k2, p1, p2.
    uniform vec4 uDistortion;
    uniform float uK3;

    uniform bool uApplyDistortion;

    varying vec2 vUv;

    void main() {
        if (!uApplyDistortion) {
            gl_FragColor = texture2D(uSource, vUv);
            return;
        }

        float fx = uIntrinsics.x;
        float fy = uIntrinsics.y;
        float cx = uIntrinsics.z;
        float cy = uIntrinsics.w;

        float u = gl_FragCoord.x;
        float v = uResolution.y - gl_FragCoord.y;

        // Output pixel is in the distorted camera image.
        float yd = (v - cy) / fy;
        float xd = (u - cx - uSkew * yd) / fx;

        float x = xd;
        float y = yd;

        float k1 = uDistortion.x;
        float k2 = uDistortion.y;
        float p1 = uDistortion.z;
        float p2 = uDistortion.w;
        float k3 = uK3;

        // Invert radial and tangential distortion.
        // Eight iterations are sufficient for moderate
        // webcam lens distortion.
        for (int i = 0; i < 8; i++) {
            float r2 = x * x + y * y;
            float r4 = r2 * r2;
            float r6 = r4 * r2;

            float radial =
                1.0 +
                k1 * r2 +
                k2 * r4 +
                k3 * r6;

            float deltaX =
                2.0 * p1 * x * y +
                p2 * (r2 + 2.0 * x * x);

            float deltaY =
                p1 * (r2 + 2.0 * y * y) +
                2.0 * p2 * x * y;

            if (abs(radial) < 0.000001) {
                break;
            }

            x = (xd - deltaX) / radial;
            y = (yd - deltaY) / radial;
        }

        // Map the undistorted source point back to pixels.
        float sourceU = fx * x + uSkew * y + cx;
        float sourceV = fy * y + cy;

        vec2 sourceUv = vec2(
            sourceU / uResolution.x,
            1.0 - sourceV / uResolution.y
        );

        // Pixels outside the source image remain transparent.
        if (
            sourceUv.x < 0.0 ||
            sourceUv.x > 1.0 ||
            sourceUv.y < 0.0 ||
            sourceUv.y > 1.0
        ) {
            gl_FragColor = vec4(0.0);
            return;
        }

        gl_FragColor = texture2D(uSource, sourceUv);
    }
`;


function getIntrinsics(
    props: SpatialAROverlayProps
): CameraIntrinsics {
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
            distortion: [0, 0, 0, 0, 0],
        };
    }

    const referenceWidth =
        props.calibrationImageWidth ?? props.imageWidth;

    const referenceHeight =
        props.calibrationImageHeight ?? props.imageHeight;

    return scaleCameraIntrinsics(
        {
            fx: matrix[0][0],
            fy: matrix[1][1],
            skew: matrix[0][1] ?? 0,
            cx: matrix[0][2],
            cy: matrix[1][2],
            distortion: props.cameraDistortion ?? [0, 0, 0, 0, 0],
        },
        referenceWidth,
        referenceHeight,
        props.imageWidth,
        props.imageHeight
    );
}

function configureProjection(
    camera: THREE.Camera,
    width: number,
    height: number,
    intrinsics: ReturnType<typeof getIntrinsics>
) {
    const near = 0.02;
    const far = 10;

    const { fx, fy, skew = 0, cx, cy } = intrinsics;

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

type SavedModelMaterialAppearance = {
    color: THREE.Color | null;
    emissive: THREE.Color | null;
    emissiveIntensity: number | null;
};

const SAVED_MODEL_APPEARANCE_KEY =
    "spatialSketchUnlockedAppearance";

function applyModelLockAppearance(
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
                SAVED_MODEL_APPEARANCE_KEY
            ] as SavedModelMaterialAppearance | undefined;

            if (!saved) {
                saved = {
                    color: color?.clone() ?? null,
                    emissive: standardMaterial?.emissive.clone() ?? null,
                    emissiveIntensity:
                        standardMaterial?.emissiveIntensity ?? null,
                };
                material.userData[SAVED_MODEL_APPEARANCE_KEY] = saved;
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


function createCubeFaceTexture(
    label: string,
    backgroundColor: string
): THREE.CanvasTexture | null {
    const canvas = document.createElement("canvas");

    canvas.width = 256;
    canvas.height = 256;

    const context = canvas.getContext("2d");

    if (!context) return null;

    // Face background.
    context.fillStyle = backgroundColor;

    context.fillRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    // Subtle grid to reveal the face's orientation.
    context.strokeStyle = "rgba(255,255,255,0.16)";
    context.lineWidth = 1;

    for (let x = 0; x <= 256; x += 32) {
        context.beginPath();
        context.moveTo(x, 0);
        context.lineTo(x, 256);
        context.stroke();
    }

    for (let y = 0; y <= 256; y += 32) {
        context.beginPath();
        context.moveTo(0, y);
        context.lineTo(256, y);
        context.stroke();
    }

    // Face border.
    context.strokeStyle = "rgba(255,255,255,0.7)";
    context.lineWidth = 7;

    context.strokeRect(9, 9, 238, 238);

    // Direction label.
    context.fillStyle = "#ffffff";
    context.font = "bold 27px Arial";
    context.textAlign = "center";
    context.textBaseline = "middle";

    context.shadowColor = "rgba(0,0,0,0.55)";
    context.shadowBlur = 8;

    context.fillText(
        label,
        128,
        128
    );

    context.shadowBlur = 0;

    // Orientation marker.
    context.beginPath();

    context.arc(
        128,
        66,
        9,
        0,
        Math.PI * 2
    );

    context.fillStyle = "#ffffff";
    context.fill();

    const texture = new THREE.CanvasTexture(canvas);

    texture.colorSpace = THREE.SRGBColorSpace;

    texture.anisotropy = 2;

    return texture;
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


function createObjectVisual(
    object: SpatialSceneObject
): ObjectVisual {
    const root = new THREE.Group();


    // --------------------------------------------------
    // THICK 3D DRAWING GEOMETRY
    // --------------------------------------------------

    if (
        object.type === "drawing" &&
        object.drawingSegments
    ) {
        const drawingLines: THREE.Mesh[] = [];

        const drawingMaterials: THREE.MeshBasicMaterial[] = [];

        object.drawingSegments.forEach(
            (segment, segmentIndex) => {
                if (segment.length < 2) return;

                const points = segment.map(
                    point =>
                        new THREE.Vector3(
                            -point.x,
                            -point.y,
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
                    depthTest: true,
                    depthWrite: false,
                    side: THREE.DoubleSide,
                });

                const mesh = new THREE.Mesh(
                    geometry,
                    material
                );

                mesh.frustumCulled = false;
                mesh.renderOrder = 10;

                root.add(mesh);

                drawingLines.push(mesh);
                drawingMaterials.push(material);
            }
        );

        return {
            root,
            drawingLines,
            drawingMaterials,
            drawingGeometryKey: getDrawingGeometryKey(object),
        };
    }


    // --------------------------------------------------
    // IMPORTED GLB / GLTF MODEL
    // --------------------------------------------------

    if (object.type === "model" && object.modelScene) {
        const modelRoot = cloneModelScene(
            object.modelScene
        );

        root.add(modelRoot);

        // Imported models retain their original materials.
        // The selection helper has a separate colour treatment.
        const outline = new THREE.BoxHelper(
            modelRoot,
            0xa78bfa
        );

        outline.visible = false;

        return {
            root,
            modelRoot,
            outline,
        };
    }

    // --------------------------------------------------
    // PRIMITIVE GEOMETRY
    // --------------------------------------------------

    const geometry = createPrimitiveGeometry(
        object.type
    );

    let bodyMaterials: THREE.Material[];
    const faceTextures: THREE.Texture[] = [];

    if (object.type === "cube") {
        // BoxGeometry groups:
        // +X, -X, +Y, -Y, +Z, -Z.
        const faces = [
            { label: "RIGHT", color: "#d87942" },
            { label: "LEFT", color: "#557bc3" },
            { label: "TOP", color: "#299b76" },
            { label: "BOTTOM", color: "#a84d80" },
            { label: "FRONT", color: "#167eae" },
            { label: "BACK", color: "#6950a7" },
        ];

        bodyMaterials = faces.map((face) => {
            const texture = createCubeFaceTexture(
                face.label,
                face.color
            );

            if (texture) {
                faceTextures.push(texture);
            }

            return new THREE.MeshStandardMaterial({
                map: texture ?? undefined,
                color: object.color,
                transparent: true,
                opacity: 0.87,
                roughness: 0.65,
                metalness: 0.04,
                side: THREE.DoubleSide,
                depthWrite: false,
            });
        });
    } else {
        // Other primitives use solid shaded materials.
        bodyMaterials = [
            new THREE.MeshStandardMaterial({
                color: object.color,
                transparent: true,
                opacity: 0.88,
                roughness: 0.55,
                metalness: 0.06,
                side: THREE.DoubleSide,
                depthWrite: false,
            }),
        ];
    }

    const body = new THREE.Mesh(
        geometry,
        bodyMaterials
    );

    const edgeGeometry = new THREE.EdgesGeometry(
        geometry
    );

    const edgeMaterial = new THREE.LineBasicMaterial({
        color: object.color,
        transparent: true,
        opacity: 1,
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
        bodyMaterials,
        faceTextures,
        edges,
        edgeMaterial,
    };
}



function disposeVisual(visual: ObjectVisual) {
    if (visual.body) {
        visual.body.geometry.dispose();
    }

    visual.bodyMaterials?.forEach((material) => {
        material.dispose();
    });

    visual.faceTextures?.forEach((texture) => {
        texture.dispose();
    });

    if (visual.edges) {
        visual.edges.geometry.dispose();
    }

    visual.edgeMaterial?.dispose();

    // Dispose drawing geometry and its individual materials.
    visual.drawingLines?.forEach(line => {
        line.geometry.dispose();
    });

    visual.drawingMaterials?.forEach(material => {
        material.dispose();
    });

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


function estimatePersonRelativeDepth(
    confidence: Float32Array,
    maskWidth: number,
    maskHeight: number,
    depthFrame: DepthFrame
): PersonDepthEstimate | null {
    const values: number[] = [];

    const {
        data,
        width,
        height,
        nearIsHigh,
    } = depthFrame;

    // Ignore extreme image borders and focus on the main torso region.
    const xStart = Math.floor(maskWidth * 0.15);
    const xEnd = Math.ceil(maskWidth * 0.85);
    const yStart = Math.floor(maskHeight * 0.10);
    const yEnd = Math.ceil(maskHeight * 0.90);

    for (let y = yStart; y < yEnd; y += 2) {
        for (let x = xStart; x < xEnd; x += 2) {
            const maskIndex = y * maskWidth + x;

            if (confidence[maskIndex] < 0.65) {
                continue;
            }

            const depthX = Math.min(
                width - 1,
                Math.floor((x / maskWidth) * width)
            );

            const depthY = Math.min(
                height - 1,
                Math.floor((y / maskHeight) * height)
            );

            const depthValue =
                data[depthY * width + depthX];

            if (
                Number.isFinite(depthValue) &&
                depthValue >= 0 &&
                depthValue <= 1
            ) {
                values.push(depthValue);
            }
        }
    }

    // Reject estimates based on too few person pixels.
    if (values.length < 80) {
        return null;
    }

    values.sort((a, b) => a - b);

    const median = values[Math.floor(values.length / 2)];

    // Normalize direction so 0 = near and 1 = far.
    const relativeDepth = nearIsHigh
        ? 1 - median
        : median;

    const confidenceScore = Math.min(
        1,
        values.length / 1500
    );

    return {
        relativeDepth,
        sampleCount: values.length,
        confidence: confidenceScore,
        timestamp: performance.now(),
    };
}


export default function SpatialAROverlay({
    videoRef,
    point,
    enabled,
    imageWidth,
    imageHeight,
    focalLengthPx,
    cameraMatrix = null,
    calibrationImageWidth,
    calibrationImageHeight,
    objects,
    drawingRuntimeRef,
    selectedObjectId,
    hoveredObjectIds,
    grabbedObjectId,
    experimentalFeatures,
    depthFrameRef,
    personDepthRef,
    cameraDistortion = null,
    workspaceMode = "camera",
    handSkeletonsRef,
}: SpatialAROverlayProps) {
    const hostRef = useRef<HTMLDivElement>(null);

    // Person occlusion is meaningless when the camera image is hidden.
    const personOcclusionEnabled =
        workspaceMode === "camera" &&
        experimentalFeatures.enabled &&
        experimentalFeatures.personOcclusion;

    const workspaceModeRef = useRef(workspaceMode);

    const segmentationStatusRef = useRef<
        "loading" | "ready" | "unavailable"
    >("loading");

    const objectsRef = useRef(objects);
    const selectedObjectIdRef = useRef(selectedObjectId);
    const hoveredObjectIdsRef = useRef(hoveredObjectIds);
    const grabbedObjectIdRef = useRef(grabbedObjectId);
    const pointRef = useRef(point);

    useEffect(() => {
        workspaceModeRef.current = workspaceMode;
    }, [workspaceMode]);

    const smoothedPersonDepthRef =
        useRef<number | null>(null);

    useEffect(() => {
        objectsRef.current = objects;
    }, [objects]);

    useEffect(() => {
        selectedObjectIdRef.current = selectedObjectId;
    }, [selectedObjectId]);

    useEffect(() => {
        hoveredObjectIdsRef.current = hoveredObjectIds;
    }, [hoveredObjectIds]);

    useEffect(() => {
        grabbedObjectIdRef.current = grabbedObjectId;
    }, [grabbedObjectId]);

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
        let segmenter: ImageSegmenter | null = null;
        let segmentationActive = false;
        let effectActive = true;

        let lastSegmentationAt = 0;
        let lastVideoTime = -1;

        let segmentationMaskCanvas: HTMLCanvasElement | null = null;
        let segmentationMaskContext: CanvasRenderingContext2D | null = null;

        const outputCanvas = document.createElement("canvas");
        const outputContext = outputCanvas.getContext("2d", {
            alpha: true,
        });

        const behindLayerCanvas = document.createElement("canvas");
        const frontLayerCanvas = document.createElement("canvas");

        const behindLayerContext = behindLayerCanvas.getContext("2d");
        const frontLayerContext = frontLayerCanvas.getContext("2d");

        if (!behindLayerContext || !frontLayerContext) {
            return;
        }

        if (!outputContext) return;

        outputCanvas.style.position = "absolute";
        outputCanvas.style.display = "block";
        outputCanvas.style.pointerEvents = "none";
        outputCanvas.style.zIndex = "1";
        outputCanvas.style.transform = "scaleX(-1)";
        outputCanvas.style.transformOrigin = "center center";

        host.appendChild(outputCanvas);

        try {
            renderer = new THREE.WebGLRenderer({
                alpha: true,
                antialias: false,
                premultipliedAlpha: false,
                preserveDrawingBuffer: true,
                powerPreference: "low-power",
            });

            renderer.autoClear = true;
            renderer.setClearColor(0x000000, 0);
            renderer.setClearAlpha(0);
        } catch (error) {
            console.error(
                "Spatial AR WebGL initialization failed:",
                error
            );
            host.removeChild(outputCanvas);
            return;
        }

        renderer.setPixelRatio(
            Math.min(window.devicePixelRatio || 1, 1.5)
        );


        const distortionTarget = new THREE.WebGLRenderTarget(
            1,
            1,
            {
                format: THREE.RGBAFormat,
                type: THREE.UnsignedByteType,
                minFilter: THREE.LinearFilter,
                magFilter: THREE.LinearFilter,
                depthBuffer: true,
                stencilBuffer: false,
            }
        );

        distortionTarget.texture.generateMipmaps = false;

        const distortionScene = new THREE.Scene();

        const distortionCamera = new THREE.OrthographicCamera(
            -1, 1, 1, -1, 0, 1
        );

        const distortionMaterial = new THREE.ShaderMaterial({
            vertexShader: DISTORTION_VERTEX_SHADER,
            fragmentShader: DISTORTION_FRAGMENT_SHADER,

            uniforms: {
                uSource: {
                    value: distortionTarget.texture,
                },

                uResolution: {
                    value: new THREE.Vector2(imageWidth, imageHeight),
                },

                uIntrinsics: {
                    value: new THREE.Vector4(
                        imageWidth,
                        imageWidth,
                        imageWidth / 2,
                        imageHeight / 2
                    ),
                },

                uSkew: { value: 0 },

                uDistortion: {
                    value: new THREE.Vector4(0, 0, 0, 0),
                },

                uK3: { value: 0 },
                uApplyDistortion: { value: false },
            },

            transparent: true,
            depthTest: false,
            depthWrite: false,
            toneMapped: false,
        });

        const distortionQuad = new THREE.Mesh(
            new THREE.PlaneGeometry(2, 2),
            distortionMaterial
        );

        distortionScene.add(distortionQuad);

        const cameraIntrinsics = getIntrinsics({
            point: null,
            enabled: true,
            videoRef,
            imageWidth,
            imageHeight,
            depthFrameRef,
            personDepthRef,
            focalLengthPx,
            cameraMatrix,
            calibrationImageWidth,
            calibrationImageHeight,
            cameraDistortion,
            drawingRuntimeRef,
            objects: [],
            selectedObjectId: null,
            hoveredObjectIds: [],
            grabbedObjectId: null,
            experimentalFeatures: {
                enabled: false,
                personOcclusion: false,
                personReference: false,
                depthPreview: false,
                depthOcclusion: false,
                calibratedTracking: false,
            },
        });

        const coefficients = cameraIntrinsics.distortion ?? [];

        const hasDistortion = coefficients.some(
            (value) => Number.isFinite(value) && Math.abs(value) > 1e-8
        );

        distortionMaterial.uniforms.uIntrinsics.value.set(
            cameraIntrinsics.fx,
            cameraIntrinsics.fy,
            cameraIntrinsics.cx,
            cameraIntrinsics.cy
        );

        distortionMaterial.uniforms.uSkew.value =
            cameraIntrinsics.skew ?? 0;


        const updateDistortionIntrinsics = () => {
            const scaleX = outputCanvas.width / imageWidth;
            const scaleY = outputCanvas.height / imageHeight;

            distortionMaterial.uniforms.uIntrinsics.value.set(
                cameraIntrinsics.fx * scaleX,
                cameraIntrinsics.fy * scaleY,
                cameraIntrinsics.cx * scaleX,
                cameraIntrinsics.cy * scaleY
            );

            distortionMaterial.uniforms.uSkew.value =
                (cameraIntrinsics.skew ?? 0) * scaleX;

            distortionMaterial.uniforms.uResolution.value.set(
                outputCanvas.width,
                outputCanvas.height
            );
        };


        distortionMaterial.uniforms.uDistortion.value.set(
            coefficients[0] ?? 0,
            coefficients[1] ?? 0,
            coefficients[2] ?? 0,
            coefficients[3] ?? 0
        );

        distortionMaterial.uniforms.uK3.value =
            coefficients[4] ?? 0;

        distortionMaterial.uniforms.uApplyDistortion.value =
            hasDistortion;


        const initializeSegmentation = async () => {
            try {
                const vision = await FilesetResolver.forVisionTasks(
                    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm"
                );

                const initializedSegmenter =
                    await ImageSegmenter.createFromOptions(
                        vision,
                        {
                            baseOptions: {
                                modelAssetPath:
                                    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
                                delegate: "GPU",
                            },

                            runningMode: "VIDEO",
                            outputCategoryMask: false,
                            outputConfidenceMasks: true,
                        }
                    );

                if (!effectActive || !host.isConnected) {
                    initializedSegmenter.close();
                    return;
                }

                segmenter = initializedSegmenter;
                segmentationActive = true;

                segmentationStatusRef.current = "ready";

                console.info(
                    "[SpatialSketch] Person segmentation initialized."
                );
            } catch (error) {
                if (effectActive) {
                    segmentationStatusRef.current = "unavailable";
                }

                console.warn(
                    "[SpatialSketch] Person segmentation unavailable. Rendering without real-world occlusion.",
                    error
                );
            }
        };

        if (personOcclusionEnabled) {
            void initializeSegmentation();
        } else {
            segmentationStatusRef.current = "unavailable";
        }

        const updateSegmentationMask = (
            video: HTMLVideoElement,
            timestamp: number
        ) => {
            if (
                !segmenter ||
                !segmentationActive ||
                video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
                video.currentTime === lastVideoTime ||
                timestamp - lastSegmentationAt < 100
            ) {
                return;
            }

            lastVideoTime = video.currentTime;
            lastSegmentationAt = timestamp;

            try {
                segmenter.segmentForVideo(
                    video,
                    timestamp,
                    (result) => {
                        const mask = result.confidenceMasks?.[0];

                        if (!mask) return;

                        const maskWidth = mask.width;
                        const maskHeight = mask.height;

                        const confidence = mask.getAsFloat32Array();

                        const depthFrame = depthFrameRef.current;

                        if (
                            depthFrame &&
                            performance.now() - depthFrame.timestamp < 2500
                        ) {
                            const estimate = estimatePersonRelativeDepth(
                                confidence,
                                mask.width,
                                mask.height,
                                depthFrame
                            );

                            if (estimate) {
                                const previous = smoothedPersonDepthRef.current;

                                const alpha = 0.25;

                                const smoothed =
                                    previous === null
                                        ? estimate.relativeDepth
                                        : alpha * estimate.relativeDepth +
                                        (1 - alpha) * previous;

                                smoothedPersonDepthRef.current = smoothed;

                                personDepthRef.current = {
                                    ...estimate,
                                    relativeDepth: smoothed,
                                };
                            }
                        }

                        if (
                            !segmentationMaskCanvas ||
                            segmentationMaskCanvas.width !== maskWidth ||
                            segmentationMaskCanvas.height !== maskHeight
                        ) {
                            segmentationMaskCanvas =
                                document.createElement("canvas");

                            segmentationMaskCanvas.width = maskWidth;
                            segmentationMaskCanvas.height = maskHeight;

                            segmentationMaskContext =
                                segmentationMaskCanvas.getContext("2d", {
                                    willReadFrequently: true,
                                });
                        }

                        if (!segmentationMaskContext) {
                            mask.close();
                            return;
                        }

                        const imageData =
                            segmentationMaskContext.createImageData(
                                maskWidth,
                                maskHeight
                            );

                        for (let i = 0; i < confidence.length; i++) {
                            const alpha = Math.max(
                                0,
                                Math.min(
                                    1,
                                    (confidence[i] - 0.35) / 0.35
                                )
                            );

                            const pixelIndex = i * 4;

                            imageData.data[pixelIndex] = 0;
                            imageData.data[pixelIndex + 1] = 0;
                            imageData.data[pixelIndex + 2] = 0;

                            imageData.data[pixelIndex + 3] =
                                Math.round(alpha * 255);
                        }

                        segmentationMaskContext.putImageData(
                            imageData,
                            0,
                            0
                        );

                        mask.close();
                    }
                );
            } catch (error) {
                console.warn(
                    "[SpatialSketch] Segmentation frame failed:",
                    error
                );
            }
        };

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

        // Objects in this group are rendered first and masked by the person.
        const behindPersonGroup = new THREE.Group();
        behindPersonGroup.name = "BehindPersonObjects";

        // Objects in this group are rendered after the person mask.
        const frontPersonGroup = new THREE.Group();
        frontPersonGroup.name = "FrontPersonObjects";

        cameraSpace.add(behindPersonGroup);
        cameraSpace.add(frontPersonGroup);

        // Virtual Space (see virtualSpace.ts): room in the behind layer so
        // objects draw over it; skeletons in the front layer.
        const virtualRoom = createVirtualRoom();
        virtualRoom.visible = false;
        behindPersonGroup.add(virtualRoom);
        // Hand skeleton is camera-tracked, so it lives in an unrotated group.
        const handGroup = new THREE.Group();
        handGroup.name = "HandSkeletons";
        cameraSpace.add(handGroup);
        const handSkeletons = createHandSkeletons(handGroup);

        const syncVirtualSpace = () => {
            const virtual = workspaceModeRef.current === "virtual";
            virtualRoom.visible = virtual;
            handSkeletons.sync(handSkeletonsRef?.current ?? [], virtual);
        };

        // Scene rotation (yaw only) around the room centre, plus the
        // dotted rotation-axis indicator.
        const ROOM_CENTER_Z = SCENE_PIVOT_Z;
        let smoothedYaw = getEffectiveSceneYaw();
        const applySceneRotation = () => {
            // Smooth toward the target, then publish the exact yaw used by the renderer.
            smoothedYaw += (getSceneControls().yaw - smoothedYaw) * 0.25;
            setEffectiveSceneYaw(smoothedYaw);
            const theta = THREE.MathUtils.degToRad(smoothedYaw);
            for (const group of [behindPersonGroup, frontPersonGroup]) {
                group.rotation.y = theta;
                group.position.set(
                    -ROOM_CENTER_Z * Math.sin(theta),
                    0,
                    ROOM_CENTER_Z * (1 - Math.cos(theta))
                );
            }
            scene.updateMatrixWorld(true);
        };
        const axisIndicator = createRotationAxisIndicator(scene);

        const camera = new THREE.Camera();

        configureProjection(
            camera,
            imageWidth,
            imageHeight,
            getIntrinsics({
                point: null,
                enabled: true,
                videoRef,
                imageWidth,
                imageHeight,
                depthFrameRef,
                personDepthRef,
                focalLengthPx,
                cameraMatrix,
                calibrationImageWidth,
                calibrationImageHeight,
                drawingRuntimeRef,
                objects: [],
                selectedObjectId: null,
                hoveredObjectIds: hoveredObjectIdsRef.current,
                grabbedObjectId: null,
                experimentalFeatures: {
                    enabled: false,
                    personOcclusion: false,
                    personReference: false,
                    depthPreview: false,
                    depthOcclusion: false,
                    calibratedTracking: false,

                },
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

        // The fingertip is camera-relative and must not rotate with scene objects.
        handGroup.add(marker);

        const visuals = new Map<string, ObjectVisual>();


        // --------------------------------------------------
        // 3D DRAWING VISUALS
        // --------------------------------------------------

        interface DrawingVisual {
            lines: THREE.Mesh[];
            revision: number;
            // Per line: index where the rebuilt tail starts, plus frozen chunks.
            tails: { start: number; frozen: THREE.Mesh[]; first?: SpatialPoint; pivot?: SpatialPoint }[];
        }

        // Points per frozen chunk of a growing stroke. Only the tail after the
        // last chunk is rebuilt per update, so cost no longer grows with length.
        const ACTIVE_CHUNK_POINTS = 48;
        const toDrawingVector = (point: { x: number; y: number; z: number }) =>
            new THREE.Vector3(-point.x, -point.y, point.z);

        const drawingVisuals =
            new Map<string, DrawingVisual>();

        const createDrawingLine = (
            points: Array<{ x: number; y: number; z: number }>,
            color: string,
            thickness: number
        ) => {
            // Same tube geometry as committed objects, so a stroke keeps
            // its thickness before and after leaving Drawing Mode.
            const geometry = createDrawingTubeGeometry(
                points.map(
                    point =>
                        new THREE.Vector3(-point.x, -point.y, point.z)
                ),
                thickness
            )!;

            const material = new THREE.MeshBasicMaterial({
                color,
                transparent: true,
                opacity: 0.96,
                depthTest: true,
                depthWrite: false,
            });

            const line = new THREE.Mesh(
                geometry,
                material
            );

            line.frustumCulled = false;
            line.renderOrder = 10;

            frontPersonGroup.add(line);

            return line;
        };

        const disposeDrawingVisual = (
            visual: DrawingVisual
        ) => {
            visual.tails.forEach(tail => tail.frozen.forEach(chunk => {
                chunk.parent?.remove(chunk);
                chunk.geometry.dispose(); // material is shared with the line
            }));

            visual.lines.forEach(line => {
                line.parent?.remove(line);
                line.geometry.dispose();

                const material = line.material;

                if (Array.isArray(material)) {
                    material.forEach(item => item.dispose());
                } else {
                    material.dispose();
                }
            });
        };

        const syncDrawingVisuals = () => {
            const runtime = drawingRuntimeRef.current;

            const currentDrawings = runtime.active
                ? [...runtime.drawings, runtime.active]
                : runtime.drawings;

            const currentIds = new Set(
                currentDrawings.map(drawing => drawing.id)
            );

            for (const drawing of currentDrawings) {
                const segments = drawing.segments.filter(
                    segment => segment.length >= 2
                );

                let visual = drawingVisuals.get(drawing.id);

                // Create new geometry.
                if (
                    !visual ||
                    visual.lines.length !== segments.length
                ) {
                    if (visual) {
                        disposeDrawingVisual(visual);
                    }

                    visual = {
                        lines: segments.map(segment =>
                            createDrawingLine(
                                segment,
                                drawing.color,
                                drawing.thickness
                            )
                        ),
                        revision: drawing.revision,
                        tails: segments.map(() => ({ start: 0, frozen: [] })),
                    };

                    drawingVisuals.set(drawing.id, visual);

                    continue;
                }

                // Update an active stroke without creating
                // a new Three.js object every frame.
                if (visual.revision !== drawing.revision) {
                    segments.forEach((segment, index) => {
                        const line = visual!.lines[index];
                        const tail = visual!.tails[index];

                        // FIX: shapes (circle, ellipse, ...) regenerate every point on each
                        // update, so frozen chunks are only reused while the stroke's
                        // prefix is unchanged; otherwise rebuild (was drawing arcs).
                        const same = (a?: SpatialPoint, b?: SpatialPoint) =>
                            Boolean(a && b && a.x === b.x && a.y === b.y && a.z === b.z);
                        if (
                            segment.length < tail.start + 2 ||
                            (tail.start > 0 && (
                                !same(segment[0], tail.first) ||
                                !same(segment[tail.start], tail.pivot)
                            ))
                        ) {
                            tail.frozen.forEach(chunk => {
                                chunk.parent?.remove(chunk);
                                chunk.geometry.dispose();
                            });
                            tail.frozen = [];
                            tail.start = 0;
                        }

                        // PERF: freeze full chunks once; they are never rebuilt.
                        while (segment.length - tail.start > ACTIVE_CHUNK_POINTS + 1) {
                            const end = tail.start + ACTIVE_CHUNK_POINTS;
                            const geometry = createDrawingTubeGeometry(
                                segment.slice(tail.start, end + 1).map(toDrawingVector),
                                drawing.thickness
                            );
                            if (geometry) {
                                const chunk = new THREE.Mesh(geometry, line.material);
                                chunk.frustumCulled = false;
                                chunk.renderOrder = line.renderOrder;
                                line.parent?.add(chunk);
                                tail.frozen.push(chunk);
                            }
                            tail.start = end;
                            tail.first = { ...segment[0] };
                            tail.pivot = { ...segment[end] };
                        }

                        const tailGeometry = createDrawingTubeGeometry(
                            segment.slice(tail.start).map(toDrawingVector),
                            drawing.thickness
                        );

                        if (tailGeometry) {
                            line.geometry.dispose();
                            line.geometry = tailGeometry;
                        }
                    });

                    visual.revision = drawing.revision;
                }
            }

            // Dispose erased drawings.
            for (const [id, visual] of drawingVisuals) {
                if (!currentIds.has(id)) {
                    disposeDrawingVisual(visual);
                    drawingVisuals.delete(id);
                }
            }
        };

        const syncSceneObjects = () => {
            const currentObjects = objectsRef.current;
            const currentIds = new Set<string>();

            for (const object of currentObjects) {
                currentIds.add(object.id);

                let visual = visuals.get(object.id);

                // Rebuild tube geometry when line thickness changes.
                if (
                    visual &&
                    object.type === "drawing" &&
                    visual.drawingGeometryKey !== getDrawingGeometryKey(object)
                ) {
                    visual.root.parent?.remove(visual.root);

                    if (visual.outline) {
                        scene.remove(visual.outline);
                    }

                    disposeVisual(visual);

                    visuals.delete(object.id);

                    visual = undefined;
                }

                if (!visual) {
                    visual = createObjectVisual(object);

                    visuals.set(object.id, visual);

                    if (visual.outline) {
                        scene.add(visual.outline);
                    }
                }

                if (
                    visual.modelRoot &&
                    visual.lockedState !== Boolean(object.locked)
                ) {
                    applyModelLockAppearance(
                        visual.modelRoot,
                        Boolean(object.locked)
                    );
                    visual.lockedState = Boolean(object.locked);
                }

                // Automatically classify the object relative to the tracked person depth.
                if (object.personLayerMode !== "manual") {
                    const estimate = personDepthRef.current;

                    const isFresh =
                        estimate !== null &&
                        performance.now() - estimate.timestamp < 2500;

                    if (isFresh && estimate.confidence >= 0.25) {
                        // Relative-depth to workspace-depth approximation.
                        // This is NOT a metric calibration.
                        const nearDepth = 0.20;
                        const farDepth = 3.00;

                        const estimatedPersonDepth =
                            nearDepth +
                            estimate.relativeDepth * (farDepth - nearDepth);

                        const objectDepth = sceneToCamera(object.position).z;
                        const hysteresis = 0.06;

                        if (objectDepth < estimatedPersonDepth - hysteresis) {
                            object.personLayer = "front";
                        } else if (objectDepth > estimatedPersonDepth + hysteresis) {
                            object.personLayer = "behind";
                        }
                    }
                }

                // Reparent the visual into its current rendering pass.
                const targetGroup =
                    object.personLayer === "front"
                        ? frontPersonGroup
                        : behindPersonGroup;

                if (visual.root.parent !== targetGroup) {
                    targetGroup.add(visual.root);
                }

                const selected =
                    object.id === selectedObjectIdRef.current;

                const hovered =
                    hoveredObjectIdsRef.current.includes(object.id);

                const grabbed =
                    object.id === grabbedObjectIdRef.current;

                const interactionColor = object.locked
                    ? "#ef4444"
                    : grabbed
                        ? "#22c55e"
                    : hovered
                        ? "#a3e635"
                        : selected
                            ? "#facc15"
                            : object.type === "model"
                                ? "#a78bfa"
                                : object.color;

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


                if (visual.bodyMaterials) {
                    const emissiveColor = object.locked
                        ? "#7f1d1d"
                        : grabbed
                            ? "#22c55e"
                        : hovered
                            ? "#84cc16"
                            : selected
                                ? "#eab308"
                                : "#000000";

                    const emissiveIntensity = object.locked
                        ? 0.5
                        : grabbed
                            ? 0.42
                        : hovered
                            ? 0.25
                            : selected
                                ? 0.16
                                : 0;

                    visual.bodyMaterials.forEach((material) => {
                        if (material instanceof THREE.MeshStandardMaterial) {
                            material.color.set(
                                object.locked ? "#ef4444" : object.color
                            );

                            material.emissive.set(emissiveColor);
                            material.emissiveIntensity = emissiveIntensity;
                        }
                    });
                }

                if (visual.edgeMaterial) {
                    visual.edgeMaterial.color.set(interactionColor);

                    visual.edgeMaterial.opacity =
                        object.locked || grabbed || hovered || selected ? 1 : 0.85;
                }

                // Highlight all segments when a drawing is selected,
                // hovered or grabbed.
                if (visual.drawingMaterials) {
                    visual.drawingMaterials.forEach((material, index) => {
                        const originalColor =
                            object.drawingSegmentColors?.[index] ??
                            object.color;

                        material.color.set(
                            object.locked || selected || hovered || grabbed
                                ? interactionColor
                                : originalColor
                        );
                    });
                }


                if (visual.modelRoot && visual.outline) {
                    cameraSpace.updateMatrixWorld(true);

                    visual.outline.visible =
                        object.visible &&
                        (object.locked || selected || hovered || grabbed);

                    if (visual.outline.visible) {
                        visual.outline.update();

                        const outlineMaterial = visual.outline.material;

                        outlineMaterial.color.set(interactionColor);
                    }
                }
            }

            // Remove deleted objects and release their GPU resources.
            for (const [id, visual] of visuals) {
                if (!currentIds.has(id)) {
                    visual.root.parent?.remove(visual.root);

                    if (visual.outline) {
                        scene.remove(visual.outline);
                    }

                    disposeVisual(visual);
                    visuals.delete(id);
                }
            }
        };

        const updateOutlinePass = (
            layer: "behind" | "front"
        ) => {
            for (const object of objectsRef.current) {
                const visual = visuals.get(object.id);

                if (!visual?.outline) continue;

                const selected =
                    object.id === selectedObjectIdRef.current;

                const hovered =
                    hoveredObjectIdsRef.current.includes(object.id);

                const grabbed =
                    object.id === grabbedObjectIdRef.current;

                const isInteractive = selected || hovered || grabbed;

                // Locked objects keep a coloured bounding box.
                if (object.locked && !grabbed) {
                    const objectLayerForLock =
                        object.personLayer === "front" ? "front" : "behind";
                    visual.outline.visible =
                        object.visible && objectLayerForLock === layer;
                    if (visual.outline.visible) {
                        visual.outline.update();
                        visual.outline.material.color.set("#f43f5e");
                    }
                    continue;
                }

                const objectLayer =
                    object.personLayer === "front"
                        ? "front"
                        : "behind";

                visual.outline.visible =
                    object.visible &&
                    isInteractive &&
                    objectLayer === layer;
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

            outputCanvas.width = Math.max(
                1,
                Math.round(displayWidth * renderer.getPixelRatio())
            );

            outputCanvas.height = Math.max(
                1,
                Math.round(displayHeight * renderer.getPixelRatio())
            );

            behindLayerCanvas.width = outputCanvas.width;
            behindLayerCanvas.height = outputCanvas.height;

            frontLayerCanvas.width = outputCanvas.width;
            frontLayerCanvas.height = outputCanvas.height;

            distortionTarget.setSize(
                outputCanvas.width,
                outputCanvas.height
            );

            // Keep camera intrinsics and shader pixels
            // in the same coordinate system.
            updateDistortionIntrinsics();

            Object.assign(canvas.style, {
                left: `${left}px`,
                top: `${top}px`,
                width: `${displayWidth}px`,
                height: `${displayHeight}px`,
                visibility: "hidden",
            });

            Object.assign(outputCanvas.style, {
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

        const animate = (timestamp: number) => {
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

            applySceneRotation();

            syncSceneObjects();

            syncVirtualSpace();

            axisIndicator.track(objectsRef.current, visuals, performance.now());

            // Synchronize persistent and currently active 3D drawings.
            syncDrawingVisuals();

            const video = videoRef.current;

            // Keep the segmentation mask updated independently of the
            // virtual-object render passes.
            if (personOcclusionEnabled && video && segmentationActive) {
                updateSegmentationMask(video, timestamp);
            }


            const renderLayer = (
                layer: "behind" | "front",
                targetContext: CanvasRenderingContext2D
            ) => {
                behindPersonGroup.visible = layer === "behind";
                frontPersonGroup.visible = layer === "front";
                handGroup.visible = layer === "front";

                updateOutlinePass(layer);
                axisIndicator.setLayer(layer);

                // Pass 1: Render the 3D scene into a GPU texture.
                renderer.setRenderTarget(distortionTarget);
                renderer.clear(true, true, true);
                renderer.render(scene, camera);

                // Pass 2: Apply lens distortion on the GPU.
                renderer.setRenderTarget(null);
                renderer.clear(true, true, true);

                distortionMaterial.uniforms.uSource.value =
                    distortionTarget.texture;

                renderer.render(
                    distortionScene,
                    distortionCamera
                );

                // Copy the final GPU result into the existing
                // compositing canvas. No CPU pixel-by-pixel warping.
                targetContext.setTransform(1, 0, 0, 1, 0, 0);

                targetContext.clearRect(
                    0,
                    0,
                    targetContext.canvas.width,
                    targetContext.canvas.height
                );

                targetContext.globalCompositeOperation = "copy";

                targetContext.drawImage(
                    renderer.domElement,
                    0,
                    0,
                    targetContext.canvas.width,
                    targetContext.canvas.height
                );

                targetContext.globalCompositeOperation = "source-over";
            };


            // Render each layer into its own snapshot.
            renderLayer("behind", behindLayerContext);
            renderLayer("front", frontLayerContext);

            outputContext.setTransform(1, 0, 0, 1, 0, 0);
            outputContext.clearRect(
                0,
                0,
                outputCanvas.width,
                outputCanvas.height
            );

            // Behind-person objects.
            outputContext.globalCompositeOperation = "source-over";
            outputContext.drawImage(behindLayerCanvas, 0, 0);

            // Remove the behind-person objects wherever the person is detected.
            if (personOcclusionEnabled && segmentationMaskCanvas) {
                outputContext.globalCompositeOperation = "destination-out";

                outputContext.drawImage(
                    segmentationMaskCanvas,
                    0,
                    0,
                    outputCanvas.width,
                    outputCanvas.height
                );
            }

            // Front-person objects must be drawn after masking.
            outputContext.globalCompositeOperation = "source-over";
            outputContext.drawImage(frontLayerCanvas, 0, 0);

            behindPersonGroup.visible = true;
            frontPersonGroup.visible = true;
            handGroup.visible = true;
        };

        animationId = requestAnimationFrame(animate);

        return () => {
            effectActive = false;
            segmentationActive = false;

            cancelAnimationFrame(animationId);
            observer.disconnect();

            // Dispose Virtual Space resources.
            disposeObject3D(virtualRoom);
            axisIndicator.dispose();
            handSkeletons.dispose();

            for (const visual of visuals.values()) {
                visual.root.parent?.remove(visual.root);

                if (visual.outline) {
                    scene.remove(visual.outline);
                }

                disposeVisual(visual);
            }

            for (const visual of drawingVisuals.values()) {
                disposeDrawingVisual(visual);
            }

            drawingVisuals.clear();

            visuals.clear();

            marker.geometry.dispose();
            marker.material.dispose();

            distortionTarget.dispose();

            distortionMaterial.dispose();

            distortionQuad.geometry.dispose();

            renderer.dispose();

            segmenter?.close();
            segmenter = null;

            segmentationMaskCanvas = null;
            segmentationMaskContext = null;

            behindLayerCanvas.width = 0;
            behindLayerCanvas.height = 0;

            frontLayerCanvas.width = 0;
            frontLayerCanvas.height = 0;

            outputContext.clearRect(
                0,
                0,
                outputCanvas.width,
                outputCanvas.height
            );

            if (outputCanvas.parentElement === host) {
                host.removeChild(outputCanvas);
            }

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
        videoRef,
        personOcclusionEnabled,
        depthFrameRef,
        personDepthRef,
        cameraDistortion,
        drawingRuntimeRef,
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
