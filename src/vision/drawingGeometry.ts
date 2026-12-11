
import * as THREE from "three";

/**
 * A piecewise-linear curve.
 *
 * Unlike Catmull-Rom, this preserves the exact corners of
 * rectangles, squares, triangles and other geometric outlines.
 */
class DrawingPolylineCurve
    extends THREE.Curve<THREE.Vector3> {

    private readonly points: THREE.Vector3[];

    constructor(
        points: THREE.Vector3[]
    ) {
        super();
        this.points = points;
    }

    // TubeGeometry normally samples by arc length, which skips vertices and
    // cuts the corners off rectangles and triangles. Sample by vertex instead.
    getPointAt(
        u: number,
        target = new THREE.Vector3()
    ): THREE.Vector3 {
        return this.getPoint(u, target);
    }

    getTangentAt(
        u: number,
        target = new THREE.Vector3()
    ): THREE.Vector3 {
        return this.getTangent(u, target);
    }

    getPoint(
        t: number,
        target = new THREE.Vector3()
    ): THREE.Vector3 {
        const lastIndex = this.points.length - 1;

        const scaled = Math.max(
            0,
            Math.min(1, t)
        ) * lastIndex;

        const index = Math.min(
            Math.floor(scaled),
            lastIndex - 1
        );

        const fraction = t >= 1
            ? 1
            : scaled - index;

        return target.copy(this.points[index]).lerp(
            this.points[index + 1],
            fraction
        );
    }
}

/**
 * Creates a real 3D tubular representation of a drawing segment.
 *
 * thicknessMeters is the full diameter, not the radius.
 */
export function createDrawingTubeGeometry(
    points: THREE.Vector3[],
    thicknessMeters: number
): THREE.TubeGeometry | null {
    if (points.length < 2) return null;

    const radius = THREE.MathUtils.clamp(
        thicknessMeters / 2,
        0.00025,
        0.01
    );

    const curve = new DrawingPolylineCurve(points);

    // More geometry for longer strokes, with a hard ceiling
    // to keep GPU resource use reasonable.
    const tubularSegments = Math.min(
        2000,
        // A whole number of steps per edge, so every vertex is sampled.
        (points.length - 1) *
        Math.max(2, Math.ceil(8 / (points.length - 1)))
    );

    return new THREE.TubeGeometry(
        curve,
        tubularSegments,
        radius,
        6,
        false
    );
}
