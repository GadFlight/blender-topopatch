// SPDX-License-Identifier: CC0-1.0
//! Corner conditioning of a fill and of its faces.
use crate::Point64;
use crate::vector::{cross, dot, sub};

/// Corner conditioning of a fill: area-weighted mean and worst corner condition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub mean: f64,
    pub worst: f64,
}

/// One face's worst corner condition and mean corner area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceShape {
    pub condition: f64,
    pub area: f64,
}

pub fn distorted_face(mesh: &crate::mesh_input::MeshInput, face: usize) -> bool {
    let vertices = mesh.topology.face_vertices(face);
    let point = |i: usize| mesh.point(vertices[i] as usize).map(f64::from);
    (0..vertices.len()).any(|i| {
        let center = point(i);
        let u = sub(point((i + vertices.len() - 1) % vertices.len()), center);
        let v = sub(point((i + 1) % vertices.len()), center);
        let squared = dot(u, u) + dot(v, v);
        // Corner condition above five, including a collapsed corner.
        squared == 0. || squared > 10. * dot(cross(u, v), cross(u, v)).sqrt()
    })
}

pub fn face_shape(points: &[Point64], face: &[usize]) -> FaceShape {
    let (mut condition, mut area) = (0_f64, 0.);
    for i in 0..face.len() {
        let u = sub(
            points[face[(i + face.len() - 1) % face.len()]],
            points[face[i]],
        );
        let v = sub(points[face[(i + 1) % face.len()]], points[face[i]]);
        let (uu, vv, uv) = (dot(u, u), dot(v, v), dot(u, v));
        let cross = (uu * vv - uv * uv).max(0.).sqrt();
        let squared = uu + vv;
        condition = condition.max(if squared > 0. {
            (squared / (2. * cross).max(squared * 1e-15)).max(1.)
        } else {
            1e15
        });
        area += cross / face.len() as f64;
    }
    FaceShape { condition, area }
}

pub fn polygon_shape_checked<E>(
    points: &[Point64],
    faces: &[Vec<usize>],
    check: &dyn Fn() -> Result<(), E>,
) -> Result<Shape, E> {
    check()?;
    let (mut weighted, mut area_sum, mut worst) = (0., 0., 1_f64);
    for (index, face) in faces.iter().enumerate() {
        if index % 256 == 0 {
            check()?;
        }
        let face = face_shape(points, face);
        weighted += face.area * face.condition;
        area_sum += face.area;
        worst = worst.max(face.condition);
    }
    check()?;
    Ok(Shape {
        mean: if area_sum > 0. {
            weighted / area_sum
        } else {
            worst
        },
        worst,
    })
}
