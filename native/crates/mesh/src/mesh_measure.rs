// SPDX-License-Identifier: CC0-1.0
//! Source-bound displayed area, tessellation and float32-weighted surface centroid.
use crate::{
    budget::Budget,
    errors::Error,
    mesh_input::{MeshInput, displayed_area},
};

/// Surface measurements of a captured face set.
pub struct Measure {
    /// Area as Blender displays it for the faces' polygons.
    pub displayed: f64,
    /// Area of the faces' tessellated triangles.
    pub area: f64,
    /// Area-weighted centroid of the tessellated surface.
    pub center: [f64; 3],
}

pub fn surface(mesh: &MeshInput, faces: &[usize], budget: &Budget) -> Result<Measure, Error> {
    let point = |v: usize| -> [f64; 3] { mesh.point(v).map(f64::from) };
    let mut displayed = 0.0;
    let mut anchor = usize::MAX;
    let mut triangles = Vec::new();
    for &face in faces {
        budget.check()?;
        let corners = mesh.topology.face_vertices(face);
        let points: Vec<crate::Point> = corners
            .iter()
            .map(|&v| point(v as usize).map(|x| x as f32))
            .collect();
        triangles.extend(
            crate::tessellation::polygon_checked(&points, &|| budget.check())?
                .into_iter()
                .map(|triangle| triangle.map(|i| corners[i] as usize)),
        );
        anchor = anchor.min(corners.iter().map(|&v| v as usize).min().unwrap_or(anchor));
        displayed += f64::from(displayed_area(&mesh.positions, corners));
    }
    let anchor = point(anchor);
    let mut weighted = [0.0f32; 3];
    let mut area = 0.0;
    for triangle in triangles {
        budget.check()?;
        let [a, b, c] = std::array::from_fn::<_, 3, _>(|i| point(triangle[i]));
        let ab: [f32; 3] = std::array::from_fn(|i| (b[i] - a[i]) as f32);
        let ac: [f32; 3] = std::array::from_fn(|i| (c[i] - a[i]) as f32);
        let cross: [f32; 3] = std::array::from_fn(|i| {
            ab[(i + 1) % 3] * ac[(i + 2) % 3] - ab[(i + 2) % 3] * ac[(i + 1) % 3]
        });
        let weight = cross
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt()
            * 0.5;
        area += weight;
        for i in 0..3 {
            weighted[i] += (((a[i] - anchor[i]) as f32 + (b[i] - anchor[i]) as f32)
                + (c[i] - anchor[i]) as f32)
                * (weight / 3.0) as f32;
        }
    }
    let center: [f64; 3] = std::array::from_fn(|i| {
        if area > 0.0 {
            f64::from(anchor[i] as f32 + weighted[i] * (1.0f32 / area as f32))
        } else {
            0.0
        }
    });
    if !displayed.is_finite() || !area.is_finite() || center.iter().any(|x| !x.is_finite()) {
        return Err(Error::Solve {
            message: "The selected patch has no measurable surface area.",
            reasons: 0,
        });
    }
    Ok(Measure {
        displayed,
        area,
        center,
    })
}
