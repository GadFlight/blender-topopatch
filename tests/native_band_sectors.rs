// SPDX-License-Identifier: CC0-1.0
use _analysis::band_build::band_sectors::*;
use _analysis::{budget::Budget, mesh_input::MeshInput};
use std::collections::HashSet;
/// A curved annulus between a 12-vertex inner rim and a 48-vertex outer rim, with a
/// 24-vertex ring between them, triangulated by walking adjacent rings in angle order.
fn unequal_annulus() -> Annulus {
    let counts = [12, 24, 48];
    let starts = [0, 12, 36];
    let mut points = Vec::new();
    for (ring, &n) in counts.iter().enumerate() {
        let radius = 1. + 1.5 * ring as f64;
        for i in 0..n {
            let angle = (i as f64 + 0.5 * (ring % 2) as f64) / n as f64 * std::f64::consts::TAU;
            let (s, c) = angle.sin_cos();
            points.push([radius * c, radius * s, 0.08 * radius * radius].map(|x| x as f32));
        }
    }
    let mut faces = Vec::new();
    for ring in 0..2 {
        let (inner, outer) = (counts[ring], counts[ring + 1]);
        let (a0, b0) = (starts[ring], starts[ring + 1]);
        let (mut i, mut j) = (0, 0);
        while i < inner || j < outer {
            let a = |k: usize| a0 + k % inner;
            let b = |k: usize| b0 + k % outer;
            // Advance whichever ring's next vertex comes first in angle.
            let next_inner = (i + 1) as f64 / inner as f64;
            let next_outer = (j + 1) as f64 / outer as f64;
            if j < outer && (i == inner || next_outer <= next_inner) {
                faces.push(vec![a(i), b(j), b(j + 1)]);
                j += 1;
            } else {
                faces.push(vec![a(i), b(j), a(i + 1)]);
                i += 1;
            }
        }
    }
    let face_total = faces.len();
    let mesh = _analysis::splice::from_patch(points, faces).unwrap();
    let face_ids = (0..face_total).collect();
    let rings = vec![(0..12).collect(), (36..84).collect()];
    Annulus {
        mesh,
        rings,
        faces: face_ids,
    }
}

/// A test band: its mesh, the two rims and the selected faces between them.
struct Annulus {
    mesh: MeshInput,
    rings: Vec<Vec<usize>>,
    faces: Vec<usize>,
}

#[test]
fn unequal_rims_divide_into_one_surface_disk_per_cut() {
    let Annulus { mesh, rings, faces } = unequal_annulus();
    let budget = Budget::start(None);
    assert!(_analysis::band_build::sector_rims(&rings));
    let surface = Surface::new(&mesh, &rings, &faces, &[], &budget)
        .unwrap()
        .unwrap();
    for cuts in CUT_COUNTS {
        let routes = surface.routes(&[cuts], &budget).unwrap();
        assert!(!routes.is_empty());
        let mut guided = 0;
        for route in &routes {
            assert_eq!(route.len(), cuts);
            let Some(Guide {
                context: ctx,
                slots,
                ..
            }) = surface
                .guide(route, 0.6, &Default::default(), &budget)
                .unwrap()
            else {
                continue;
            };
            guided += 1;
            assert_eq!(ctx.flags.hidden.faces.len(), slots.len());
            for slot in 0..cuts as i32 {
                // Each sector is one disk on the source surface: V - E + F = 1.
                let mine: Vec<_> = (0..slots.len()).filter(|&f| slots[f] == slot).collect();
                assert!(!mine.is_empty(), "sector {slot} is empty");
                let vertices: HashSet<_> = mine
                    .iter()
                    .flat_map(|&f| ctx.mesh.topology.face_vertices(f))
                    .copied()
                    .collect();
                let edge_set: HashSet<_> = mine
                    .iter()
                    .flat_map(|&f| {
                        let face: Vec<_> = ctx
                            .mesh
                            .topology
                            .face_vertices(f)
                            .iter()
                            .map(|&v| v as usize)
                            .collect();
                        edges(&face).collect::<Vec<_>>()
                    })
                    .collect();
                assert_eq!(
                    vertices.len() as i64 - edge_set.len() as i64 + mine.len() as i64,
                    1,
                    "sector {slot} is not a disk"
                );
                // Its cells stay on the source surface, which is z = 0.08 r².
                for &v in &vertices {
                    let p = ctx.mesh.point(v as usize);
                    let r2 = f64::from(p[0]).powi(2) + f64::from(p[1]).powi(2);
                    assert!((f64::from(p[2]) - 0.08 * r2).abs() < 0.08, "{p:?}");
                }
            }
        }
        assert!(guided > 0, "no {cuts}-cut route set divided the band");
    }
}
