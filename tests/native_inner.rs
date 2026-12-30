// SPDX-License-Identifier: CC0-1.0
//! Local contraction must retain exterior-face and wire attachment semantics.
use _analysis::Position;
use _analysis::inner::*;
use _analysis::{budget::Budget, mesh_input::MeshInput};
fn ring(side: usize, start: usize, width: usize) -> Vec<usize> {
    let row = |x, y| y * (side + 1) + x;
    (start..start + width)
        .map(|x| row(x, start))
        .chain((start..start + width).map(|y| row(start + width, y)))
        .chain(
            (start + 1..=start + width)
                .rev()
                .map(|x| row(x, start + width)),
        )
        .chain((start + 1..=start + width).rev().map(|y| row(start, y)))
        .collect()
}
struct Rows {
    vertices: Vec<u8>,
    edges: Vec<u8>,
    faces: Vec<u8>,
}
impl Rows {
    fn flags(&self) -> Flags<'_> {
        Flags {
            vertices: &self.vertices,
            edges: &self.edges,
            faces: &self.faces,
        }
    }
}
fn fixture(side: usize, start: usize, width: usize) -> (MeshInput, Rows, Vec<usize>, Vec<usize>) {
    let points = (0..=side)
        .flat_map(|y| (0..=side).map(move |x| [x as f32, y as f32, 0.]))
        .collect();
    let polygons = (0..side)
        .flat_map(|y| {
            (0..side).map(move |x| {
                let v = y * (side + 1) + x;
                vec![v, v + 1, v + side + 2, v + side + 1]
            })
        })
        .collect();
    let mesh = _analysis::splice::from_patch(points, polygons).unwrap();
    let flags = Rows {
        vertices: vec![0; (side + 1).pow(2)],
        edges: vec![0; mesh.topology.edges.len() / 2],
        faces: vec![0; side * side],
    };
    let faces = (start..start + width)
        .flat_map(|y| (start..start + width).map(move |x| y * side + x))
        .collect();
    (mesh, flags, faces, ring(side, start, width))
}

#[test]
fn nested_grid_layers_keep_source_order_and_stop_at_open_boundaries() {
    let budget = Budget::start(None);
    let (mesh, flags, faces, border) = fixture(16, 2, 12);
    let layers = Contraction::new(&mesh, flags.flags(), &faces, &budget)
        .unwrap()
        .layers(&border, &budget)
        .unwrap();
    assert_eq!(
        layers,
        (1..6)
            .map(|depth| ring(16, 2 + depth, 12 - 2 * depth))
            .collect::<Vec<_>>()
    );
    let (mesh, flags, faces, border) = fixture(12, 0, 12);
    assert!(
        Contraction::new(&mesh, flags.flags(), &faces, &budget)
            .unwrap()
            .layers(&border, &budget)
            .unwrap()
            .is_empty()
    );
}

#[test]
#[ignore = "opt-in production-profile contraction timing"]
fn local_contraction_setup_and_layers() {
    let budget = Budget::start(None);
    for side in [32, 512] {
        let start = side / 2 - 6;
        let (mesh, flags, faces, border) = fixture(side, start, 12);
        mesh.prepare_neighborhood(&|| budget.check()).unwrap();
        mesh.topology
            .prepare_edge_faces(&|| budget.check())
            .unwrap();
        let started = std::time::Instant::now();
        for _ in 0..20 {
            let layers = Contraction::new(&mesh, flags.flags(), &faces, &budget)
                .unwrap()
                .layers(&border, &budget)
                .unwrap();
            assert_eq!(layers.len(), 5);
            std::hint::black_box(layers);
        }
        eprintln!(
            "contraction source_faces={} patch_faces=144 runs=20 elapsed_ms={:.4}",
            side * side,
            started.elapsed().as_secs_f64() * 1000.
        );
    }
}

#[test]
fn attachment_and_visibility_controls() {
    let budget = Budget::start(None);
    for kind in ["hole", "hidden_face", "hidden_edge", "wire"] {
        let (mut mesh, mut flags, mut faces, border) = fixture(8, 1, 6);
        if kind == "hole" {
            faces.retain(|&f| f != 3 * 8 + 3);
        }
        if kind == "hidden_face" {
            flags.faces[3 * 8 + 3] = 1;
        }
        if kind == "hidden_edge" {
            let edge = mesh
                .topology
                .edges
                .as_chunks::<2>()
                .0
                .iter()
                .position(|ends| ends.contains(&(2 * 9 + 2)) && ends.contains(&(2 * 9 + 3)))
                .unwrap();
            flags.edges[edge] = 1;
        }
        if kind == "wire" {
            let mut points = mesh.positions.as_ref().clone();
            let added = (points.len() / 3) as i32;
            points.extend([-10., -10., 0.]);
            let mut edges = mesh.topology.edges.clone();
            edges.extend([3 * 9 + 3, added]);
            mesh = MeshInput::from_owned(
                points,
                edges,
                mesh.topology.offsets.clone(),
                mesh.topology.corners.clone(),
                mesh.topology.corner_edges.clone(),
            )
            .unwrap();
            flags.vertices.push(0);
            flags.edges.push(0);
        }
        let layers = Contraction::new(&mesh, flags.flags(), &faces, &budget)
            .unwrap()
            .layers(&border, &budget)
            .unwrap();
        assert!(layers.is_empty(), "{kind}: {layers:?}");
    }
}

#[test]
fn source_pinning_reads_hidden_rows_beside_the_selection() {
    let budget = Budget::start(None);
    let side = 8;
    let hole = 3 * side + 3;
    let corners = [3 * 9 + 3, 3 * 9 + 4, 4 * 9 + 3, 4 * 9 + 4];
    let flagged = 5 * 9 + 5;
    let (mesh, mut flags, mut faces, border) = fixture(side, 1, 6);
    // The hole's face exists and is hidden, so its edges keep two owners: only the
    // hidden-face rule can pin its corners. One other interior vertex is hidden itself.
    faces.retain(|&f| f != hole);
    flags.faces[hole] = 1;
    flags.vertices[flagged] = 1;
    let fixed: Vec<Position> = border
        .iter()
        .map(|&v| Position::new(v, mesh.point(v)))
        .collect();
    let movable = |pin_source| {
        prepare(
            &mesh,
            flags.flags(),
            &faces,
            &border,
            fixed.clone(),
            pin_source,
            &budget,
            None,
        )
        .unwrap()
        .movable
    };
    let free = movable(false);
    assert_eq!(free.len(), 25);
    let pinned = movable(true);
    assert_eq!(pinned.len(), 20);
    assert!(
        corners
            .iter()
            .chain([&flagged])
            .all(|v| free.contains(v) && !pinned.contains(v))
    );
}
