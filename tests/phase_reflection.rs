// SPDX-License-Identifier: CC0-1.0
//! Implicit boundary proposals preserve the partial-phase contract and blocking checks.
use crate::orbits::{self, HIDDEN_MOVED, OPEN_RIM_MOVED, Orbits};

fn pair(hidden: bool, open: bool) -> Orbits {
    let mut orbits = Orbits::new();
    orbits
        .add_vertices(
            vec![[1., 0., 0.], [-1., 0., 0.], [0., 0., 0.]],
            vec![false, hidden, false],
            vec![false, open, false],
        )
        .unwrap();
    orbits
        .add_orbits(vec![vec![(0, 0), (1, 1)], vec![(2, 0), (2, 1)]])
        .unwrap();
    orbits
}

#[test]
fn implicit_boundary_closes_without_moving_an_existing_proposal() {
    let orbits = pair(false, true);
    let mut positions = vec![Some([1., 0., 0.2]), None, Some([0.2, 0., 0.3])];
    orbits.complete_boundary(&mut positions, &[0, 2]);
    assert_eq!(positions[1], Some([-1., 0., 0.2]));
    let result = orbits::project(&orbits, &mut positions, &[0, 2], false, 1e-5);
    assert!(result.failure.is_none());
    assert_eq!(positions[0], Some([1., 0., 0.2]));
    assert_eq!(positions[2], Some([0., 0., 0.3]));
    let mut positions = vec![Some([1., 0., 0.2]), Some([-1., 0., 0.4]), None];
    orbits.complete_boundary(&mut positions, &[0]);
    assert_eq!(positions[1], Some([-1., 0., 0.4]));
}

#[test]
fn implicit_boundary_keeps_hidden_refusal_and_interior_keeps_open_rim_refusal() {
    let orbits = pair(true, false);
    let mut positions = vec![Some([1., 0., 0.2]), None, None];
    orbits.complete_boundary(&mut positions, &[0]);
    let result = orbits::project(&orbits, &mut positions, &[0], false, 1e-5);
    assert_eq!(result.failure.map(|failure| failure.0), Some(HIDDEN_MOVED));
    let orbits = pair(false, true);
    let mut positions = vec![Some([1., 0., 0.2]), None, None];
    orbits.complete_boundary(&mut positions, &[]);
    let result = orbits::project(&orbits, &mut positions, &[0], false, 1e-5);
    assert_eq!(
        result.failure.map(|failure| failure.0),
        Some(OPEN_RIM_MOVED)
    );
}

#[test]
fn inactive_phase_seed_does_not_reuse_an_earlier_projection_domain() {
    use crate::{
        budget::Budget,
        mesh_input::MeshInput,
        source_reflection::{PhaseDomain, SourceReflection},
    };
    let mesh = MeshInput::from_owned(
        vec![1., 0., 0., -1., 0., 0.],
        vec![0, 1],
        vec![0],
        vec![],
        vec![],
    )
    .unwrap();
    let mut reflection = SourceReflection::new(
        vec![(0, vec![1, 0])],
        vec![false; 2],
        vec![false; 2],
        1e-5,
        2,
    )
    .unwrap();
    reflection.phase = Some(PhaseDomain {
        active: vec![1, 0],
        boundary: [0].into(),
        projected: Default::default(),
    });
    let budget = Budget::start(None);
    reflection.register(&[0], &mesh, &budget).unwrap();
    assert!(reflection.projection_row(1).is_some());
    reflection.register(&[1], &mesh, &budget).unwrap();
    assert!(
        reflection.rows.contains_key(&1),
        "Registration may remain cached"
    );
    assert!(
        reflection.projection_row(1).is_none(),
        "An inactive seed alone has no source projection"
    );
    assert_eq!(reflection.boundary_rows(), Some(vec![]));
}
