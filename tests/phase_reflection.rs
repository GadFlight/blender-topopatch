// SPDX-License-Identifier: CC0-1.0
//! Implicit boundary proposals preserve the partial-phase contract and blocking checks.
use _analysis::orbits::{self, FailureKind, Member, Orbits};

fn member(row: usize, mask: u8) -> Member {
    Member { row, mask }
}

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
        .add_orbits(vec![
            vec![member(0, 0), member(1, 1)],
            vec![member(2, 0), member(2, 1)],
        ])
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
    assert_eq!(
        result.failure.map(|failure| failure.kind),
        Some(FailureKind::HiddenMoved)
    );
    let orbits = pair(false, true);
    let mut positions = vec![Some([1., 0., 0.2]), None, None];
    orbits.complete_boundary(&mut positions, &[]);
    let result = orbits::project(&orbits, &mut positions, &[0], false, 1e-5);
    assert_eq!(
        result.failure.map(|failure| failure.kind),
        Some(FailureKind::OpenRimMoved)
    );
}
