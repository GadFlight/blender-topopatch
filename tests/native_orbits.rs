// SPDX-License-Identifier: CC0-1.0
use _analysis::orbits::*;
#[test]
fn orbit_batches_validate_atomically_and_keep_center_plane_masks() {
    let mut orbits = _analysis::orbits::Orbits::new();
    orbits
        .add_vertices(vec![[0.; 3]; 3], vec![false; 3], vec![false; 3])
        .unwrap();
    let member = |row, mask| _analysis::orbits::Member { row, mask };
    assert!(
        orbits
            .add_orbits(vec![vec![member(0, 0)], vec![member(3, 0)]])
            .is_err()
    );
    assert!(orbits.orbits.is_empty());
    assert!(
        orbits
            .add_orbits(vec![vec![member(0, 0)], vec![member(0, 1)]])
            .is_err()
    );
    assert!(orbits.orbit_of.iter().all(Option::is_none));
    orbits
        .add_orbits(vec![vec![member(0, 0), member(0, 1)], vec![member(1, 0)]])
        .unwrap();
    assert_eq!(orbits.orbit_of, vec![Some(0), Some(1), None]);
    assert!(
        orbits
            .add_orbits(vec![vec![member(2, 0)], vec![member(1, 0)]])
            .is_err()
    );
    assert_eq!(orbits.orbit_of[2], None);
    orbits.add_orbits(vec![vec![member(2, 0)]]).unwrap();
}
fn mirrored_pair() -> Orbits {
    let mut orbits = Orbits::new();
    orbits.base = vec![[1., 0., 0.], [-1., 0., 0.], [0., 0., 1.]];
    orbits.hidden = vec![false; 3];
    orbits.open_rim = vec![false; 3];
    orbits.orbit_of = vec![Some(0), Some(0), Some(1)];
    let member = |row, mask| Member { row, mask };
    orbits.orbits = vec![
        vec![member(0, 0), member(1, 1)],
        vec![member(2, 0), member(2, 1)],
    ];
    orbits
}

#[test]
fn averages_reflected_proposals_and_pins_plane_vertices() {
    let orbits = mirrored_pair();
    let mut positions = vec![
        Some([1.2, 0.5, 0.]),
        Some([-1.0, 0.5, 0.]),
        Some([0.3, 0., 1.]),
    ];
    let result = project(&orbits, &mut positions, &[0, 2], false, 1e-5);
    assert!(result.failure.is_none());
    assert_eq!(positions[0], Some([1.1, 0.5, 0.]));
    assert_eq!(positions[1], Some([-1.1, 0.5, 0.]));
    assert_eq!(positions[2], Some([0., 0., 1.]));
    // The plane vertex's second, reflected target equals its first: -0.0 == 0.0.
    assert_eq!(result.changed, vec![0, 1, 2]);
}

#[test]
fn strict_mismatch_and_blocked_vertices_fail() {
    let mut orbits = mirrored_pair();
    let mut positions = vec![Some([1.2, 0., 0.]), Some([-1.0, 0., 0.]), None];
    let result = project(&orbits, &mut positions, &[0], true, 1e-5);
    assert_eq!(
        result.failure.as_ref().map(|f| f.kind),
        Some(FailureKind::StrictMismatch)
    );
    orbits.hidden[1] = true;
    let mut positions = vec![Some([1.2, 0., 0.]), None, None];
    let result = project(&orbits, &mut positions, &[0], false, 1e-5);
    assert_eq!(
        result.failure.as_ref().map(|f| f.kind),
        Some(FailureKind::HiddenMoved)
    );
    orbits.hidden[1] = false;
    orbits.open_rim[1] = true;
    let mut positions = vec![Some([1.2, 0., 0.]), None, None];
    let result = project(&orbits, &mut positions, &[0], false, 1e-5);
    assert_eq!(
        result.failure.as_ref().map(|f| f.kind),
        Some(FailureKind::OpenRimMoved)
    );
}
