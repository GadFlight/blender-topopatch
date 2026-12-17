// SPDX-License-Identifier: CC0-1.0
//! Source orbit closure preserves ordered masks, including repeated center-plane vertices.
use super::{OrbitError, mapped_orbit};

#[test]
fn mapped_orbits_preserve_axis_order_and_plane_members() {
    let maps = [(2, vec![2, 3, 0, 1]), (0, vec![1, 0, 3, 2])];
    assert_eq!(
        mapped_orbit(0, &maps).unwrap(),
        vec![(0, 0), (2, 4), (1, 1), (3, 5)]
    );
    let planes = [(2, vec![0]), (0, vec![0]), (1, vec![0])];
    assert_eq!(
        mapped_orbit(0, &planes).unwrap(),
        vec![
            (0, 0),
            (0, 4),
            (0, 1),
            (0, 5),
            (0, 2),
            (0, 6),
            (0, 3),
            (0, 7)
        ]
    );
    assert_eq!(mapped_orbit(3, &[]).unwrap(), vec![(3, 0)]);
}

#[test]
fn mapped_orbits_distinguish_missing_expansion_from_conflicting_closure() {
    assert_eq!(
        mapped_orbit(0, &[(0, vec![-1, 0])]),
        Err(OrbitError::Missing)
    );
    assert_eq!(
        mapped_orbit(0, &[(0, vec![1, -1])]),
        Err(OrbitError::Conflicting)
    );
    assert_eq!(
        mapped_orbit(0, &[(0, vec![1, 1])]),
        Err(OrbitError::Conflicting)
    );
    // Both maps are involutions, but they do not commute.
    assert_eq!(
        mapped_orbit(0, &[(0, vec![1, 0, 2]), (1, vec![0, 2, 1])]),
        Err(OrbitError::Conflicting)
    );
}
