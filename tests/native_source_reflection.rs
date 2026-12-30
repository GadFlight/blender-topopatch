// SPDX-License-Identifier: CC0-1.0
//! Source orbit closure preserves ordered masks, including repeated center-plane vertices.
use _analysis::orbits::Member;
use _analysis::source_reflection::{OrbitError, mapped_orbit};

fn member(row: usize, mask: u8) -> Member {
    Member { row, mask }
}

#[test]
fn mapped_orbits_preserve_axis_order_and_plane_members() {
    let maps = [
        _analysis::region_context::AxisMap::of(2, vec![2, 3, 0, 1]),
        _analysis::region_context::AxisMap::of(0, vec![1, 0, 3, 2]),
    ];
    assert_eq!(
        mapped_orbit(0, &maps).unwrap(),
        vec![member(0, 0), member(2, 4), member(1, 1), member(3, 5)]
    );
    let planes = [
        _analysis::region_context::AxisMap::of(2, vec![0]),
        _analysis::region_context::AxisMap::of(0, vec![0]),
        _analysis::region_context::AxisMap::of(1, vec![0]),
    ];
    assert_eq!(
        mapped_orbit(0, &planes).unwrap(),
        vec![
            member(0, 0),
            member(0, 4),
            member(0, 1),
            member(0, 5),
            member(0, 2),
            member(0, 6),
            member(0, 3),
            member(0, 7)
        ]
    );
    assert_eq!(mapped_orbit(3, &[]).unwrap(), vec![member(3, 0)]);
}

#[test]
fn mapped_orbits_distinguish_missing_expansion_from_conflicting_closure() {
    assert_eq!(
        mapped_orbit(0, &[_analysis::region_context::AxisMap::of(0, vec![-1, 0])]),
        Err(OrbitError::Missing)
    );
    assert_eq!(
        mapped_orbit(0, &[_analysis::region_context::AxisMap::of(0, vec![1, -1])]),
        Err(OrbitError::Conflicting)
    );
    assert_eq!(
        mapped_orbit(0, &[_analysis::region_context::AxisMap::of(0, vec![1, 1])]),
        Err(OrbitError::Conflicting)
    );
    // Both maps are involutions, but they do not commute.
    assert_eq!(
        mapped_orbit(
            0,
            &[
                _analysis::region_context::AxisMap::of(0, vec![1, 0, 2]),
                _analysis::region_context::AxisMap::of(1, vec![0, 2, 1])
            ]
        ),
        Err(OrbitError::Conflicting)
    );
}
