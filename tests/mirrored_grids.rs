// SPDX-License-Identifier: CC0-1.0
use _analysis::budget::Budget;
use _analysis::row_source::{inset, surface_grid};

/// Every grid offered on a mirrored rim is its own mirror image, with the mirror plane
/// through two opposite sides. `mirrored_grids` in the Python tests checks the same rim.
#[test]
fn mirrored_rims_carry_only_mirrored_grids() {
    let n = 12;
    // Vertices 0 and 6 lie on the plane x = 0, so station i mirrors onto station n - i.
    let rim: Vec<_> = (0..n)
        .map(|i| {
            let angle = std::f32::consts::TAU * i as f32 / n as f32;
            [3. * angle.sin(), angle.cos(), 0.]
        })
        .collect();
    let offered = |masks: &[u8]| {
        surface_grid::partitions(&rim, &inset::corners(&rim, masks), &Budget::start(None)).unwrap()
    };
    let mirrored = |corner: usize, width: usize| (2 * corner + width).is_multiple_of(n / 2);
    assert!(
        !offered(&[])
            .iter()
            .all(|p| mirrored(p.corners.corner, p.corners.width))
    );
    // The half turn, mask 3, keeps the rim's direction and allows every grid.
    for masks in [&[1][..], &[1, 2, 3]] {
        let grids = offered(masks);
        assert!(!grids.is_empty());
        assert!(
            grids
                .iter()
                .all(|p| mirrored(p.corners.corner, p.corners.width))
        );
        let rim = inset::corners(&rim, masks);
        assert!(mirrored(rim.start, rim.width));
    }
}
