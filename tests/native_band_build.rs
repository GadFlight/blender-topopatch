// SPDX-License-Identifier: CC0-1.0
use super::*;

#[test]
fn reflected_half_borders_deduplicate_cycles_but_keep_alignment_ties() {
    for perpendicular in [false, true] {
        let first: Vec<_> = (0..12).collect();
        let second: Vec<_> = (12..28).collect();
        let points: Vec<Point> = (0..12)
            .map(|i| {
                let angle = std::f32::consts::TAU * i as f32 / 12.;
                [
                    if i == 3 || i == 9 { 0. } else { angle.cos() },
                    angle.sin(),
                    0.,
                ]
            })
            .chain((0..16).map(|i| {
                let angle = std::f32::consts::TAU * i as f32 / 16.;
                let x = if i == 4 || i == 12 {
                    0.
                } else {
                    2. * angle.cos()
                };
                if perpendicular {
                    [x, 0., 3. + 2. * angle.sin()]
                } else {
                    [x, 2. * angle.sin(), 0.]
                }
            }))
            .collect();
        let mut unique = HashSet::new();
        for reverse in [false, true] {
            for offset in 0..16 {
                let order: Vec<_> = (0..16)
                    .map(|i| {
                        let row = (i + offset) % 16;
                        second[if reverse { 15 - row } else { row }]
                    })
                    .collect();
                let sides = reflected_sides(&points, &first, &order, 1).unwrap();
                assert_eq!(
                    (sides.axis, sides.lower.len(), sides.upper.len()),
                    (0, 7, 9)
                );
                unique.insert((sides.lower, sides.upper));
            }
        }
        assert_eq!(unique.len(), if perpendicular { 2 } else { 1 });
    }
}
