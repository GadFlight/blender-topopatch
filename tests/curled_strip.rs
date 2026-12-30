// SPDX-License-Identifier: CC0-1.0
use _analysis::{band_intersection, budget::Budget};
use std::collections::BTreeSet;

#[test]
fn a_curled_strip_only_crosses_when_its_tip_passes_through_the_base() {
    for mirror in [1., -1.] {
        for (height, expected) in [(0.25, false), (-0.25, true)] {
            let profile = [(0., 0.), (2., 0.), (2., 1.), (0.25, height)];
            let points: Vec<_> = profile
                .into_iter()
                .flat_map(|(x, z)| [-0.5, 0.5].map(|y| [mirror * x, y, z]))
                .collect();
            let mut faces: Vec<_> = (0..3)
                .map(|i| vec![2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1])
                .collect();
            if mirror < 0. {
                for face in &mut faces {
                    face.reverse();
                }
            }
            let mut pairs = BTreeSet::new();
            band_intersection::visit_contacts(
                &points,
                &faces,
                &Budget::start(None),
                &|_, _| true,
                &mut |a, b, contact| {
                    assert!(contact.crossing > 0.);
                    pairs.insert((a.min(b), a.max(b)));
                },
            )
            .unwrap();
            assert_eq!(
                pairs,
                if expected {
                    BTreeSet::from([(0, 2)])
                } else {
                    BTreeSet::new()
                }
            );
        }
    }
}
