// SPDX-License-Identifier: CC0-1.0
use _analysis::area_fit::*;
use _analysis::errors::Error;
#[test]
fn an_unreachable_area_stops_at_the_closest_scale() {
    // The area jumps from 1 to 4 as the scale passes 1.5, as it does between two surface
    // layers, and never comes near 2.
    let (mut evaluations, mut last) = (0, 0.);
    scale(2., &mut |s| {
        evaluations += 1;
        last = s;
        Ok(if s < 1.5 { 1. } else { 4. })
    })
    .unwrap();
    assert!(last < 1.5, "{last}");
    assert!(evaluations < 100, "{evaluations}");
    for area in [0.5, 2.] {
        let (mut evaluations, mut last) = (0, 0.);
        scale(1., &mut |s| {
            evaluations += 1;
            last = s;
            Ok(area)
        })
        .unwrap();
        // Every scale ties, so the patch's own size stands.
        assert_eq!((evaluations, last), (42, 1.));
    }
}

#[test]
fn area_scaling_converges_and_propagates_cancellation() {
    for target in [0.01, 1., 17., 10000.] {
        let mut area = 0.;
        scale(target, &mut |s| {
            area = s * s;
            Ok(area)
        })
        .unwrap();
        assert!((area / target - 1.).abs() <= 1e-6);
    }
    assert_eq!(scale(1., &mut |_| Err(Error::Timeout)), Err(Error::Timeout));
}
