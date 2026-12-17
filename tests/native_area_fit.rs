// SPDX-License-Identifier: CC0-1.0
use super::*;

#[test]
fn unreachable_area_refuses_before_unbounded_scaling() {
    for area in [0.5, 2.] {
        let mut evaluations = 0;
        let result = scale(1., true, |_| {
            evaluations += 1;
            Ok(area)
        });
        assert_eq!(
            result,
            Err(AreaFitError::Miss {
                reason: "The circle sizes tested never reached the requested area.",
                target: 1.,
                closest: area,
                last_miss: None,
            })
        );
        assert_eq!(evaluations, 41);
    }
}

#[test]
fn area_scaling_converges_and_propagates_cancellation() {
    for target in [0.01, 1., 17., 10000.] {
        let mut area = 0.;
        scale(target, false, |s| {
            area = s * s;
            Ok(area)
        })
        .unwrap();
        assert!((area / target - 1.).abs() <= 1e-6);
    }
    assert_eq!(
        scale(1., true, |_| Err(Error::Timeout)),
        Err(AreaFitError::Calculation(Error::Timeout))
    );
}
