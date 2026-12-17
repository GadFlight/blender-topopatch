// SPDX-License-Identifier: CC0-1.0
use super::*;

#[test]
fn expiry_cannot_admit_an_unmeasured_spoke_layout() {
    let measure = |&mut trial: &mut usize| match trial {
        0 => Ok((1., 0.4)),
        1 => Ok((1., 0.8)),
        _ => Err(Error::Timeout),
    };
    assert_eq!(
        closest_measured([Ok(1), Ok(0)].into_iter(), measure).unwrap(),
        0
    );
    assert!(matches!(
        closest_measured([Ok(2)].into_iter(), measure),
        Err(Error::Timeout)
    ));
    assert_eq!(
        closest_measured([Ok(0), Ok(1), Ok(2)].into_iter(), measure).unwrap(),
        0
    );
    assert_eq!(
        closest_measured([Ok(0), Err(Error::Timeout)].into_iter(), measure).unwrap(),
        0
    );
}
