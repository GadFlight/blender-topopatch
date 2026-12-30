// SPDX-License-Identifier: CC0-1.0
use _analysis::screening::*;
#[test]
fn valid_crossed_reversed_and_squeezed() {
    let square = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    assert!(!suspect([0., 0., 1.], 1., &square));
    assert!(suspect([0., 0., -1.], 1., &square));
    assert!(suspect([0., 0., 1.], 100., &square));
    assert!(suspect(
        [0., 0., 1.],
        1.,
        &[square[0], square[2], square[1], square[3]]
    ));
}
