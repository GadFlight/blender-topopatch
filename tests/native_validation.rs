// SPDX-License-Identifier: CC0-1.0
use _analysis::errors::Error;
use _analysis::validation::*;
#[test]
fn general_matches_python_three_digit_format() {
    for (value, text) in [
        (1.23456, "1.23"),
        (1.5, "1.5"),
        (0.0123456, "0.0123"),
        (0.000123, "0.000123"),
        (0.0000123, "1.23e-05"),
        (99.96, "100"),
        (1234., "1.23e+03"),
        (-0.5, "-0.5"),
        (0., "0"),
    ] {
        assert_eq!(general(value), text, "{value}");
    }
    for (value, digits, text) in [
        (0.012345678, 4, "0.01235"),
        (12345.6, 4, "1.235e+04"),
        (1234.4, 4, "1234"),
        (2.5, 2, "2.5"),
        (99.6, 2, "1e+02"),
        (0.25, 2, "0.25"),
    ] {
        assert_eq!(general_digits(value, digits), text, "{value} {digits}");
    }
}
#[test]
fn valid_crossed_reversed_and_borderline() {
    let square = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    assert!(face_possible(&square, &[0, 1, 2, 3], [0., 0., 1.]));
    assert!(!face_possible(&square, &[0, 2, 1, 3], [0., 0., 1.]));
    assert!(!face_possible(&square, &[3, 2, 1, 0], [0., 0., 1.]));
    let thin = [[0., 0., 0.], [1., 0., 0.], [1., 1e-9, 0.], [0., 1e-9, 0.]];
    assert!(face_possible(&thin, &[0, 1, 2, 3], [0., 0., 1.]));
    assert_eq!(
        possible(
            &square,
            &[vec![0, 1, 2, 3]],
            [0., 0., 1.],
            &|| Err(Error::Timeout),
            false
        ),
        Err(Error::Timeout)
    );
}
