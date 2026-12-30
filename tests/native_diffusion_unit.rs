// SPDX-License-Identifier: CC0-1.0
use _analysis::diffusion::*;
use _analysis::errors::Error;
#[test]
fn reflected_system_accumulates_both_sides_and_signed_edges() {
    let system = System {
        diagonal: vec![2., 3.],
        adjacent: vec![vec![Coupling::new(1, 1.)], vec![Coupling::new(0, 1.)]],
        rhs: vec![[1., 1., 1.], [2., 2., 2.]],
    };
    let layout = vec![
        Placement {
            group: 0,
            signs: [1., 1., 0.],
            offset: [0.; 3],
        },
        Placement {
            group: 0,
            signs: [-1., 1., 0.],
            offset: [0.; 3],
        },
    ];
    let result = reflected_solve(system, &layout, 1, 1e-9, None).unwrap();
    assert!((result[0][0] + 1. / 7.).abs() < 1e-12);
    assert!((result[1][0] - 1. / 7.).abs() < 1e-12);
    assert_eq!(result[0][1], 1.);
    assert_eq!(result[1][1], 1.);
    assert_eq!(result[0][2], 0.);
}

#[test]
fn fixed_boundary_equilibrium_and_deadline() {
    let adjacent = vec![vec![Coupling::new(1, 1.0)], vec![Coupling::new(0, 1.0)]];
    let result = solve(&[2.0, 2.0], &adjacent, &[[0.0; 3], [3.0; 3]], 1e-7, None).unwrap();
    assert_eq!(result, vec![[1.0; 3], [2.0; 3]]);
    assert_eq!(
        solve(&[2.0, 2.0], &adjacent, &[[0.0; 3]; 2], 1e-7, Some(0.0)),
        Err(Error::Timeout)
    );
}

#[test]
fn parallel_rows_match_serial_rows() {
    let diagonal = vec![2.0; PARALLEL_ROWS];
    let adjacent = vec![vec![Coupling::new(0, 0.5)]; PARALLEL_ROWS];
    let values = vec![[1.0, 2.0, 3.0]; PARALLEL_ROWS];
    let mut output = vec![[0.0; 3]; PARALLEL_ROWS];
    multiply(&diagonal, &adjacent, &values, &mut output);
    assert!(output.iter().all(|row| *row == [1.5, 3.0, 4.5]));
}
