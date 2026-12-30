// SPDX-License-Identifier: CC0-1.0
use _analysis::diffusion::*;
use _analysis::errors::Error;
use std::cell::Cell;

#[test]
fn cancellation_is_checked_inside_solver_iterations() {
    let diagonal = vec![2.; 32];
    let adjacent: Neighbors = (0..32)
        .map(|i| {
            let mut row = Vec::new();
            if i > 0 {
                row.push(Coupling::new(i - 1, 1.));
            }
            if i < 31 {
                row.push(Coupling::new(i + 1, 1.));
            }
            row
        })
        .collect();
    let mut rhs = vec![[0.; 3]; 32];
    rhs[0] = [1., 0., 0.];
    let checks = Cell::new(0);
    let result = solve_checked(&diagonal, &adjacent, &rhs, 1e-9, None, &|| {
        checks.set(checks.get() + 1);
        if checks.get() == 3 {
            Err(Error::Timeout)
        } else {
            Ok(())
        }
    });
    assert_eq!(result, Err(Error::Timeout));
    assert_eq!(checks.get(), 3);
}
