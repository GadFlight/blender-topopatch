// SPDX-License-Identifier: CC0-1.0
//! Minimum-face disk quadrangulation using only the fixed rim vertices.
/// A three-dimensional vertex or surface normal.
pub type Point = [f32; 3];

/// Return quads indexed into an ordered rim of 4 to 100 vertices.
/// Supply a normal pointing along the rim's winding. Odd rims and rims for
/// which no admissible partition is found return None.
///
/// ```
/// use topopatch_geometry::quadrangulate;
/// let rim = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
/// assert_eq!(quadrangulate(&rim, [0., 0., 1.]), Some(vec![vec![0, 1, 2, 3]]));
/// ```
pub fn quadrangulate(ring: &[Point], normal: Point) -> Option<Vec<Vec<usize>>> {
    let Ok(result) = faces(ring, normal, || Ok::<(), std::convert::Infallible>(()));
    result
}

/// Cancellable form of [`quadrangulate`]. The callback's first error is returned unchanged.
pub fn faces<E>(
    ring: &[Point],
    normal: Point,
    check: impl Fn() -> Result<(), E>,
) -> Result<Option<Vec<Vec<usize>>>, E> {
    let n = ring.len();
    if !(4..=100).contains(&n) || !n.is_multiple_of(2) {
        return Ok(None);
    }
    // Precompute the projected corner condition for every oriented triple.
    let mut corners = vec![f64::INFINITY; n * n * n];
    let mut delta = vec![[0.; 3]; n * n];
    let mut length = vec![0.; n * n];
    for a in 0..n {
        for b in 0..n {
            let d = std::array::from_fn(|i| f64::from(ring[b][i]) - f64::from(ring[a][i]));
            delta[a * n + b] = d;
            length[a * n + b] = d.iter().map(|v| v * v).sum::<f64>();
        }
    }
    let axis = normal.map(f64::from);
    for a in 0..n {
        check()?;
        for b in 0..n {
            let u = delta[a * n + b];
            for c in 0..n {
                let v = delta[b * n + c];
                let turn = (u[1] * v[2] - u[2] * v[1]) * axis[0]
                    + (u[2] * v[0] - u[0] * v[2]) * axis[1]
                    + (u[0] * v[1] - u[1] * v[0]) * axis[2];
                if turn > 0. {
                    corners[(a * n + b) * n + c] =
                        (length[a * n + b] + length[b * n + c]) / (2. * turn);
                }
            }
        }
    }
    let corner = |a: usize, b: usize, c: usize| corners[(a * n + b) * n + c];
    let mut cost = vec![f64::INFINITY; n * n];
    let mut split = vec![(0, 0); n * n];
    for a in 0..n - 1 {
        cost[a * n + a + 1] = 0.;
    }
    for span in (3..n).step_by(2) {
        check()?;
        for a in 0..n - span {
            let d = a + span;
            for b in (a + 1..d - 1).step_by(2) {
                if !cost[a * n + b].is_finite() {
                    continue;
                }
                for c in (b + 1..d).step_by(2) {
                    let value = cost[a * n + b]
                        + cost[b * n + c]
                        + cost[c * n + d]
                        + corner(a, b, c)
                            .max(corner(b, c, d))
                            .max(corner(c, d, a))
                            .max(corner(d, a, b));
                    if value < cost[a * n + d] {
                        cost[a * n + d] = value;
                        split[a * n + d] = (b, c);
                    }
                }
            }
        }
    }
    if !cost[n - 1].is_finite() {
        return Ok(None);
    }
    let mut pending = vec![(0, n - 1)];
    let mut faces = Vec::new();
    while let Some((a, d)) = pending.pop() {
        if d > a + 1 {
            let (b, c) = split[a * n + d];
            faces.push(vec![a, b, c, d]);
            pending.extend([(c, d), (b, c), (a, b)]);
        }
    }
    Ok(Some(faces))
}
