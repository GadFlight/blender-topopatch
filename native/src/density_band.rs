// SPDX-License-Identifier: CC0-1.0
use crate::{adaptive::Layout, errors::Error, layout::Spec};
use std::collections::BTreeSet;

fn perimeter(w: usize, h: usize) -> Vec<(usize, usize)> {
    (0..w)
        .map(|i| (i, 0))
        .chain((0..h).map(|j| (w, j)))
        .chain((0..w).map(|i| (w - i, h)))
        .chain((0..h).map(|j| (0, h - j)))
        .collect()
}

// Each selected pair of outer edges joins four inner edges through three quads.
// The last ring encloses a regular grid. UVs feed ordinary Coons positioning.
pub(super) fn layout(
    spec: &Spec,
    [xp, yp, layers]: [usize; 3],
    check: impl Fn() -> Result<(), Error>,
) -> Result<Layout, Error> {
    fitted(spec, [xp, yp, layers], false, false, check)
}

pub(crate) fn fitted(
    spec: &Spec,
    [mut xp, mut yp, layers]: [usize; 3],
    uniform: bool,
    inner: bool,
    check: impl Fn() -> Result<(), Error>,
) -> Result<Layout, Error> {
    let (width, height, _, start) = *spec;
    let (mut w, mut h) = (width, height);
    let mut outer: Vec<_> = (0..2 * (w + h)).collect();
    let mut uv: Vec<_> = perimeter(w, h)
        .into_iter()
        .map(|(x, y)| [x as f64 / w as f64, y as f64 / h as f64])
        .collect();
    let mut faces = Vec::new();
    let (mut lx, mut ly, mut sx, mut sy) = (0., 0., 1., 1.);
    let mut vertices = Vec::new();
    let expansion = (xp, yp);
    for layer in 0..layers {
        if inner {
            (xp, yp) = if layer + 1 == layers {
                expansion
            } else {
                (0, 0)
            };
        }
        check()?;
        let (nx, ny) = (w + 2 * xp, h + 2 * yp);
        let margins = if uniform { 2 * (layers - layer) } else { 2 };
        let (ux, uy) = (sx / (nx + margins) as f64, sy / (ny + margins) as f64);
        lx += ux;
        ly += uy;
        sx = if uniform {
            sx - 2. * ux
        } else {
            ux * nx as f64
        };
        sy = if uniform {
            sy - 2. * uy
        } else {
            uy * ny as f64
        };
        let (ux, uy) = if uniform {
            (sx / nx as f64, sy / ny as f64)
        } else {
            (ux, uy)
        };
        vertices = vec![0; (nx + 1) * (ny + 1)];
        let first = uv.len();
        for (x, y) in perimeter(nx, ny) {
            vertices[y * (nx + 1) + x] = uv.len();
            uv.push([lx + x as f64 * ux, ly + y as f64 * uy]);
        }
        let mut offset = 0;
        for (length, pairs, x, y, dx, dy) in [
            (w, xp, 0, 0, 1isize, 0isize),
            (h, yp, nx, 0, 0, 1),
            (w, xp, nx, ny, -1, 0),
            (h, yp, 0, ny, 0, -1),
        ] {
            let mut starts = BTreeSet::new();
            for i in 0..pairs / 2 {
                let at = (((i as f64 + 0.5) * length as f64 / pairs as f64).round_ties_even()
                    as usize)
                    - 1;
                starts.extend([at, length - 2 - at]);
            }
            if pairs % 2 == 1 {
                starts.insert(length / 2 - 1);
            }
            let (mut i, mut inner) = (0, 0);
            while i < length {
                let a = outer[offset + i];
                let b = outer[(offset + i + 1) % outer.len()];
                let id = |k: usize| {
                    let x = (x as isize + (inner + k) as isize * dx) as usize;
                    let y = (y as isize + (inner + k) as isize * dy) as usize;
                    vertices[y * (nx + 1) + x]
                };
                if starts.contains(&i) {
                    let c = outer[(offset + i + 2) % outer.len()];
                    uv[id(2)][0] -= 0.4 * dy as f64 * ux;
                    uv[id(2)][1] += 0.4 * dx as f64 * uy;
                    faces.extend([
                        vec![a, b, id(1), id(0)],
                        vec![b, id(3), id(2), id(1)],
                        vec![b, c, id(4), id(3)],
                    ]);
                    i += 2;
                    inner += 4;
                } else {
                    faces.push(vec![a, b, id(1), id(0)]);
                    i += 1;
                    inner += 1;
                }
            }
            offset += length;
        }
        outer = (first..uv.len()).collect();
        (w, h, xp, yp) = (
            nx,
            ny,
            if uniform { 0 } else { nx / 2 },
            if uniform { 0 } else { ny / 2 },
        );
    }
    for y in 1..h {
        check()?;
        for x in 1..w {
            vertices[y * (w + 1) + x] = uv.len();
            uv.push([lx + sx * x as f64 / w as f64, ly + sy * y as f64 / h as f64]);
        }
    }
    for y in 0..h {
        check()?;
        for x in 0..w {
            let i = y * (w + 1) + x;
            faces.push(vec![
                vertices[i],
                vertices[i + 1],
                vertices[i + w + 2],
                vertices[i + w + 1],
            ]);
        }
    }
    Ok((width, height, width, uv, faces, start))
}
