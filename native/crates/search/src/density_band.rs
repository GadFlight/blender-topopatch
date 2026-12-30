// SPDX-License-Identifier: CC0-1.0
use crate::{adaptive::Layout, errors::Error, layout::Spec};
use std::collections::BTreeSet;

/// Density bands around a grid: how many edge pairs each width and height side merges
/// in the first band, and how many bands there are.
#[derive(Clone, Copy, Debug)]
pub struct Bands {
    pub width_pairs: usize,
    pub height_pairs: usize,
    pub layers: usize,
}

fn perimeter(w: usize, h: usize) -> Vec<(usize, usize)> {
    (0..w)
        .map(|i| (i, 0))
        .chain((0..h).map(|j| (w, j)))
        .chain((0..w).map(|i| (w - i, h)))
        .chain((0..h).map(|j| (0, h - j)))
        .collect()
}

/// Where `count` merges of three edges into one start along a side of `length` edges: evenly
/// spread and the same from both ends.
fn merge_starts(length: usize, count: usize) -> BTreeSet<usize> {
    let mut starts = BTreeSet::new();
    for i in 0..count / 2 {
        let center = (i as f64 + 0.5) * length as f64 / count as f64;
        let at = (center - 1.5).floor() as usize;
        starts.extend([at, length - 3 - at]);
    }
    if count % 2 == 1 {
        starts.insert((length - 3) / 2);
    }
    starts
}

/// The most edges of a side that can merge, leaving at least one.
pub fn most_merges(length: usize) -> usize {
    length / 3
}

/// How many faces `coarser` makes.
pub fn coarser_count(
    width: usize,
    height: usize,
    Bands {
        width_pairs: mut x,
        height_pairs: mut y,
        layers,
    }: Bands,
    uniform: bool,
) -> usize {
    let (mut w, mut h, mut bands) = (width, height, 0);
    for _ in 0..layers {
        bands += 2 * (w + h + x + y);
        (w, h) = (w - 2 * x, h - 2 * y);
        (x, y) = if uniform {
            (0, 0)
        } else {
            (most_merges(w), most_merges(h))
        };
    }
    bands + w * h
}

/// Bands around a grid of larger cells than the rim's. In the first band `width_pairs` and
/// `height_pairs` runs of three edges on each side meet one inner edge through four quads.
/// Later bands keep their edges when `uniform`, and otherwise merge as many again.
pub fn coarser(
    spec: &Spec,
    Bands {
        width_pairs: mut x_merges,
        height_pairs: mut y_merges,
        layers,
    }: Bands,
    uniform: bool,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Layout, Error> {
    let Spec {
        width,
        height,
        start,
        ..
    } = *spec;
    let (mut w, mut h) = (width, height);
    let mut outer: Vec<_> = (0..2 * (w + h)).collect();
    let mut uv: Vec<_> = perimeter(w, h)
        .into_iter()
        .map(|(x, y)| [x as f64 / w as f64, y as f64 / h as f64])
        .collect();
    let mut faces = Vec::new();
    let (mut low, mut size) = ([0.; 2], [1.; 2]);
    for layer in 0..layers {
        check()?;
        let (nx, ny) = (w - 2 * x_merges, h - 2 * y_merges);
        let margins = if uniform { 2 * (layers - layer) } else { 2 };
        for (k, cells) in [nx, ny].into_iter().enumerate() {
            let depth = size[k] / (cells + margins) as f64;
            low[k] += depth;
            size[k] -= 2. * depth;
        }
        let first = uv.len();
        for (x, y) in perimeter(nx, ny) {
            uv.push([
                low[0] + size[0] * x as f64 / nx as f64,
                low[1] + size[1] * y as f64 / ny as f64,
            ]);
        }
        let ring = 2 * (nx + ny);
        let (mut at, mut inner) = (0, 0);
        for (length, merges) in [(w, x_merges), (h, y_merges), (w, x_merges), (h, y_merges)] {
            let starts = merge_starts(length, merges);
            let mut i = 0;
            while i < length {
                let rim = |k: usize| outer[(at + i + k) % outer.len()];
                let [a, b] = [first + inner, first + (inner + 1) % ring];
                if starts.contains(&i) {
                    let p = uv.len();
                    for t in [1, 2] {
                        let outside = uv[rim(t)];
                        let share = t as f64 / 3.;
                        uv.push(std::array::from_fn(|k| {
                            0.5 * (outside[k] + uv[a][k] + share * (uv[b][k] - uv[a][k]))
                        }));
                    }
                    faces.extend([
                        vec![rim(0), rim(1), p, a],
                        vec![rim(1), rim(2), p + 1, p],
                        vec![rim(2), rim(3), b, p + 1],
                        vec![p, p + 1, b, a],
                    ]);
                    i += 3;
                } else {
                    faces.push(vec![rim(0), rim(1), b, a]);
                    i += 1;
                }
                inner += 1;
            }
            at += length;
        }
        outer = (first..first + ring).collect();
        (w, h) = (nx, ny);
        (x_merges, y_merges) = if uniform {
            (0, 0)
        } else {
            (most_merges(w), most_merges(h))
        };
    }
    let mut vertices = vec![0; (w + 1) * (h + 1)];
    for ((x, y), &v) in perimeter(w, h).into_iter().zip(&outer) {
        vertices[y * (w + 1) + x] = v;
    }
    for y in 1..h {
        check()?;
        for x in 1..w {
            vertices[y * (w + 1) + x] = uv.len();
            uv.push([
                low[0] + size[0] * x as f64 / w as f64,
                low[1] + size[1] * y as f64 / h as f64,
            ]);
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
    Ok(Layout {
        width,
        height,
        lower: width,
        uv,
        faces,
        start,
    })
}

/// Each selected pair of outer edges joins four inner edges through three quads. The last ring
/// encloses a regular grid. UVs feed ordinary Coons positioning.
pub fn fitted(
    spec: &Spec,
    Bands {
        width_pairs: mut xp,
        height_pairs: mut yp,
        layers,
    }: Bands,
    uniform: bool,
    inner: bool,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Layout, Error> {
    let Spec {
        width,
        height,
        start,
        ..
    } = *spec;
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
    Ok(Layout {
        width,
        height,
        lower: width,
        uv,
        faces,
        start,
    })
}
