// SPDX-License-Identifier: CC0-1.0
//! Advance an all-quad front from the 3D rim using the retained exterior fan.
//! Completing a convex corner uses its last free face. Two consecutive
//! corners close a quad, otherwise its fourth vertex advances the front.
use super::*;

struct Front<'a> {
    rim: usize,
    wanted: usize,
    budget: &'a Budget,
}

impl Front<'_> {
    fn advance(
        &self,
        mut ring: Vec<usize>,
        mut left: Vec<u8>,
        mut faces: Vec<Vec<usize>>,
        poles: usize,
    ) -> Result<Option<Vec<Vec<usize>>>, Error> {
        while ring.len() > 4 {
            self.budget.check()?;
            let Some(mut i) = ring
                .iter()
                .enumerate()
                .filter(|&(_, &v)| left[v] == 1)
                .min_by_key(|&(_, &v)| v)
                .map(|(i, _)| i)
            else {
                return Ok(None);
            };
            let n = ring.len();
            if left[ring[(i + n - 1) % n]] == 1 {
                i = (i + n - 1) % n;
            }
            ring.rotate_left((i + n - 1) % n);
            let (a, b, c) = (ring[0], ring[1], ring[2]);
            if left[a] < 2 {
                return Ok(None);
            }
            let new = left[c] != 1;
            let d = if new {
                // Euler's formula fixes the vertex count for this request.
                if left.len() > self.wanted + self.rim / 2 {
                    return Ok(None);
                }
                let d = left.len();
                ring[1] = d;
                left.push(4);
                d
            } else {
                let d = ring[3];
                if left[d] < 2 {
                    return Ok(None);
                }
                ring.drain(1..3);
                d
            };
            for v in [a, b, c, d] {
                left[v] -= 1;
            }
            faces.push(vec![a, b, c, d]);
            if new && poles > 0 {
                left[d] = 2;
                if let Some(result) =
                    self.advance(ring.clone(), left.clone(), faces.clone(), poles - 1)?
                {
                    return Ok(Some(result));
                }
                left[d] = 3;
            }
        }
        if poles == 0 && faces.len() + 1 == self.wanted && ring.iter().all(|&v| left[v] == 1) {
            faces.push(ring);
            return Ok(Some(faces));
        }
        Ok(None)
    }
}

pub(super) fn build(
    disk: &DiskInput,
    outside: &crate::flow::OutsideContext,
    axes: &[usize],
    wanted: usize,
    source: &RowSource,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let n = disk.ring.len();
    let mut fan = vec![0usize; n];
    for &v in outside.1.iter().flatten() {
        if v >= 0 {
            fan[v as usize] += 1;
        }
    }
    if fan.iter().any(|v| !(1..=3).contains(v)) {
        return Ok(None);
    }
    // The rim contributes sum(exterior faces - 2) to disk curvature.
    // Each remaining unit needs an interior vertex of valence three.
    let Some(poles) = (4 + 2 * n).checked_sub(fan.iter().sum()) else {
        return Ok(None);
    };
    if poles > 2 {
        return Ok(None);
    }
    let border: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let mut starts: Vec<_> = (0..n).filter(|&i| fan[i] == 3).collect();
    let span = |i: usize| {
        length(border[(i + n - 1) % n], border[i]) + length(border[i], border[(i + 1) % n])
    };
    starts.sort_by(|&i, &j| span(i).total_cmp(&span(j)));
    let front = Front {
        rim: n,
        wanted,
        budget,
    };
    for k in starts.into_iter().take(4) {
        let left = (0..n).map(|i| 4 - fan[(i + k) % n] as u8).collect();
        let Some(mut faces) = front.advance((0..n).collect(), left, Vec::new(), poles)? else {
            continue;
        };
        for v in faces.iter_mut().flatten() {
            if *v < n {
                *v = (*v + k) % n;
            }
        }
        let count = wanted + n / 2 + 1;
        let diffusion =
            crate::adaptive::DiffusionTopology::new(n, count, &faces, &|| budget.check())?;
        let mut points = border.clone();
        points.resize(count, border[0]);
        points = diffusion.target(&points, n, 0, None, budget.remaining(), &|| budget.check())?;
        for p in &mut points[n..] {
            *p = source.guide.nearest(*p, budget)?.0;
        }
        // Projected diffusion can bunch points on a curl. Redistribute
        // them on the guide before measuring this placement's coverage.
        match verified(
            n,
            points,
            faces,
            Vec::new(),
            &[],
            axes,
            true,
            &[],
            source.area,
            source,
            budget,
        ) {
            Ok((layout, _))
                if crate::region_context::untangle::layout_clear(
                    &disk.source,
                    &disk.ring,
                    &disk.faces,
                    &layout.input.1,
                    &layout.input.2,
                    budget,
                )? =>
            {
                return Ok(Some(layout.with_origin("exterior front")));
            }
            Ok(_) | Err(Error::Solve(..)) => (),
            Err(error) => return Err(error),
        }
    }
    Ok(None)
}
