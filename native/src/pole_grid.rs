//! Reconstruct three-sector pole layouts from complete outside quad fans.
use crate::{Point, adaptive::Input, budget::Budget, errors::Error, layout::BoundaryFit};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::f64::consts::TAU;
type Quad = [usize; 4];

struct Atlas {
    indices: HashMap<(usize, usize, usize), usize>,
    points: Vec<[f64; 2]>,
    sectors: Vec<usize>,
    faces: Vec<Quad>,
    turn: HashMap<(usize, usize), usize>,
    left: HashMap<(usize, usize), usize>,
    edges: Vec<(usize, usize)>,
    neighbors: Vec<HashSet<usize>>,
}
impl Atlas {
    fn vertex(&mut self, sector: usize, x: usize, y: usize) -> usize {
        let key = if x == 0 && y == 0 {
            (0, 0, 0)
        } else if x == 0 {
            ((sector + 1) % 3, y, 0)
        } else {
            (sector, x, y)
        };
        if let Some(&index) = self.indices.get(&key) {
            return index;
        }
        let index = self.points.len();
        self.indices.insert(key, index);
        self.sectors.push(key.0);
        let (a, b) = (sector as f64 * TAU / 3., (sector + 1) as f64 * TAU / 3.);
        self.points.push([
            x as f64 * a.cos() + y as f64 * b.cos(),
            x as f64 * a.sin() + y as f64 * b.sin(),
        ]);
        self.neighbors.push(HashSet::new());
        index
    }
    fn new(radius: usize, budget: &Budget) -> Result<Self, Error> {
        let mut atlas = Self {
            indices: HashMap::new(),
            points: Vec::new(),
            sectors: Vec::new(),
            faces: Vec::new(),
            turn: HashMap::new(),
            left: HashMap::new(),
            edges: Vec::new(),
            neighbors: Vec::new(),
        };
        for sector in 0..3 {
            for x in 0..radius {
                budget.check()?;
                for y in 0..radius {
                    let face = [
                        atlas.vertex(sector, x, y),
                        atlas.vertex(sector, x + 1, y),
                        atlas.vertex(sector, x + 1, y + 1),
                        atlas.vertex(sector, x, y + 1),
                    ];
                    atlas.faces.push(face);
                }
            }
        }
        for (index, face) in atlas.faces.iter().enumerate() {
            budget.check()?;
            for i in 0..4 {
                let (a, b, c) = (face[i], face[(i + 1) % 4], face[(i + 2) % 4]);
                atlas.turn.insert((b, a), c);
                if atlas.left.insert((a, b), index).is_none() {
                    atlas.edges.push((a, b));
                }
                atlas.neighbors[a].insert(b);
                atlas.neighbors[b].insert(a);
            }
        }
        Ok(atlas)
    }
    fn advance(&self, current: usize, previous: usize, count: i32) -> Option<usize> {
        let mut neighbor = previous;
        for _ in 0..4 - count {
            neighbor = *self.turn.get(&(current, neighbor))?;
        }
        Some(neighbor)
    }
    fn walk(&self, start: usize, following: usize, counts: &[i32]) -> Option<Vec<usize>> {
        let mut walk = vec![start];
        let mut visited = HashSet::from([start]);
        let (mut previous, mut current) = (start, following);
        for &count in &counts[1..] {
            if !visited.insert(current) || self.neighbors[current].len() != 4 {
                return None;
            }
            walk.push(current);
            (previous, current) = (current, self.advance(current, previous, count)?);
        }
        if current != start || self.advance(start, previous, counts[0])? != following {
            return None;
        }
        Some(walk)
    }
    fn enclosed(&self, walk: &[usize], budget: &Budget) -> Result<Option<BTreeSet<usize>>, Error> {
        let edge = |a: usize, b: usize| (a.min(b), a.max(b));
        let barriers: HashSet<_> = (0..walk.len())
            .map(|i| edge(walk[i], walk[(i + 1) % walk.len()]))
            .collect();
        let mut pending = vec![self.left[&(walk[0], walk[1])]];
        let mut interior = BTreeSet::new();
        while let Some(index) = pending.pop() {
            budget.check()?;
            if !interior.insert(index) {
                continue;
            }
            let face = self.faces[index];
            for i in 0..4 {
                let (a, b) = (face[i], face[(i + 1) % 4]);
                if !barriers.contains(&edge(a, b))
                    && let Some(&other) = self.left.get(&(b, a))
                {
                    pending.push(other);
                }
            }
        }
        let mut incidence = HashMap::new();
        for &index in &interior {
            budget.check()?;
            let face = self.faces[index];
            for i in 0..4 {
                *incidence
                    .entry(edge(face[i], face[(i + 1) % 4]))
                    .or_insert(0) += 1;
            }
        }
        let boundary: HashSet<_> = incidence
            .into_iter()
            .filter_map(|(e, n)| (n == 1).then_some(e))
            .collect();
        Ok((boundary == barriers).then_some(interior))
    }
}

pub(crate) fn build(
    ring: &[Point],
    counts: &[i32],
    chords: &[(usize, usize)],
    budget: &Budget,
) -> Result<Vec<Input>, Error> {
    budget.check()?;
    if counts.len() != ring.len()
        || chords
            .iter()
            .any(|&(a, b)| a >= ring.len() || b >= ring.len() || a == b)
    {
        return Err(Error::Invalid("Invalid pole grid fan evidence"));
    }
    if counts.len() < 4
        || counts.iter().any(|&n| !(1..=3).contains(&n))
        || counts.iter().map(|&n| n - 2).sum::<i32>() != 3
    {
        return Ok(Vec::new());
    }
    let atlas = Atlas::new(counts.len() / 2, budget)?;
    let chords: HashSet<_> = chords.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
    let mut results = Vec::new();
    for &(start, following) in &atlas.edges {
        budget.check()?;
        if atlas.sectors[start] != 0 || atlas.neighbors[start].len() != 4 {
            continue;
        }
        let Some(walk) = atlas.walk(start, following, counts) else {
            continue;
        };
        let Some(interior) = atlas.enclosed(&walk, budget)? else {
            continue;
        };
        let visited: HashSet<_> = walk.iter().copied().collect();
        let mut vertices = walk;
        let additional: BTreeSet<_> = interior
            .iter()
            .flat_map(|&i| atlas.faces[i])
            .filter(|v| !visited.contains(v))
            .collect();
        vertices.extend(additional);
        let indices: HashMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let faces: Vec<Vec<_>> = interior
            .iter()
            .map(|&i| atlas.faces[i].iter().map(|v| indices[v]).collect())
            .collect();
        if faces.iter().any(|f| {
            (0..4).any(|i| {
                let (a, b) = (f[i], f[(i + 1) % 4]);
                chords.contains(&(a.min(b), a.max(b)))
            })
        }) {
            continue;
        }
        let uv: Vec<_> = vertices.iter().map(|&v| atlas.points[v]).collect();
        let fitted = BoundaryFit::new(&uv[..ring.len()], ring)?;
        let mut points = ring.to_vec();
        points.extend(uv[ring.len()..].iter().map(|&p| fitted.position(p)));
        results.push((ring.len(), points, faces));
    }
    Ok(results)
}
