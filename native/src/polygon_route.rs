//! Polygon sides follow separate existing-edge routes, including reflected side pairs.
use super::{Problem, RegionContext, selection};
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    polygon_fit::Corners,
    source_constraints::Maps,
    source_reflection::SourceReflection,
    vector::{edge, mathutils_dot, mathutils_length, sub},
};
use pyo3::prelude::*;
use std::{
    cmp::Ordering,
    collections::{BTreeSet, BinaryHeap, HashMap, HashSet},
};
#[derive(PartialEq)]
struct Visit(f64, usize);
impl Eq for Visit {}
impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Visit {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0).then(other.1.cmp(&self.1))
    }
}

pub(crate) struct Outline {
    pub sides: Vec<Vec<usize>>,
    pub faces: BTreeSet<usize>,
}
fn neighbors(source: &RegionContext, v: usize) -> impl Iterator<Item = usize> + '_ {
    source
        .mesh
        .vertex_edge_rows(v)
        .iter()
        .filter_map(move |&e| {
            let e = e as usize;
            if source.flags.hidden_edges[e] != 0 || source.linked(e).len() > 2 {
                return None;
            }
            let [a, b] = source.ends(e);
            Some(if a == v { b } else { a })
        })
}
fn side(
    source: &RegionContext,
    start: usize,
    end: usize,
    blocked: &HashSet<usize>,
    hidden: &[bool],
    halfspaces: &[(usize, f64)],
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    let first = source.point(start);
    let direction = sub(source.point(end), first);
    let length = mathutils_length(direction);
    let edges = source.mesh.vertex_edge_rows(start);
    let spacing = crate::vector::python_sum(edges.iter().map(|&e| {
        let [a, b] = source.ends(e as usize);
        f64::from(mathutils_length(sub(source.point(a), source.point(b))) as f32)
    })) / edges.len().max(1) as f64;
    if length <= 1e-10 {
        return Err(Problem::message(
            "Two polygon corners occupy the same position.",
        ));
    }
    let mut distances = HashMap::from([(start, 0.)]);
    let mut previous = HashMap::new();
    let mut queue = BinaryHeap::from([Visit(0., start)]);
    while let Some(Visit(cost, vertex)) = queue.pop() {
        budget.check()?;
        if distances[&vertex] != cost {
            continue;
        }
        if vertex == end {
            let mut chain = vec![end];
            while *chain.last().unwrap() != start {
                chain.push(previous[chain.last().unwrap()]);
            }
            chain.reverse();
            return Ok(chain);
        }
        for other in neighbors(source, vertex) {
            if blocked.contains(&other)
                || hidden[other]
                || other != end
                    && halfspaces
                        .iter()
                        .any(|&(a, sign)| f64::from(source.point(other)[a]) * sign <= 0.)
            {
                continue;
            }
            let p = source.point(other);
            let t = mathutils_dot(sub(p, first), direction) / (length * length);
            let nearest: Point =
                std::array::from_fn(|a| first[a] + direction[a] * t.clamp(0., 1.) as f32);
            let gap = mathutils_length(sub(p, nearest));
            if gap > 0.5 * length + spacing || !(-0.25..=1.25).contains(&t) {
                continue;
            }
            let candidate = cost
                + mathutils_length(sub(p, source.point(vertex)))
                    * (1. + 4. * (gap / spacing.max(1e-12)).powi(2));
            if candidate < distances.get(&other).copied().unwrap_or(f64::INFINITY) {
                distances.insert(other, candidate);
                previous.insert(other, vertex);
                queue.push(Visit(candidate, other));
            }
        }
    }
    Err(Problem::message(
        "No separate visible edge route connects these polygon corners. Space the corners farther apart on one connected surface.",
    ))
}
pub(crate) fn route(
    source: &RegionContext,
    corners: &[usize],
    reflection: &mut SourceReflection,
    budget: &Budget,
) -> Result<Outline, Problem> {
    source.prepare(budget)?;
    let hidden = source.eligibility(budget)?.hidden;
    let corner_set: HashSet<_> = corners.iter().copied().collect();
    let pairs: Vec<_> = corners
        .iter()
        .zip(corners.iter().cycle().skip(1))
        .take(corners.len())
        .map(|(&a, &b)| (a, b))
        .collect();
    let side_keys: HashSet<_> = pairs.iter().map(|&(a, b)| edge(a, b)).collect();
    let maps: HashMap<usize, HashMap<u8, usize>> = corners
        .iter()
        .map(|&v| {
            Ok((
                v,
                reflection
                    .orbit(v, budget)?
                    .into_iter()
                    .map(|(v, m)| (m, v))
                    .collect(),
            ))
        })
        .collect::<Result<_, Error>>()?;
    let masks: Vec<_> = reflection
        .orbit(corners[0], budget)?
        .into_iter()
        .map(|(_, m)| m)
        .filter(|&m| {
            m != 0 && corners.iter().map(|v| maps[v][&m]).collect::<HashSet<_>>() == corner_set
        })
        .collect();
    let mut routes: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut used = HashSet::new();
    for (a, b) in pairs.iter().copied() {
        budget.check()?;
        if routes.contains_key(&edge(a, b)) {
            continue;
        }
        let paired: Vec<_> = masks
            .iter()
            .copied()
            .filter(|mask| edge(maps[&a][mask], maps[&b][mask]) != edge(a, b))
            .collect();
        let first = source.point(a).map(f64::from);
        let second = source.point(b).map(f64::from);
        let halfspaces: Vec<_> = (0..3)
            .filter(|&axis| {
                paired.iter().any(|mask| mask & (1 << axis) != 0)
                    && first[axis] * second[axis] >= 0.
                    && first[axis] + second[axis] != 0.
            })
            .map(|axis| (axis, first[axis] + second[axis]))
            .collect();
        let mut blocked: HashSet<_> = corner_set.union(&used).copied().collect();
        blocked.remove(&a);
        blocked.remove(&b);
        let side = side(source, a, b, &blocked, &hidden, &halfspaces, budget)?;
        let mut images = vec![side.clone()];
        for mask in paired {
            let image = side
                .iter()
                .map(|&v| {
                    reflection
                        .orbit(v, budget)
                        .map(|orbit| orbit.into_iter().find(|(_, m)| *m == mask).unwrap().0)
                })
                .collect::<Result<Vec<_>, _>>()?;
            if !side_keys.contains(&edge(image[0], *image.last().unwrap()))
                || image.iter().any(|&v| hidden[v])
                || image
                    .windows(2)
                    .any(|pair| !neighbors(source, pair[0]).any(|v| v == pair[1]))
            {
                return Err(Problem::message(
                    "Mirrored polygon sides need matching visible existing edges.",
                ));
            }
            images.push(image);
        }
        for image in images {
            let key = edge(image[0], *image.last().unwrap());
            if routes.contains_key(&key) {
                continue;
            }
            if image[1..image.len() - 1]
                .iter()
                .any(|v| used.contains(v) || corner_set.contains(v))
            {
                return Err(Problem::message(
                    "No separate symmetric routes fit these polygon sides.",
                ));
            }
            used.extend(&image[1..image.len() - 1]);
            routes.insert(key, image);
        }
    }
    let sides: Vec<_> = pairs
        .into_iter()
        .map(|(a, b)| {
            let mut side = routes.remove(&edge(a, b)).unwrap();
            if side[0] != a {
                side.reverse();
            }
            side
        })
        .collect();
    let ring: Vec<_> = sides
        .iter()
        .flat_map(|side| side[..side.len() - 1].iter().copied())
        .collect();
    if ring.iter().copied().collect::<HashSet<_>>().len() != ring.len() {
        return Err(Problem::message(
            "The polygon sides overlap. Select more widely separated corners.",
        ));
    }
    let mut barriers = BTreeSet::new();
    for (&a, &b) in ring
        .iter()
        .zip(ring.iter().cycle().skip(1))
        .take(ring.len())
    {
        barriers.extend(
            source
                .mesh
                .vertex_edge_rows(a)
                .iter()
                .filter(|&&e| source.ends(e as usize).contains(&b))
                .map(|&e| e as usize),
        );
    }
    let enclosure = if let Some(&first) = barriers.first() {
        selection::smallest(source, first, &barriers, budget)?
    } else {
        None
    };
    let Some((faces, _)) = enclosure.filter(|(_, edges)| *edges == barriers) else {
        return Err(Problem::message(
            "The routed sides do not enclose one filled patch without holes. Select corners around a single visible surface region.",
        ));
    };
    Ok(Outline { sides, faces })
}

#[pyclass(frozen)]
pub(crate) struct PolygonInput {
    pub source: RegionContext,
    pub frame: Corners,
    pub outline: Outline,
    pub maps: Maps,
    pub constrained: bool,
}
impl PolygonInput {
    pub fn new(
        source: &RegionContext,
        maps: Maps,
        constrained: bool,
        budget: &Budget,
    ) -> Result<Self, Problem> {
        let vertices = source
            .flags
            .selected_vertices
            .iter()
            .enumerate()
            .filter_map(|(v, &selected)| {
                (selected != 0 && source.flags.hidden_vertices[v] == 0).then_some(v)
            })
            .collect();
        let frame = crate::polygon_fit::ordered(source, vertices, budget)?;
        let eligibility = source.eligibility(budget)?;
        if frame.rows.iter().any(|&v| {
            eligibility.hidden[v]
                || source
                    .mesh
                    .vertex_edge_rows(v)
                    .iter()
                    .any(|&e| source.flags.hidden_edges[e as usize] != 0)
        }) {
            return Err(Problem::message(
                "A selected polygon corner touches hidden geometry. Reveal it first.",
            ));
        }
        let mut reflection = SourceReflection::from_validated(
            maps.clone(),
            eligibility.hidden,
            eligibility.open_rim,
            crate::reflection::MIRROR_DISTANCE,
        );
        let outline = route(source, &frame.rows, &mut reflection, budget).map_err(|error| {
            if matches!(error, Problem::Calculation(Error::Reflection)) {
                Problem::SourceReflection(reflection.failed.expect("failed source orbit"))
            } else {
                error
            }
        })?;
        Ok(Self {
            source: source.shared(),
            frame,
            outline,
            maps,
            constrained,
        })
    }
}
#[pymethods]
impl PolygonInput {
    fn corners(&self) -> Vec<usize> {
        self.frame.rows.clone()
    }
    fn sides(&self) -> Vec<Vec<usize>> {
        self.outline.sides.clone()
    }
    fn faces(&self) -> BTreeSet<usize> {
        self.outline.faces.clone()
    }
    fn compatible(
        &self,
        py: Python<'_>,
        source: &RegionContext,
        maps: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        if self.constrained == maps.is_none()
            || !std::sync::Arc::ptr_eq(&self.source.flags, &source.flags)
            || !std::sync::Arc::ptr_eq(&self.source.mesh.positions, &source.mesh.positions)
            || !std::sync::Arc::ptr_eq(&self.source.mesh.topology, &source.mesh.topology)
        {
            return Ok(false);
        }
        if maps.is_none() {
            return Ok(true);
        }
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &source.mesh.topology,
            source.flags.hidden_vertices.len(),
            &Budget::start(None),
        )?;
        Ok(self.maps == maps)
    }
    fn shape(
        &self,
        py: Python<'_>,
        angles: f64,
        equal: f64,
        goal: &str,
        seconds: Option<f64>,
    ) -> PyResult<crate::polygon_shape::PolygonShape> {
        crate::polygon_shape::shape(self, py, angles, equal, goal, seconds)
    }
}
