// SPDX-License-Identifier: CC0-1.0
//! Exact reflection correspondence over owned coordinates and rows, shared by projection.
//!
//! A mesh is exactly symmetric under a mask when every point has one unique reflected
//! match within the tolerance and every face and loose edge, mapped through those
//! matches, is again a face or edge of the mesh. The spatial match runs first so that a
//! sculpted (asymmetric) mesh fails at its first unmatched point without paying for the
//! row tables, which a 400k-vertex mesh needs only when its points do match.
use crate::budget::{Budget, valid_seconds};
use crate::errors::Error;
use crate::geometric::Node;
use crate::mesh_input::MeshInput;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

use crate::Point64;

/// Reflection keeps the tessellation anchored at the same corner.
pub(crate) fn reversed_winding(face: &[usize]) -> impl Iterator<Item = &usize> {
    face.iter().take(1).chain(face.iter().skip(1).rev())
}
const PARALLEL_POINTS: usize = 4096;
/// Largest distance at which a point matches its mirror image; Python's
/// `symmetry.MIRROR_DISTANCE` must equal it (exported as `MIRROR_DISTANCE`).
pub(crate) const MIRROR_DISTANCE: f64 = 0.00002;
/// Pads a row key below four distinct vertices; row indices must stay below it.
const NONE: u32 = u32::MAX;

/// A row supplier appends row `index`'s vertex indices to the buffer it is given.
type Row<'a> = dyn Fn(usize, &mut Vec<usize>) + Sync + 'a;

/// Whether a rim reflection can extend to the whole quad layout, judged from
/// connectivity alone. `rim[i]` is the rim vertex that rim vertex `i` reflects to.
///
/// One mirror axis reverses the rim's direction and two preserve it (a half turn). The
/// face on one side of an edge must map to the face on the image edge taken in that
/// direction, which fixes the images of its other two corners. Returns false only for a
/// definite contradiction: an image edge without such a face, a vertex or face needing
/// two images, or two sharing one. A layout this walk cannot cover (a rim map that keeps
/// no direction, a rim edge without a face, a non-quad) returns true.
pub(crate) fn extends(rim: &[usize], count: usize, faces: &[Vec<usize>]) -> bool {
    faces.iter().any(|f| f.len() != 4) || extend_map(rim, count, faces, None).is_ok()
}

const INCOMPATIBLE_TOPOLOGY: Error = Error::Solve(
    "With the fixed border, this proposed fill could not match its faces under the enabled symmetry.",
    0,
);

/// Extend the established outer-rim pairing through the generated face cycles.
/// An uncovered component is inconclusive. A contradiction rejects this topology.
pub(crate) fn extend_map(
    rim: &[usize],
    count: usize,
    faces: &[Vec<usize>],
    budget: Option<&Budget>,
) -> Result<Option<Vec<usize>>, Error> {
    const UNSET: usize = usize::MAX;
    let check = || budget.map_or(Ok(()), Budget::check);
    check()?;
    let boundary = rim.len();
    if boundary < 3 || boundary > count || rim.iter().any(|&v| v >= boundary) {
        return Ok(None);
    }
    let mut edges = std::collections::HashMap::with_capacity(faces.len() * 4);
    for (index, face) in faces.iter().enumerate() {
        check()?;
        if face.len() < 3 || face.iter().any(|&v| v >= count) {
            return Ok(None);
        }
        for corner in 0..face.len() {
            if edges
                .insert(
                    (face[corner], face[(corner + 1) % face.len()]),
                    (index, corner),
                )
                .is_some()
            {
                return Ok(None);
            }
        }
    }
    let mut image = vec![UNSET; count];
    let mut source = vec![UNSET; count];
    for (vertex, &other) in rim.iter().enumerate() {
        if source[other] != UNSET {
            return Ok(None);
        }
        image[vertex] = other;
        source[other] = vertex;
    }
    // Whether the rim map runs against the rim's own direction, at every rim edge.
    let turns = |forward: bool| {
        (0..boundary).all(|vertex| {
            let (from, to) = (rim[vertex], rim[(vertex + 1) % boundary]);
            if forward {
                (from + 1) % boundary == to
            } else {
                (to + 1) % boundary == from
            }
        })
    };
    let reversed = turns(false);
    if !reversed && !turns(true) {
        return Ok(None);
    }
    let mut face_image = vec![UNSET; faces.len()];
    let mut face_source = vec![UNSET; faces.len()];
    let mut pending = Vec::new();
    for vertex in 0..boundary {
        let next = (vertex + 1) % boundary;
        match (
            edges.contains_key(&(vertex, next)),
            edges.contains_key(&(next, vertex)),
        ) {
            (true, false) => pending.push((vertex, next)),
            (false, true) => pending.push((next, vertex)),
            _ => return Ok(None),
        }
    }
    while let Some(edge) = pending.pop() {
        check()?;
        let (face, corner) = edges[&edge];
        let target = if reversed {
            (image[edge.1], image[edge.0])
        } else {
            (image[edge.0], image[edge.1])
        };
        let Some(&(other, start)) = edges.get(&target) else {
            return Err(INCOMPATIBLE_TOPOLOGY);
        };
        if face_image[face] == other {
            continue;
        }
        if face_image[face] != UNSET || face_source[other] != UNSET {
            return Err(INCOMPATIBLE_TOPOLOGY);
        }
        face_image[face] = other;
        face_source[other] = face;
        let size = faces[face].len();
        if faces[other].len() != size {
            return Err(INCOMPATIBLE_TOPOLOGY);
        }
        for from in 2..size {
            let to = if reversed { size + 1 - from } else { from };
            let vertex = faces[face][(corner + from) % size];
            let target = faces[other][(start + to) % size];
            if image[vertex] == UNSET && source[target] == UNSET {
                image[vertex] = target;
                source[target] = vertex;
            } else if image[vertex] != target {
                return Err(INCOMPATIBLE_TOPOLOGY);
            }
        }
        for side in 1..size {
            let twin = (
                faces[face][(corner + side + 1) % size],
                faces[face][(corner + side) % size],
            );
            if edges.contains_key(&twin) {
                pending.push(twin);
            }
        }
    }
    Ok((!image.contains(&UNSET) && !face_image.contains(&UNSET)).then_some(image))
}

pub(crate) enum DiskPartners {
    Complete(Vec<Vec<usize>>),
    Inconclusive,
    Incompatible,
}

/// Derive interior partners from the fixed boundary and polygon incidence.
/// Coordinates of generated interior vertices do not participate in matching.
pub(crate) fn disk_partners(
    boundary: usize,
    points: &[crate::Point],
    faces: &[Vec<usize>],
    masks: &[u8],
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<DiskPartners, Error> {
    if masks.is_empty() || boundary < 3 || boundary > points.len() {
        return Ok(DiskPartners::Inconclusive);
    }
    let budget = Budget::start(seconds);
    let rim = points[..boundary]
        .iter()
        .map(|p| p.map(f64::from))
        .collect::<Vec<_>>();
    let Some(maps) = maps(
        &rim,
        &[(0..boundary).collect()],
        masks,
        tolerance,
        budget.remaining(),
    )?
    else {
        return Ok(DiskPartners::Inconclusive);
    };
    let mut partners = Vec::with_capacity(maps.len());
    for rim in maps {
        match extend_map(&rim, points.len(), faces, Some(&budget)) {
            Ok(Some(map)) => partners.push(map),
            Ok(None) => return Ok(DiskPartners::Inconclusive),
            Err(Error::Timeout) => return Err(Error::Timeout),
            Err(_) => return Ok(DiskPartners::Incompatible),
        }
    }
    Ok(DiskPartners::Complete(partners))
}

/// Each reflection averages the two placements in one coordinate frame. Disk
/// automorphisms induced by commuting rim reflections commute throughout the disk.
pub(crate) fn fit_partners(
    points: &mut [crate::Point],
    boundary: usize,
    masks: &[u8],
    maps: &[Vec<usize>],
) {
    for (&mask, map) in masks.iter().zip(maps) {
        for (i, &j) in map.iter().enumerate().skip(boundary) {
            if i > j {
                continue;
            }
            for (axis, coordinate) in points[i].into_iter().enumerate() {
                let sign = if mask & (1 << axis) == 0 { 1. } else { -1. };
                let value = 0.5 * f64::from(coordinate) + 0.5 * sign * f64::from(points[j][axis]);
                points[i][axis] = value as f32;
                points[j][axis] = (sign * value) as f32;
            }
        }
    }
}

pub(crate) fn maps(
    points: &[Point64],
    faces: &[Vec<usize>],
    masks: &[u8],
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Option<Vec<Vec<usize>>>, Error> {
    maps_from_rows(
        points,
        faces.len(),
        &|row, buf| buf.extend_from_slice(&faces[row]),
        masks,
        tolerance,
        seconds,
    )
}

/// Apply an established disk reflection before the caller's geometric checks.
pub(crate) fn fit_disk(
    boundary: usize,
    points: &mut [crate::Point],
    faces: &[Vec<usize>],
    masks: &[u8],
    tolerance: f64,
    budget: &Budget,
) -> Result<bool, Error> {
    if masks.is_empty() {
        return Ok(true);
    }
    match disk_partners(
        boundary,
        points,
        faces,
        masks,
        tolerance,
        budget.remaining(),
    )? {
        DiskPartners::Complete(maps) => {
            fit_partners(points, boundary, masks, &maps);
            Ok(true)
        }
        DiskPartners::Incompatible => Ok(false),
        DiskPartners::Inconclusive => {
            let doubles = points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>();
            Ok(generated_maps(
                boundary,
                &doubles,
                faces,
                masks,
                tolerance,
                budget.remaining(),
            )?
            .is_some())
        }
    }
}

/// For a generated disk the fixed rim determines the face correspondence even
/// when the spatial index cannot distinguish neighboring interior vertices.
pub(crate) fn generated_maps(
    boundary: usize,
    points: &[Point64],
    faces: &[Vec<usize>],
    masks: &[u8],
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Option<Vec<Vec<usize>>>, Error> {
    let budget = Budget::start(seconds);
    let spatial = maps(points, faces, masks, tolerance, seconds)?;
    if spatial.is_some() || boundary < 3 || boundary > points.len() {
        return Ok(spatial);
    }
    let Some(rims) = maps_from_rows(
        &points[..boundary],
        0,
        &|_, _| (),
        masks,
        tolerance,
        budget.remaining(),
    )?
    else {
        return Ok(None);
    };
    let mut result = Vec::new();
    for (&mask, rim) in masks.iter().zip(rims) {
        budget.check()?;
        let map = match extend_map(&rim, points.len(), faces, Some(&budget)) {
            Ok(Some(map)) => map,
            Err(Error::Timeout) => return Err(Error::Timeout),
            _ => return Ok(None),
        };
        if !map.iter().enumerate().all(|(i, &j)| {
            (0..3)
                .map(|k| {
                    let sign = if mask & (1 << k) == 0 { 1. } else { -1. };
                    (sign * points[i][k] - points[j][k]).powi(2)
                })
                .sum::<f64>()
                <= tolerance * tolerance
        }) {
            return Ok(None);
        }
        result.push(map);
    }
    budget.check()?;
    Ok(Some(result))
}

fn maps_from_rows(
    points: &[Point64],
    row_count: usize,
    row: &Row<'_>,
    masks: &[u8],
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Option<Vec<Vec<usize>>>, Error> {
    if !tolerance.is_finite() || tolerance < 0.0 || !valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid reflection tolerance or budget"));
    }
    let budget = Budget::start(seconds);
    let check = || budget.check();
    check()?;
    if masks.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let mut prepared = Correspondence::new(points, row_count, row, &check)?;
    let mut maps = Vec::with_capacity(masks.len());
    for &mask in masks {
        let Some(mapping) = prepared.mapping(mask, tolerance, &check)? else {
            return Ok(None);
        };
        maps.push(mapping);
    }
    check()?;
    Ok(Some(maps))
}

/// Coordinates, spatial index and topology facts shared across independent axes.
struct Correspondence<'a> {
    points: &'a [Point64],
    tree: Option<Box<Node>>,
    row_count: usize,
    row: &'a Row<'a>,
    sets: Option<RowSets>,
}
impl<'a> Correspondence<'a> {
    fn new(
        points: &'a [Point64],
        row_count: usize,
        row: &'a Row<'a>,
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<Self, Error> {
        if points.len() >= NONE as usize {
            return Err(Error::Invalid("Reflection rows exceed the key range"));
        }
        if points.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::Invalid("Reflection coordinates must be finite"));
        }
        validate_rows(points.len(), row_count, row, check)?;
        let mut order: Vec<_> = (0..points.len()).collect();
        let tree = Node::build(&mut order, points, 0);
        check()?;
        Ok(Self {
            points,
            tree,
            row_count,
            row,
            sets: None,
        })
    }
    fn mapping(
        &mut self,
        mask: u8,
        tolerance: f64,
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<Option<Vec<usize>>, Error> {
        check()?;
        let mapping =
            match spatial_mapping(self.tree.as_deref(), self.points, mask, tolerance, check) {
                Ok(mapping) => mapping,
                Err(Error::Mismatch) => {
                    check()?;
                    return Ok(None);
                }
                Err(error) => return Err(error),
            };
        if self.sets.is_none() {
            self.sets = Some(RowSets::build(self.row_count, self.row, check)?);
        }
        let Some(sets) = &self.sets else {
            unreachable!()
        };
        match sets.maps_rows(&mapping, self.row_count, self.row, check) {
            Ok(()) => {
                check()?;
                Ok(Some(mapping))
            }
            Err(Error::Mismatch) => {
                check()?;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}

fn validate_rows(
    vertices: usize,
    row_count: usize,
    row: &Row<'_>,
    check: &impl Fn() -> Result<(), Error>,
) -> Result<(), Error> {
    let mut buffer = Vec::new();
    for index in 0..row_count {
        if index % 1024 == 0 {
            check()?;
        }
        buffer.clear();
        row(index, &mut buffer);
        if buffer.iter().any(|&v| v >= vertices) {
            return Err(Error::Invalid("Reflection face row outside points"));
        }
    }
    Ok(())
}

/// The unique match of every point reflected by `mask`. Exact matches take
/// precedence when tolerance neighborhoods overlap. Partners must match each other.
fn spatial_mapping(
    tree: Option<&Node>,
    points: &[Point64],
    mask: u8,
    tolerance: f64,
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<Vec<usize>, Error> {
    let find = |found: &mut Vec<usize>, index: usize| -> Result<usize, Error> {
        check()?;
        let target: Point64 = std::array::from_fn(|axis| {
            if mask & (1 << axis) != 0 {
                -points[index][axis]
            } else {
                points[index][axis]
            }
        });
        found.clear();
        if let Some(tree) = tree {
            tree.within(points, target, tolerance, found);
        }
        if found.len() > 1 {
            found.retain(|&row| points[row] == target);
        }
        match found[..] {
            [row] => Ok(row),
            _ => Err(Error::Mismatch),
        }
    };
    let mapping: Vec<usize> = if points.len() >= PARALLEL_POINTS {
        (0..points.len())
            .into_par_iter()
            .map_init(Vec::new, find)
            .collect::<Result<_, _>>()?
    } else {
        let mut found = Vec::new();
        (0..points.len())
            .map(|index| find(&mut found, index))
            .collect::<Result<_, _>>()?
    };
    for (index, &partner) in mapping.iter().enumerate() {
        if index % 128 == 0 {
            check()?;
        }
        if mapping[partner] != index {
            return Err(Error::Mismatch);
        }
    }
    Ok(mapping)
}

/// Connectivity and vertex identities are unchanged by coordinate relaxation.
pub(crate) fn same_spatial_maps(
    points: &[crate::Point],
    masks: &[u8],
    maps: &[Vec<usize>],
    tolerance: f64,
    budget: &Budget,
) -> Result<bool, Error> {
    budget.check()?;
    if points.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Error::Invalid("Reflection coordinates must be finite"));
    }
    if masks.len() != maps.len() {
        return Ok(false);
    }
    for (&mask, map) in masks.iter().zip(maps) {
        if map.len() != points.len() {
            return Ok(false);
        }
        for (i, &j) in map.iter().enumerate() {
            if i % 128 == 0 {
                budget.check()?;
            }
            if j >= points.len() || map[j] != i {
                return Ok(false);
            }
            let distance = (0..3)
                .map(|k| {
                    let sign = if mask & (1 << k) == 0 { 1. } else { -1. };
                    (sign * f64::from(points[i][k]) - f64::from(points[j][k])).powi(2)
                })
                .sum::<f64>();
            if distance > tolerance * tolerance {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// A row's vertex set: sorted and deduplicated, padded to four entries when it fits.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Small([u32; 4]),
    Large(Vec<u32>),
}

fn canonical(indices: &[usize], scratch: &mut Vec<u32>) -> Key {
    scratch.clear();
    scratch.extend(indices.iter().map(|&v| v as u32));
    scratch.sort_unstable();
    scratch.dedup();
    if scratch.len() <= 4 {
        let mut key = [NONE; 4];
        key[..scratch.len()].copy_from_slice(scratch);
        Key::Small(key)
    } else {
        Key::Large(scratch.clone())
    }
}

/// Every row's vertex set, sorted for binary search; n-gons beyond quads are kept apart.
struct RowSets {
    small: Vec<[u32; 4]>,
    large: Vec<Vec<u32>>,
}

impl RowSets {
    fn build(
        row_count: usize,
        row: &Row<'_>,
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<Self, Error> {
        let keys: Vec<Key> = (0..row_count)
            .into_par_iter()
            .map_init(
                || (Vec::new(), Vec::new()),
                |(buffer, scratch), index| {
                    if index % 1024 == 0 {
                        check()?;
                    }
                    buffer.clear();
                    row(index, buffer);
                    Ok(canonical(buffer, scratch))
                },
            )
            .collect::<Result<_, Error>>()?;
        let mut sets = Self {
            small: Vec::with_capacity(keys.len()),
            large: Vec::new(),
        };
        for key in keys {
            match key {
                Key::Small(key) => sets.small.push(key),
                Key::Large(key) => sets.large.push(key),
            }
        }
        check()?;
        sets.small.par_sort_unstable();
        sets.large.sort_unstable();
        check()?;
        Ok(sets)
    }

    fn contains(&self, key: &Key) -> bool {
        match key {
            Key::Small(key) => self.small.binary_search(key).is_ok(),
            Key::Large(key) => self.large.binary_search(key).is_ok(),
        }
    }

    /// `Error::Mismatch` at the first row `mapping` does not carry onto a row's vertex set.
    fn maps_rows(
        &self,
        mapping: &[usize],
        row_count: usize,
        row: &Row<'_>,
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<(), Error> {
        (0..row_count).into_par_iter().try_for_each_init(
            || (Vec::new(), Vec::new()),
            |(buffer, scratch), index| {
                if index % 1024 == 0 {
                    check()?;
                }
                buffer.clear();
                row(index, buffer);
                for vertex in buffer.iter_mut() {
                    *vertex = mapping[*vertex];
                }
                if self.contains(&canonical(buffer, scratch)) {
                    Ok(())
                } else {
                    Err(Error::Mismatch)
                }
            },
        )
    }
}

/// Whole captured graph, including loose edges. Each mask has its own success or
/// mismatch, while coordinate conversion, spatial index and row sets are shared.
#[pyfunction]
pub fn mesh_reflection_maps(
    py: Python<'_>,
    mesh: &MeshInput,
    masks: Vec<u8>,
    tolerance: f64,
    seconds: Option<f64>,
) -> PyResult<Vec<Option<Py<PyBytes>>>> {
    let result = py
        .detach(|| -> Result<Vec<Option<Vec<u8>>>, Error> {
            if !tolerance.is_finite() || tolerance < 0. || !valid_seconds(seconds) {
                return Err(Error::Invalid("Invalid reflection tolerance or budget"));
            }
            let budget = Budget::start(seconds);
            budget.check()?;
            if mesh.positions.len() / 3 > i32::MAX as usize {
                return Err(Error::Invalid("Reflection rows exceed int32 storage"));
            }
            if masks.is_empty() {
                return Ok(Vec::new());
            }
            let points = mesh.points_f64();
            let topology = &mesh.topology;
            let faces = topology.offsets.len() - 1;
            let rows = faces + topology.edges.len() / 2;
            let row = |index: usize, buffer: &mut Vec<usize>| {
                let indices = if index < faces {
                    topology.face_vertices(index)
                } else {
                    let start = (index - faces) * 2;
                    &topology.edges[start..start + 2]
                };
                buffer.extend(indices.iter().map(|&v| v as usize));
            };
            let mut prepared = Correspondence::new(&points, rows, &row, &|| budget.check())?;
            let mut result = Vec::with_capacity(masks.len());
            for mask in masks {
                let mapping = prepared.mapping(mask, tolerance, &|| budget.check())?;
                result.push(mapping.map(|mapping| {
                    mapping
                        .iter()
                        .flat_map(|&v| (v as i32).to_ne_bytes())
                        .collect()
                }));
                budget.check()?;
            }
            Ok(result)
        })
        .map_err(PyErr::from)?;
    Ok(result
        .into_iter()
        .map(|bytes| bytes.map(|bytes| PyBytes::new(py, &bytes).unbind()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_disk_repairs_lopsided_interior_without_moving_the_rim() {
        let mut points = vec![
            [-1., -1., 0.],
            [1., -1., 0.],
            [1., 1., 0.],
            [-1., 1., 0.],
            [-0.2, -0.4, 0.1],
            [0.7, -0.4, 0.3],
            [0.6, 0.4, 0.3],
            [-0.3, 0.4, 0.1],
        ];
        let faces = vec![
            vec![0, 1, 5, 4],
            vec![1, 2, 6, 5],
            vec![2, 3, 7, 6],
            vec![3, 0, 4, 7],
            vec![4, 5, 6, 7],
        ];
        let rim = points[..4].to_vec();
        assert_eq!(
            extend_map(
                &[1, 0, 3, 2],
                points.len(),
                &faces,
                Some(&Budget::start(Some(0.)))
            ),
            Err(Error::Timeout)
        );
        let DiskPartners::Complete(maps) =
            disk_partners(4, &points, &faces, &[1, 2, 3], MIRROR_DISTANCE, None).unwrap()
        else {
            panic!("expected complete correspondence")
        };
        fit_partners(&mut points, 4, &[1, 2, 3], &maps);
        assert_eq!(points[..4], rim);
        for (mask, map) in [1, 2, 3].into_iter().zip(maps) {
            for (i, j) in map.into_iter().enumerate() {
                for (axis, coordinate) in points[i].into_iter().enumerate() {
                    assert_eq!(
                        points[j][axis],
                        if mask & (1 << axis) == 0 {
                            coordinate
                        } else {
                            -coordinate
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn correspondence_duplicates_faces_and_deadline() {
        let points = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let faces = vec![vec![0, 1, 2]];
        assert_eq!(
            maps(&points, &faces, &[1], 1e-5, None).unwrap(),
            Some(vec![vec![1, 0, 2]])
        );
        let small = points.map(|point| point.map(|value| value * 1e-6));
        assert_eq!(
            maps(&small, &faces, &[1], 1e-5, None).unwrap(),
            Some(vec![vec![1, 0, 2]])
        );
        assert_eq!(
            maps(&points, &[vec![0, 2]], &[1], 1e-5, None).unwrap(),
            None
        );
        assert_eq!(maps(&[[0.0; 3]; 2], &[], &[1], 0.0, None).unwrap(), None);
        assert_eq!(
            maps(&points, &faces, &[1], 1e-5, Some(0.0)),
            Err(Error::Timeout)
        );
    }

    #[test]
    fn parallel_correspondence() {
        let points: Vec<_> = (0..5000).map(|i| [i as f64 - 2499.5, 0.0, 0.0]).collect();
        let result = maps(&points, &[], &[1], 1e-6, None).unwrap().unwrap();
        assert_eq!(result[0], (0..5000).rev().collect::<Vec<_>>());
    }

    #[test]
    fn packed_graph_checks_loose_edges_and_invalid_options() {
        let points = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let packed = [0, 1, 2, 0, 2, 1, 2];
        let offsets = [0, 3, 5, 7];
        let row = |i: usize, buffer: &mut Vec<usize>| {
            buffer.extend_from_slice(&packed[offsets[i]..offsets[i + 1]])
        };
        assert_eq!(
            maps_from_rows(&points, 3, &row, &[1], 1e-5, None).unwrap(),
            Some(vec![vec![1, 0, 2]])
        );
        assert_eq!(
            maps_from_rows(&points, 2, &row, &[1], 1e-5, None).unwrap(),
            None
        );
        for tolerance in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                maps_from_rows(&points, 3, &row, &[1], tolerance, None),
                Err(Error::Invalid(_))
            ));
        }
        assert_eq!(
            maps_from_rows(&points, 3, &row, &[1], 1e-5, Some(0.)),
            Err(Error::Timeout)
        );
    }

    #[test]
    fn rows_are_validated_before_an_asymmetric_mesh_fails() {
        // Point 2 has no X mirror; the row still names a vertex outside the points.
        let points = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]];
        assert!(matches!(
            maps(&points, &[vec![0, 1, 7]], &[1], 1e-5, None),
            Err(Error::Invalid(_))
        ));
        assert_eq!(maps(&points, &[vec![0, 1, 2]], &[1], 1e-5, None), Ok(None));
    }

    #[test]
    fn ngons_and_degenerate_rows_keep_set_semantics() {
        // A pentagon fan around the origin is X-symmetric as a vertex set.
        let points = [
            [0.0, 0.0, 0.0],
            [-2.0, -1.0, 0.0],
            [2.0, -1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
        ];
        let pentagon = vec![vec![1, 2, 4, 5, 3]];
        assert_eq!(
            maps(&points, &pentagon, &[1], 1e-5, None).unwrap(),
            Some(vec![vec![0, 2, 1, 4, 3, 5]])
        );
        // A quad listing a vertex twice is compared as the three-vertex set it names.
        let degenerate = vec![vec![1, 2, 4, 4], vec![1, 2, 3]];
        assert!(
            maps(&points, &degenerate, &[1], 1e-5, None)
                .unwrap()
                .is_some()
        );
        assert_eq!(
            maps(&points, &[vec![1, 2, 4]], &[1], 1e-5, None).unwrap(),
            None
        );
    }
}
