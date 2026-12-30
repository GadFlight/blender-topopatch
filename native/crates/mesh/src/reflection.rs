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
use rayon::prelude::*;

use crate::Point64;

/// A row's vertex set: sorted and deduplicated, padded to four entries when it fits.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Small([u32; 4]),
    Large(Vec<u32>),
}

/// Reflection keeps the tessellation anchored at the same corner.
pub fn reversed_winding(face: &[usize]) -> impl Iterator<Item = &usize> {
    face.iter().take(1).chain(face.iter().skip(1).rev())
}
const PARALLEL_POINTS: usize = 4096;
/// Largest distance at which a point matches its mirror image; Python's
/// `symmetry.MIRROR_DISTANCE` must equal it (exported as `MIRROR_DISTANCE`).
pub const MIRROR_DISTANCE: f64 = 0.00002;
/// Pads a row key below four distinct vertices; row indices must stay below it.
const NONE: u32 = u32::MAX;

/// A row supplier appends row `index`'s vertex indices to the buffer it is given.
type Row<'a> = dyn Fn(usize, &mut Vec<usize>) + Sync + 'a;

const INCOMPATIBLE_TOPOLOGY: Error = Error::Solve {
    message: "With the fixed border, this proposed fill could not match its faces under the enabled symmetry.",
    reasons: 0,
};

/// Extend the established outer-rim pairing through the generated face cycles.
/// An uncovered component is inconclusive. A contradiction rejects this topology.
pub fn extend_map(
    rim: &[usize],
    count: usize,
    faces: &[Vec<usize>],
    budget: Option<&Budget>,
) -> Result<Option<Vec<usize>>, Error> {
    extend_cycles(rim, count, faces, budget, None)
}

/// A band has several boundary cycles. Its reflection mask sets the winding
/// and each exposed directed edge seeds the walk from its known endpoints.
pub fn extend_cycles(
    rim: &[usize],
    count: usize,
    faces: &[Vec<usize>],
    budget: Option<&Budget>,
    band_mask: Option<u8>,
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
    let reversed = band_mask.map_or_else(|| turns(false), |mask| mask.count_ones() % 2 == 1);
    if band_mask.is_none() && !reversed && !turns(true) {
        return Ok(None);
    }
    let mut face_image = vec![UNSET; faces.len()];
    let mut face_source = vec![UNSET; faces.len()];
    let mut pending = Vec::new();
    if band_mask.is_some() {
        for &(a, b) in edges.keys() {
            if !edges.contains_key(&(b, a)) {
                if a >= boundary || b >= boundary {
                    return Ok(None);
                }
                pending.push((a, b));
            }
        }
        if pending.len() != boundary {
            return Ok(None);
        }
    } else {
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

pub enum DiskPartners {
    Complete(Vec<Vec<usize>>),
    Inconclusive,
    Incompatible,
}

/// Derive interior partners from the fixed boundary and polygon incidence.
/// Coordinates of generated interior vertices do not participate in matching.
pub fn disk_partners(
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
pub fn fit_partners(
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

pub fn maps(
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
pub fn fit_disk(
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
pub fn generated_maps(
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

pub fn maps_from_rows(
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
        check: &(dyn Fn() -> Result<(), Error> + Sync),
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
        check: &(dyn Fn() -> Result<(), Error> + Sync),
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
    check: &dyn Fn() -> Result<(), Error>,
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
    check: &(dyn Fn() -> Result<(), Error> + Sync),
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
pub fn same_spatial_maps(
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
        check: &(dyn Fn() -> Result<(), Error> + Sync),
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
        check: &(dyn Fn() -> Result<(), Error> + Sync),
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

/// Each mask's vertex mapping as native-endian int32 bytes, or `None` where it mismatches.
pub fn mesh_maps(
    mesh: &MeshInput,
    masks: Vec<u8>,
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Vec<Option<Vec<u8>>>, Error> {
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
}
