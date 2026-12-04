//! Visibility-center fan, homothetic rings and bounded projection backtracking.
use crate::budget::{Budget, valid_seconds};
use crate::errors::Error;
use crate::vector::{cross, dot, orient, sub};
use crate::{Point, Point64};
use pyo3::prelude::*;

type Layout = (Vec<Point64>, Vec<Vec<usize>>, Vec<usize>);
type Blend = Option<(Vec<Point>, Vec<Vec<usize>>, f32)>;

fn area_center(points: &[[f64; 2]]) -> Option<[f64; 2]> {
    let origin = *points.first()?;
    let (mut area, mut sum) = (0., [0.; 2]);
    for i in 0..points.len() {
        let a = [points[i][0] - origin[0], points[i][1] - origin[1]];
        let next = points[(i + 1) % points.len()];
        let b = [next[0] - origin[0], next[1] - origin[1]];
        let weight = a[0] * b[1] - a[1] * b[0];
        area += weight;
        for axis in 0..2 {
            sum[axis] += weight * (a[axis] + b[axis]);
        }
    }
    (area > 0.).then(|| std::array::from_fn(|i| origin[i] + sum[i] / (3. * area)))
}

/// Center used by explicit rings and density fans. Match mathutils rounding for these
/// callers, including the first-edge projection basis on a nonplanar rim.
#[pyfunction]
pub(crate) fn fan_center(ring: Vec<Point>, normal: Point) -> PyResult<Point> {
    visible_center(&ring, normal)
}

pub(crate) fn visible_center(ring: &[Point], normal: Point) -> PyResult<Point> {
    use crate::vector::{add, mathutils_dot, mathutils_length, mathutils_normalized, scale};
    if ring.len() < 3 || ring.iter().flatten().chain(&normal).any(|v| !v.is_finite()) {
        return Err(Error::Invalid("Invalid fan border").into());
    }
    let origin = ring[0];
    let u = mathutils_normalized(sub(ring[1], origin));
    let v = cross(normal, u);
    let xy: Vec<Point> = ring
        .iter()
        .map(|&p| {
            let d = sub(p, origin);
            [mathutils_dot(d, u) as f32, mathutils_dot(d, v) as f32, 0.]
        })
        .collect();
    let centroid = |polygon: &[Point]| {
        let points: Vec<_> = polygon
            .iter()
            .map(|p| [f64::from(p[0]), f64::from(p[1])])
            .collect();
        area_center(&points).map(|p| [p[0] as f32, p[1] as f32, 0.])
    };
    let edges = || xy.iter().copied().zip(xy.iter().copied().cycle().skip(1));
    let center = if let Some(c) = centroid(&xy)
        && edges().all(|(a, b)| cross(sub(b, a), sub(c, a))[2] > 0.)
    {
        c
    } else {
        let r = (2. * xy.iter().copied().map(mathutils_length).fold(0., f64::max)) as f32;
        let mut polygon = vec![[-r, -r, 0.], [r, -r, 0.], [r, r, 0.], [-r, r, 0.]];
        for (a, b) in edges() {
            let edge = sub(b, a);
            let mut clipped = Vec::new();
            for (&p, &q) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
                let first = f64::from(cross(edge, sub(p, a))[2]);
                let second = f64::from(cross(edge, sub(q, a))[2]);
                if first >= 0. {
                    clipped.push(p);
                }
                if (first < 0.) != (second < 0.) {
                    clipped.push(add(p, scale(sub(q, p), first / (first - second))));
                }
            }
            if clipped.is_empty() {
                return Err(Error::Solve("The outline bends inward too far for every face to meet at one center without crossing the border. A grid or triangle fill is needed.", 0).into());
            }
            polygon = clipped;
        }
        centroid(&polygon).ok_or(Error::Solve(
            "The common visible center has no positive area.",
            0,
        ))?
    };
    Ok(add(
        add(origin, scale(u, center[0].into())),
        scale(v, center[1].into()),
    ))
}

fn inset_layout(
    ring: &[Point64],
    normal: Point64,
    check: &impl Fn() -> Result<(), Error>,
) -> Result<Layout, Error> {
    let perimeter = (0..ring.len())
        .map(|i| {
            let d = sub(ring[(i + 1) % ring.len()], ring[i]);
            dot(d, d).sqrt()
        })
        .sum::<f64>();
    let area = (0..ring.len())
        .map(|i| {
            dot(
                normal,
                cross(
                    sub(ring[i], ring[0]),
                    sub(ring[(i + 1) % ring.len()], ring[0]),
                ),
            )
        })
        .sum::<f64>()
        * 0.5;
    if area <= 0. || perimeter <= 0. {
        return Err(Error::Solve("The border has no positive area.", 0));
    }
    let spacing = perimeter / ring.len() as f64;
    let layers = (2. * area / perimeter / spacing).round_ties_even().max(1.) as usize;
    let step = 2. * area / perimeter / layers as f64;
    let mut points = ring.to_vec();
    let mut outer: Vec<_> = (0..ring.len()).collect();
    let mut faces = Vec::new();
    for _ in 1..layers {
        check()?;
        let previous: Vec<_> = outer.iter().map(|&i| points[i]).collect();
        let directions: Vec<_> = (0..ring.len())
            .map(|i| {
                let d = sub(previous[(i + 1) % ring.len()], previous[i]);
                let length = dot(d, d).sqrt();
                d.map(|v| v / length)
            })
            .collect();
        let mut candidate = Vec::with_capacity(ring.len());
        for i in 0..ring.len() {
            let a = cross(normal, directions[(i + ring.len() - 1) % ring.len()]);
            let b = cross(normal, directions[i]);
            let denominator = 1. + dot(a, b);
            if denominator < 1e-6 {
                break;
            }
            candidate.push(std::array::from_fn(|j| {
                previous[i][j] + (a[j] + b[j]) * step / denominator
            }));
        }
        if candidate.len() != ring.len()
            || (0..ring.len()).any(|i| {
                dot(
                    sub(candidate[(i + 1) % ring.len()], candidate[i]),
                    directions[i],
                ) <= 0.
            })
        {
            break;
        }
        let (_, xy) = crate::boundary_fill::projected(&candidate, normal)?;
        match crate::boundary_fill::simple(&xy, check) {
            Ok(()) => {}
            Err(Error::Solve(..)) => break,
            Err(error) => return Err(error),
        }
        let inner: Vec<_> = (points.len()..points.len() + ring.len()).collect();
        let strip: Vec<_> = (0..ring.len())
            .map(|i| {
                vec![
                    outer[i],
                    outer[(i + 1) % ring.len()],
                    inner[(i + 1) % ring.len()],
                    inner[i],
                ]
            })
            .collect();
        let proposed: Vec<Point> = points
            .iter()
            .chain(&candidate)
            .map(|p| p.map(|v| v as f32))
            .collect();
        if strip
            .iter()
            .any(|face| !oriented(&proposed, face, normal.map(|v| v as f32)))
        {
            break;
        }
        points.extend(candidate);
        faces.extend(strip);
        outer = inner;
        let inner_area = (0..outer.len())
            .map(|i| {
                dot(
                    normal,
                    cross(
                        sub(points[outer[i]], ring[0]),
                        sub(points[outer[(i + 1) % outer.len()]], ring[0]),
                    ),
                )
            })
            .sum::<f64>()
            * 0.5;
        if inner_area <= area * 0.25 {
            break;
        }
    }
    Ok((points, faces, outer))
}

pub(crate) fn build(
    ring: &[Point64],
    normal: Point64,
    mixed: bool,
    check: &impl Fn() -> Result<(), Error>,
    max_layers: Option<usize>,
) -> Result<Layout, Error> {
    if max_layers == Some(0) {
        return Err(Error::Invalid("Concentric needs at least one layer"));
    }
    if ring.len() < 3
        || ring
            .iter()
            .flatten()
            .chain(normal.iter())
            .any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("Invalid concentric boundary"));
    }
    check()?;
    let (_, flat) = crate::boundary_fill::projected(ring, normal)?;
    crate::boundary_fill::simple(&flat, check)?;
    let length = dot(normal, normal).sqrt();
    if length == 0. {
        return Err(Error::Solve("The boundary has no facing direction.", 0));
    }
    let normal = normal.map(|v| v / length);
    let axis = (0..3)
        .min_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
        .unwrap();
    let helper = std::array::from_fn(|i| f64::from(i == axis));
    let u = cross(helper, normal);
    let length = dot(u, u).sqrt();
    let u = u.map(|v| v / length);
    let v = cross(normal, u);
    let origin = ring[0];
    let xy: Vec<_> = ring
        .iter()
        .map(|&p| {
            let p = sub(p, origin);
            [dot(p, u), dot(p, v)]
        })
        .collect();
    let extent = xy.iter().flatten().map(|v| v.abs()).fold(0., f64::max);
    if extent == 0. {
        return Err(Error::Solve("The boundary has zero area.", 0));
    }
    let mut region = vec![
        [-extent * 2., -extent * 2.],
        [extent * 2., -extent * 2.],
        [extent * 2., extent * 2.],
        [-extent * 2., extent * 2.],
    ];
    for i in 0..ring.len() {
        check()?;
        let (a, b) = (xy[i], xy[(i + 1) % xy.len()]);
        let mut clipped = Vec::new();
        for j in 0..region.len() {
            let (p, q) = (region[j], region[(j + 1) % region.len()]);
            let (first, second) = (orient(a, b, p), orient(a, b, q));
            if first >= 0. {
                clipped.push(p);
            }
            if (first < 0.) != (second < 0.) {
                let fraction = first / (first - second);
                clipped.push([
                    p[0] + (q[0] - p[0]) * fraction,
                    p[1] + (q[1] - p[1]) * fraction,
                ]);
            }
        }
        region = clipped;
        if region.is_empty() {
            if mixed {
                return inset_layout(ring, normal, check);
            }
            return Err(Error::Solve(
                "This outline has no common visible center for a straight-spoke Concentric fill.",
                0,
            ));
        }
    }
    // Vertex density must not move the center of an unchanged outline. Prefer its
    // area centroid when visible; otherwise use the common visible region's centroid.
    let center = area_center(&xy)
        .filter(|&center| (0..xy.len()).all(|i| orient(xy[i], xy[(i + 1) % xy.len()], center) > 0.))
        .or_else(|| area_center(&region));
    let Some(center) = center else {
        return if mixed {
            inset_layout(ring, normal, check)
        } else {
            Err(Error::Solve(
                "The common visible center has no positive area.",
                0,
            ))
        };
    };
    if (0..xy.len())
        .any(|i| orient(xy[i], xy[(i + 1) % xy.len()], center) <= extent * extent * 1e-12)
    {
        if mixed {
            return inset_layout(ring, normal, check);
        }
        return Err(Error::Solve(
            "The common visible center has no positive clearance.",
            0,
        ));
    }
    let center: Point64 = std::array::from_fn(|i| origin[i] + u[i] * center[0] + v[i] * center[1]);
    let spacing = (0..ring.len())
        .map(|i| {
            let d = sub(ring[i], ring[(i + 1) % ring.len()]);
            dot(d, d).sqrt()
        })
        .sum::<f64>()
        / ring.len() as f64;
    let radius = (ring
        .iter()
        .map(|&p| {
            let d = sub(p, center);
            dot(d, d).sqrt().ln()
        })
        .sum::<f64>()
        / ring.len() as f64)
        .exp();
    let layers = (radius / spacing).round_ties_even().max(1.) as usize;
    let layers = max_layers.map_or(layers, |limit| layers.min(limit));
    let mut points = ring.to_vec();
    let mut outer: Vec<_> = (0..ring.len()).collect();
    let mut faces = Vec::new();
    for level in 1..layers {
        check()?;
        let fraction = 1. - level as f64 / layers as f64;
        let inner: Vec<_> = (points.len()..points.len() + ring.len()).collect();
        points.extend(
            ring.iter()
                .map(|p| std::array::from_fn(|i| center[i] + (p[i] - center[i]) * fraction)),
        );
        faces.extend((0..ring.len()).map(|i| {
            vec![
                outer[i],
                outer[(i + 1) % ring.len()],
                inner[(i + 1) % ring.len()],
                inner[i],
            ]
        }));
        outer = inner;
        if mixed && fraction <= 0.5 {
            break;
        }
    }
    if !mixed {
        let pole = points.len();
        points.push(center);
        faces.extend((0..ring.len()).map(|i| vec![outer[i], outer[(i + 1) % ring.len()], pole]));
        outer.clear();
    }
    Ok((points, faces, outer))
}

#[pyfunction]
#[pyo3(signature=(ring,normal,mixed,seconds,max_layers=None))]
pub(crate) fn concentric_layout(
    py: Python<'_>,
    ring: Vec<Point64>,
    normal: Point64,
    mixed: bool,
    seconds: Option<f64>,
    max_layers: Option<usize>,
) -> PyResult<Layout> {
    if !valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid concentric budget").into());
    }
    let budget = Budget::start(seconds);
    py.detach(|| build(&ring, normal, mixed, &|| budget.check(), max_layers))
        .map_err(Into::into)
}

pub(crate) fn oriented(points: &[Point], face: &[usize], normal: Point) -> bool {
    let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
    crate::face_checks::valid(&polygon)
        && crate::face_checks::triangles(&polygon)
            .into_iter()
            .all(|[a, b, c]| {
                dot(
                    cross(sub(polygon[b], polygon[a]), sub(polygon[c], polygon[a])),
                    normal,
                ) > 0.
            })
}

pub(crate) fn blend(
    base: &[Point],
    target: &[Point],
    boundary: usize,
    faces: &[Vec<usize>],
    normal: Point,
    partial: bool,
    check: &impl Fn() -> Result<(), Error>,
) -> Result<Blend, Error> {
    if base.len() != target.len()
        || boundary > base.len()
        || faces
            .iter()
            .any(|f| !(3..=4).contains(&f.len()) || f.iter().any(|&v| v >= base.len()))
        || base
            .iter()
            .chain(target)
            .flatten()
            .chain(normal.iter())
            .any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("Invalid patch blend input"));
    }
    for fraction in [1., 0.75, 0.5, 0.25, 0.125, 0.0625, 0.] {
        check()?;
        let points: Vec<Point> = base
            .iter()
            .zip(target)
            .enumerate()
            .map(|(row, (a, b))| {
                if row < boundary || fraction == 0. {
                    *a
                } else if fraction == 1. {
                    *b
                } else {
                    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * fraction)
                }
            })
            .collect();
        let mut normalized = Vec::with_capacity(faces.len());
        for (index, face) in faces.iter().enumerate() {
            if index % 64 == 0 {
                check()?;
            }
            let mut face = face.clone();
            if !oriented(&points, &face, normal) && face.len() == 4 {
                face.rotate_left(1);
            }
            if !oriented(&points, &face, normal) {
                break;
            }
            normalized.push(face);
        }
        if normalized.len() == faces.len() {
            return Ok(Some((points, normalized, fraction)));
        }
        if !partial {
            break;
        }
    }
    Ok(None)
}

#[cfg(test)]
#[path = "../../tests/concentric.rs"]
mod tests;

/// Select a physically acceptable fan/ring fill without exporting rejected layers.
#[pyfunction]
#[pyo3(signature=(ring, normal, masks, tolerance, seconds, chart=None, strength=1.))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn concentric_candidate(
    py: Python<'_>,
    ring: Vec<Point64>,
    normal: Point64,
    masks: Vec<u8>,
    tolerance: f64,
    seconds: Option<f64>,
    chart: Option<crate::surface_coordinates::Chart>,
    strength: f32,
) -> PyResult<Option<crate::work_queue::Expanded>> {
    if !valid_seconds(seconds)
        || !tolerance.is_finite()
        || tolerance < 0.
        || !strength.is_finite()
        || strength < 0.
        || masks.iter().any(|&mask| !(1..=7).contains(&mask))
        || masks
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != masks.len()
    {
        return Err(Error::Invalid("Invalid retained Concentric input").into());
    }
    let budget = Budget::start(seconds);
    py.detach(|| {
        let mut limit = None;
        loop {
            let (points, faces, _) = match build(&ring, normal, false, &|| budget.check(), limit) {
                Ok(built) => built,
                Err(Error::Solve(..)) => return Ok(None),
                Err(error) => return Err(error),
            };
            let layers = (points.len() - 1) / ring.len();
            let points: Vec<Point> = points.iter().map(|p| p.map(|v| v as f32)).collect();
            let normal = normal.map(|v| v as f32);
            if let Some(chart) = &chart
                && chart
                    .project_checked(&points, &faces, strength, &budget)?
                    .is_none()
            {
                if layers < 2 {
                    return Ok(None);
                }
                limit = Some(layers / 2);
                continue;
            }
            if crate::validation::trial_checks_owned(&points, &faces, normal, &|| budget.check())?
                != Some(true)
            {
                return Ok(None);
            }
            if crate::reflection::maps(
                &points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>(),
                &faces,
                &masks,
                tolerance,
                budget.remaining(),
            )?
            .is_none()
            {
                return Ok(None);
            }
            return Ok(Some(crate::work_queue::Expanded::mapped(
                ring.len(),
                points,
                faces,
            )));
        }
    })
    .map_err(Into::into)
}
