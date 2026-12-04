//! Assemble an odd-boundary candidate from a retained even remainder.
use crate::{Point, adaptive::Input, budget::Budget, errors::Error, work_queue::Expanded};

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble(
    ring: &[Point],
    core: &Expanded,
    index: usize,
    added: Option<Point>,
    normal: Point,
    masks: &[u8],
    tolerance: f64,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    budget.check()?;
    let count = ring.len();
    let inner = if added.is_some() {
        count + 1
    } else {
        count.saturating_sub(1)
    };
    if count < 5
        || count.is_multiple_of(2)
        || index >= count
        || !core.valid()
        || core.input.0 != inner
        || core.input.1.len() < inner
        || !tolerance.is_finite()
        || tolerance < 0.
        || masks.iter().any(|&mask| !(1..=7).contains(&mask))
        || added.is_some_and(|p| p.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::Invalid("Invalid mixed remainder assembly"));
    }
    let mut boundary = ring.to_vec();
    let triangle;
    let mut mapping: Vec<_>;
    if let Some(point) = added {
        boundary.insert(index + 1, point);
        mapping = (0..index + 1)
            .chain([count])
            .chain(index + 1..count)
            .collect();
        triangle = vec![index, (index + 1) % count, count];
    } else {
        boundary.remove(index);
        mapping = (0..index).chain(index + 1..count).collect();
        triangle = vec![(index + count - 1) % count, index, (index + 1) % count];
    }
    if core.input.1[..inner] != boundary {
        return Err(Error::Invalid(
            "Mixed remainder belongs to another boundary",
        ));
    }
    let mut points = ring.to_vec();
    if let Some(point) = added {
        points.push(point);
    }
    mapping.extend(points.len()..points.len() + core.input.1.len() - inner);
    points.extend_from_slice(&core.input.1[inner..]);
    let mut faces = vec![triangle];
    for face in &core.input.2 {
        budget.check()?;
        faces.push(face.iter().map(|&v| mapping[v]).collect());
    }
    let input: Input = (count, points, faces);
    let symmetric = |points: &[Point]| {
        let points: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
        crate::reflection::maps(&points, &input.2, masks, tolerance, budget.remaining())
            .map(|maps| maps.is_some())
    };
    if added.is_none() {
        return symmetric(&input.1)
            .map(|valid| valid.then(|| Expanded::mapped(count, input.1.clone(), input.2.clone())));
    }
    let mut trials =
        crate::adaptive::FitTrials::new(&input, normal, budget.remaining(), &|| budget.check())?;
    while let Some(points) = trials.next(&|| budget.check())? {
        if crate::validation::trial_checks_owned(&points, &input.2, normal, &|| budget.check())?
            == Some(true)
            && symmetric(&points)?
        {
            return Ok(Some(Expanded::mapped(count, points, input.2.clone())));
        }
    }
    Ok(None)
}
