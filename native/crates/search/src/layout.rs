// SPDX-License-Identifier: CC0-1.0
//! Quad topology templates generated inside parallel native candidate jobs.
use crate::adaptive::Layout;
use crate::errors::Error;
use std::collections::BTreeMap;

/// A width change of `change` (+/-2) between `row` and the next, spread over `span`
/// wide-side edges from `offset`. Ordered by row first, as the planners enumerate them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Transition {
    pub row: usize,
    pub change: i32,
    pub offset: usize,
    pub span: usize,
}

/// A quad template: `width` edges along its first side, `height` rows, the width
/// changes between rows, and the rim vertex where the template starts.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Spec {
    pub width: usize,
    pub height: usize,
    pub transitions: Vec<Transition>,
    pub start: usize,
}
type Uv = [f64; 2];

/// A [`Transition`] within its row.
#[derive(Clone, Copy, Debug)]
struct RowTransition {
    change: i32,
    offset: usize,
    span: usize,
}

pub fn generate(
    spec: &Spec,
    boundary: usize,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Layout, Error> {
    let Spec {
        width,
        height,
        transitions,
        start,
    } = spec;
    let (width, height, start) = (*width, *height, *start);
    if width == 0 || height == 0 || width > boundary || height > boundary || start >= boundary {
        return Err(Error::Invalid("Invalid layout dimensions/start"));
    }
    let RowWidths { changes, widths } = row_widths(width, height, transitions, boundary, &check)?;
    let lower = *widths.last().unwrap();
    if width + lower + 2 * height != boundary {
        return Err(Error::Invalid("Layout boundary count mismatch"));
    }
    let GridRows { mut uv, rows } = grid_rows(&widths, width, height, lower, boundary, &check)?;
    let mut faces = Vec::new();
    for j in 0..height {
        check()?;
        let (top, bottom) = (&rows[j], &rows[j + 1]);
        let Some(edits) = changes.get(&j) else {
            for i in 0..top.len() - 1 {
                faces.push(vec![top[i], top[i + 1], bottom[i + 1], bottom[i]]);
            }
            continue;
        };
        faces.extend(reduction_band(top, bottom, edits, &mut uv)?);
    }
    Ok(Layout {
        width,
        height,
        lower,
        uv,
        faces,
        start,
    })
}

/// Template UVs, boundary first in rim order, and each row's vertex IDs.
struct GridRows {
    uv: Vec<Uv>,
    rows: Vec<Vec<usize>>,
}

/// Boundary UVs in rim order, then each row's vertex IDs; interior rows add their
/// own evenly spaced vertices.
fn grid_rows(
    widths: &[usize],
    width: usize,
    height: usize,
    lower: usize,
    boundary: usize,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<GridRows, Error> {
    let mut uv = Vec::new();
    for i in 0..width {
        uv.push([i as f64 / width as f64, 0.]);
    }
    for j in 0..height {
        uv.push([1., j as f64 / height as f64]);
    }
    for i in 0..lower {
        uv.push([1. - i as f64 / lower as f64, 1.]);
    }
    for j in 0..height {
        uv.push([0., 1. - j as f64 / height as f64]);
    }
    let mut rows = Vec::new();
    for (j, &count) in widths.iter().enumerate() {
        check()?;
        let row = if j == 0 {
            (0..=width).collect::<Vec<_>>()
        } else if j == height {
            (0..=lower).map(|i| width + height + lower - i).collect()
        } else {
            let mut row = vec![boundary - j];
            for i in 1..count {
                row.push(uv.len());
                uv.push([i as f64 / count as f64, j as f64 / height as f64]);
            }
            row.push(width + j);
            row
        };
        rows.push(row);
    }
    Ok(GridRows { uv, rows })
}

type Changes = BTreeMap<usize, Vec<RowTransition>>;

/// Transitions by row, and the width of every row from top to bottom.
struct RowWidths {
    changes: Changes,
    widths: Vec<usize>,
}

/// Validates the transitions and returns them by row with the width of every row,
/// top to bottom.
fn row_widths(
    width: usize,
    height: usize,
    transitions: &[Transition],
    boundary: usize,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<RowWidths, Error> {
    let mut changes = Changes::new();
    for &Transition {
        row,
        change,
        offset,
        span,
    } in transitions
    {
        if row >= height || ![-2, 2].contains(&change) {
            return Err(Error::Invalid("Invalid layout transition"));
        }
        let edits = changes.entry(row).or_default();
        if edits.first().is_some_and(|e| e.change != change) {
            return Err(Error::Invalid(
                "Transitions in a row must change width in the same direction",
            ));
        }
        edits.push(RowTransition {
            change,
            offset,
            span,
        });
    }
    let mut widths = vec![width];
    for row in 0..height {
        check()?;
        let next = *widths.last().unwrap() as i64
            + changes.get_mut(&row).map_or(0, |edits| {
                edits.sort_unstable_by_key(|e| e.offset);
                i64::from(edits[0].change) * edits.len() as i64
            });
        if next < 1 || next > boundary as i64 {
            return Err(Error::Invalid("Invalid transition width"));
        }
        widths.push(next as usize);
    }
    Ok(RowWidths { changes, widths })
}

/// Each reduction run connects its wide edges to two fewer narrow edges.
fn reduction_band(
    top: &[usize],
    bottom: &[usize],
    edits: &[RowTransition],
    uv: &mut Vec<Uv>,
) -> Result<Vec<Vec<usize>>, Error> {
    let reverse = edits[0].change > 0;
    let (wide, narrow) = if reverse {
        (bottom, top)
    } else {
        (top, bottom)
    };
    let mut band = Vec::new();
    let mut cursor = 0;
    for (
        index,
        &RowTransition {
            offset: k, span, ..
        },
    ) in edits.iter().enumerate()
    {
        if span < 3 || k < cursor || k >= wide.len() || span >= wide.len() - k {
            return Err(Error::Invalid(
                "Reduction spans overlap or lie outside their wide row",
            ));
        }
        let shift = 2 * index;
        let q = k - shift;
        if q + span - 2 >= narrow.len() {
            return Err(Error::Invalid(
                "Reduction span leaves too few narrow-side cells",
            ));
        }
        for i in cursor..k {
            band.push(vec![
                wide[i],
                wide[i + 1],
                narrow[i - shift + 1],
                narrow[i - shift],
            ]);
        }
        let mut middle = Vec::new();
        for i in 0..span - 1 {
            middle.push(uv.len());
            let (a, b) = (uv[wide[k + i + 1]], uv[narrow[q + i]]);
            uv.push([(a[0] + b[0]) / 2., (a[1] + b[1]) / 2.]);
        }
        band.push(vec![wide[k], wide[k + 1], middle[0], narrow[q]]);
        for i in 0..span - 2 {
            band.push(vec![
                wide[k + i + 1],
                wide[k + i + 2],
                middle[i + 1],
                middle[i],
            ]);
            band.push(vec![
                middle[i],
                middle[i + 1],
                narrow[q + i + 1],
                narrow[q + i],
            ]);
        }
        band.push(vec![
            wide[k + span - 1],
            wide[k + span],
            narrow[q + span - 2],
            middle[span - 2],
        ]);
        cursor = k + span;
    }
    let shift = 2 * edits.len();
    for i in cursor..wide.len() - 1 {
        band.push(vec![
            wide[i],
            wide[i + 1],
            narrow[i - shift + 1],
            narrow[i - shift],
        ]);
    }
    if reverse {
        for face in &mut band {
            face.reverse();
        }
    }
    Ok(band)
}
