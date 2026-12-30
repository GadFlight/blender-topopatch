// SPDX-License-Identifier: CC0-1.0
//! The source phase's captured mirror correspondence: its maps and their validation.
use crate::{budget::Budget, errors::Error};
use std::sync::Arc;

pub type Maps = Arc<Vec<crate::region_context::AxisMap>>;

/// Ordinary source maps share one domain; -1 denotes an unmatched source vertex.
/// Border capture's empty positional columns have a separate validation contract.
pub fn validate_maps(
    maps: &[crate::region_context::AxisMap],
    count: usize,
    budget: &Budget,
) -> Result<(), Error> {
    budget.check()?;
    let mut axes = [false; 3];
    for entry in maps {
        if entry.axis > 2 || axes[entry.axis] || entry.map.len() != count {
            return Err(Error::Invalid("Invalid source correspondence columns"));
        }
        axes[entry.axis] = true;
        // The rows arrive from Python; this is where they are checked.
        for chunk in entry.map.buffer().chunks(1024) {
            budget.check()?;
            if !crate::region_context::MirrorRows::chunk_within(chunk, count) {
                return Err(Error::Invalid("Invalid source correspondence columns"));
            }
        }
    }
    Ok(())
}

pub fn exact_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in values {
        let mut count = 0;
        for i in 0..partials.len() {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            let low = y - (high - x);
            if low != 0. {
                partials[count] = low;
                count += 1;
            }
            x = high;
        }
        partials.truncate(count);
        partials.push(x);
    }
    let mut high = partials.pop().unwrap_or(0.);
    let mut low = 0.;
    while let Some(value) = partials.pop() {
        let previous = high;
        high = previous + value;
        low = value - (high - previous);
        if low != 0. {
            break;
        }
    }
    if let Some(&next) = partials.last()
        && ((low > 0. && next > 0.) || (low < 0. && next < 0.))
    {
        let correction = low * 2.;
        let rounded = high + correction;
        if rounded - high == correction {
            high = rounded;
        }
    }
    if high == 0. { 0. } else { high }
}
