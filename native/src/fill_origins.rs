// SPDX-License-Identifier: CC0-1.0
//! Report generator provenance carried by the published layouts.
use crate::work_queue::Expanded;
use pyo3::prelude::*;

#[pyfunction]
pub(crate) fn fill_origins(layouts: Vec<PyRef<'_, Expanded>>) -> Vec<&'static str> {
    layouts
        .iter()
        .flat_map(|layout| layout.origins.iter().copied())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equivalent_connectivity_keeps_the_selected_origin() {
        let selected =
            Expanded::mapped(4, vec![[0.; 3]; 4], vec![vec![0, 1, 2, 3]]).with_origin("selected");
        let discarded = selected.clone().with_origin("discarded");
        let published = selected.remapped(4, selected.input.1.clone(), discarded.input.2.clone());
        assert_eq!(published.origins, ["selected"]);
        assert_eq!(discarded.origins, ["discarded"]);
    }
}
