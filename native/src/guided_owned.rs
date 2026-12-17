// SPDX-License-Identifier: CC0-1.0
//! Guided compound rotations retain raw fitting precision, projected ranks and the incumbent.
use super::{Point64, Quad, RotationSource};
use crate::{
    budget::Budget, errors::Error, flow::LayoutAssessment, goal_projection::GoalProjection,
    search_boundary::SearchBoundary, work_queue::Expanded,
};
use rayon::prelude::*;
use std::cmp::Ordering;

/// Candidates fitted and ranked together between acceptance scans.
const CHUNK: usize = 64;

use crate::candidate_audit::{Link, Score};
type Rated = ((LayoutAssessment, usize), Link);
type Raw = (Vec<Point64>, Vec<Quad>);
pub(crate) type ResultRows = (
    Option<(Expanded, LayoutAssessment, usize)>,
    bool,
    bool,
    usize,
    usize,
    usize,
    bool,
    usize,
);
struct Search<'a> {
    boundary: usize,
    outside: &'a SearchBoundary,
    goal: Option<&'a GoalProjection>,
    normal: crate::Point,
    masks: Vec<u8>,
    budget: Budget,
}
impl Search<'_> {
    fn assess(&self, raw: &Raw, parents: &[Link]) -> Result<Option<Rated>, Error> {
        self.budget.check()?;
        let candidate = Expanded::mapped(
            self.boundary,
            raw.0.iter().map(|p| p.map(|v| v as f32)).collect(),
            raw.1.iter().map(|f| f.to_vec()).collect(),
        );
        let record = |input: crate::candidate_audit::Geometry, rank, missed| {
            (
                (rank, missed),
                self.budget.journal.record(
                    "guided rotation",
                    input,
                    &[],
                    Score::layout(&self.budget, rank, missed),
                    parents.iter().cloned(),
                ),
            )
        };
        let physical =
            if let Some(goal) = self.goal {
                goal.mapped(&candidate, &self.budget)?
            } else {
                let geometry = (raw.0.clone(), raw.1.iter().map(|f| f.to_vec()).collect());
                return self
                    .outside
                    .flow
                    .rank(&geometry, &|| self.budget.check())
                    .map(|rank| {
                        let input = crate::candidate_audit::Geometry::Precise(std::sync::Arc::new(
                            (self.boundary, geometry.0, geometry.1),
                        ));
                        Some(record(input, rank, 0))
                    });
            };
        physical
            .map(|(physical, missed)| {
                crate::flow::rank_input(&physical.input, &self.outside.flow, &|| {
                    self.budget.check()
                })
                .map(|rank| record(physical.input.into(), rank, missed))
            })
            .transpose()
    }
    fn valid(&self, raw: &Raw) -> Result<bool, Error> {
        if self.goal.is_some() {
            return Ok(true);
        }
        let faces: Vec<_> = raw.1.iter().map(|f| f.to_vec()).collect();
        if crate::reflection::maps(
            &raw.0,
            &faces,
            &self.masks,
            crate::reflection::MIRROR_DISTANCE,
            self.budget.remaining(),
        )?
        .is_none()
        {
            return Ok(false);
        }
        crate::validation::trial_checks_owned(
            &raw.0
                .iter()
                .map(|p| p.map(|v| v as f32))
                .collect::<Vec<_>>(),
            &faces,
            self.normal,
            &|| self.budget.check(),
        )
        .map(|valid| valid == Some(true))
    }
}
/// Fewer missed projections first, then the layout rank.
fn order(
    (rank, missed): (LayoutAssessment, usize),
    (old, old_missed): (LayoutAssessment, usize),
) -> Ordering {
    missed.cmp(&old_missed).then_with(|| {
        crate::preview_plan::compare(
            crate::preview_plan::layout_rank(rank),
            crate::preview_plan::layout_rank(old),
        )
    })
}
fn better(new: (LayoutAssessment, usize), old: (LayoutAssessment, usize)) -> bool {
    order(new, old) == Ordering::Less
}
pub(crate) fn run(
    source: &Expanded,
    outside: &SearchBoundary,
    normal: crate::Point,
    masks: Vec<u8>,
    goal: Option<&GoalProjection>,
    seconds: Option<f64>,
) -> Result<ResultRows, Error> {
    if !crate::budget::valid_seconds(seconds)
        || source.input.0 != outside.points().len()
        || source.input.2.iter().any(|f| f.len() != 4)
        || masks.iter().any(|&m| !(1..=7).contains(&m))
    {
        return Err(Error::Invalid("Invalid retained guided search"));
    }
    let mut search = Search {
        boundary: source.input.0,
        outside,
        goal,
        normal,
        masks,
        budget: Budget::start(seconds),
    };
    let mut raw = (
        source.input.1.iter().map(|p| p.map(f64::from)).collect(),
        source
            .input
            .2
            .iter()
            .map(|f| [f[0], f[1], f[2], f[3]])
            .collect(),
    );
    let (initial, mut evidence) =
        match search
            .assess(&raw, source.candidate.as_slice())
            .and_then(|rank| {
                Ok(match rank {
                    Some(rank) if search.valid(&raw)? => Some(rank),
                    _ => None,
                })
            }) {
            Ok(Some(rank)) => rank,
            Ok(None) => return Ok((None, false, false, 1, 0, 0, false, 0)),
            Err(Error::Timeout) => return Ok((None, false, true, 0, 0, 0, false, 0)),
            Err(error) => return Err(error),
        };
    search.budget = crate::budget::refined_budget(search.budget, initial.0.1.1);
    let mut best = initial;
    let (mut evaluated, mut accepted, mut passes, mut composed) = (1, 1, 0, 0);
    let (mut limited, mut stalled) = (false, false);
    loop {
        let mut improved = false;
        let outcome = (|| -> Result<(), Error> {
            search.budget.check()?;
            passes += 1;
            let source = RotationSource::new(
                search.boundary,
                raw.0.clone(),
                raw.1.clone(),
                &search.masks,
                search.budget.remaining(),
            )?;
            let count = source.groups.len();
            // Moves that beat the topology this pass started from, for composition below.
            let start = best;
            let seed = [evidence.clone()];
            let mut improving: Vec<(Rated, usize)> = Vec::new();
            // Compare rotations with the unchanged topology given the same fitting work.
            let proposal = (
                source.fit(3, search.budget.remaining())?,
                source.faces.clone(),
            );
            let rank = search.assess(&proposal, &seed)?;
            evaluated += 1;
            if let Some((rank, link)) = rank
                && better(rank, best)
                && search.valid(&proposal)?
            {
                raw = proposal;
                best = rank;
                evidence = link;
                accepted += 1;
                improved = true;
            }
            // Fit and rank each chunk on every core, then accept in move order. The scan is
            // therefore the same whatever order the workers finish in, and the projection
            // and ranking of a candidate no longer wait on the calling thread.
            // The refitted source counts toward the stall rule, as in the general search.
            let (mut cursor, mut since) = (0, usize::from(!improved));
            'scan: while cursor < count {
                let end = (cursor + CHUNK).min(count);
                let assessed: Vec<_> = (cursor..end)
                    .into_par_iter()
                    .map(|group| {
                        search.budget.check()?;
                        let candidate = source.evaluate(group, 3, &|| search.budget.expired());
                        let proposal = (candidate.points, candidate.faces);
                        let rank = search.assess(&proposal, &seed)?;
                        // Only a possible new incumbent needs validation. Finish those
                        // candidates on the worker so a timed-out sibling cannot erase one.
                        let valid = if rank.as_ref().is_some_and(|(rank, _)| better(*rank, best)) {
                            search.valid(&proposal)?
                        } else {
                            false
                        };
                        Ok((proposal, rank, valid))
                    })
                    .collect();
                let interrupted = assessed.iter().any(|r| matches!(r, Err(Error::Timeout)));
                for (group, result) in (cursor..end).zip(assessed) {
                    let (proposal, rank, valid) = match result {
                        Ok(value) => value,
                        Err(Error::Timeout) => continue,
                        Err(error) => return Err(error),
                    };
                    evaluated += 1;
                    since += 1;
                    if let Some((rank, link)) = &rank
                        && better(*rank, start)
                    {
                        improving.push(((*rank, link.clone()), group));
                    }
                    if let Some((rank, link)) = rank
                        && better(rank, best)
                        && valid
                    {
                        raw = proposal;
                        best = rank;
                        evidence = link;
                        accepted += 1;
                        improved = true;
                        since = 0;
                    }
                    if since >= 512 && !interrupted {
                        stalled = true;
                        break 'scan;
                    }
                }
                if interrupted {
                    return Err(Error::Timeout);
                }
                cursor = end;
            }
            // One pass keeps a single move. Applying every compatible improving move at
            // once, best first, reaches in one fit what would otherwise take a pass each;
            // it is accepted only if it beats the best single move.
            improving.sort_by(|a, b| order(a.0.0, b.0.0).then(a.1.cmp(&b.1)));
            let ranked: Vec<_> = improving.iter().map(|&(_, group)| group).collect();
            let chosen = source.select(&ranked);
            if chosen.len() >= 2 {
                search.budget.check()?;
                let candidate = source.compose(&chosen, 3, &|| search.budget.expired());
                search.budget.check()?;
                let proposal = (candidate.points, candidate.faces);
                let mut parents = seed.to_vec();
                parents.extend(
                    improving
                        .iter()
                        .filter(|(_, i)| chosen.contains(i))
                        .map(|((_, c), _)| c.clone()),
                );
                let rank = search.assess(&proposal, &parents)?;
                evaluated += 1;
                if let Some((rank, link)) = rank
                    && better(rank, best)
                    && search.valid(&proposal)?
                {
                    raw = proposal;
                    best = rank;
                    evidence = link;
                    accepted += 1;
                    composed += 1;
                    improved = true;
                }
            }
            Ok(())
        })();
        if let Err(error) = outcome {
            if error == Error::Timeout {
                limited = true;
                break;
            }
            return Err(error);
        }
        if !improved {
            break;
        }
        stalled = false;
    }
    let mut candidate = Expanded::mapped(
        search.boundary,
        raw.0.into_iter().map(|p| p.map(|v| v as f32)).collect(),
        raw.1.into_iter().map(|f| f.to_vec()).collect(),
    );
    candidate.candidate = Some(evidence);
    Ok((
        Some((candidate, best.0, best.1)),
        better(best, initial),
        limited,
        evaluated,
        accepted,
        passes,
        stalled,
        composed,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_guided_search_composes_separated_improvements() {
        let sides = 6;
        let boundary = 4 * sides;
        let (_, _, _, uv, faces, _) =
            crate::layout::generate(&(sides, sides, vec![], 0), boundary, || Ok(())).unwrap();
        let points: Vec<_> = uv
            .into_iter()
            .enumerate()
            .map(|(i, [u, v])| {
                let (x, y) = (u * 4. - 2., v * 4. - 2.);
                if i < boundary {
                    [x, y, 0.]
                } else {
                    [
                        x + 0.12 * (i as f64 * 1.7).sin(),
                        y + 0.12 * (i as f64 * 2.3).cos(),
                        0.,
                    ]
                }
            })
            .collect();
        let plan = RotationSource::new(
            boundary,
            points.clone(),
            faces
                .iter()
                .map(|f| f.as_slice().try_into().unwrap())
                .collect(),
            &[],
            None,
        )
        .unwrap();
        let chosen = [60, 76, 82];
        assert_eq!(plan.select(&chosen), chosen);
        let damaged = plan.compose(&chosen, 3, &|| false);
        let source = Expanded::mapped(
            boundary,
            damaged.points.iter().map(|p| p.map(|v| v as f32)).collect(),
            damaged.faces.iter().map(|f| f.to_vec()).collect(),
        );
        let rows = SearchBoundary::new((
            points[..boundary]
                .iter()
                .map(|p| (p[0], p[1], p[2]))
                .collect(),
            vec![0; boundary],
            vec![0; boundary],
            true,
            true,
            vec![],
            vec![],
            vec![],
            vec![],
        ));
        let normal = [0., 0., 1.];
        let (result, improved, limited, _, _, _, _, composed) =
            run(&source, &rows, normal, vec![], None, None).unwrap();
        let (result, _, _) = result.expect("The damaged seed must be connected and valid");
        assert!(
            improved && !limited && composed > 0,
            "composed={composed}, improved={improved}"
        );
        assert_eq!(result.input.2.len(), faces.len());
        assert_eq!(result.input.1[..boundary], source.input.1[..boundary]);
        assert_eq!(
            crate::validation::trial_checks_owned(
                &result.input.1,
                &result.input.2,
                normal,
                &|| Ok(())
            )
            .unwrap(),
            Some(true)
        );
    }
}
