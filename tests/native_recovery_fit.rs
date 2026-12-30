// SPDX-License-Identifier: CC0-1.0
use _analysis::density_inset::{DensityRequest, Scan};
use _analysis::disk_input::RowRequest;
use _analysis::fill_options::{Coarseness, Level, Loops, Reference};
use _analysis::recovery_disk::*;
use _analysis::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    region_context::{Problem, RegionContext},
    work_queue::Expanded,
};
use std::collections::BTreeSet;
/// A nonplanar selected quad and a small vertical retained face above its center.
/// The quad split on diagonal 0-2 passes below that face; split on 1-3 it passes through.
fn crossing_fixture() -> (RegionContext, Vec<Point>) {
    let rim = vec![[0., 0., 0.], [1., 0., 0.5], [1., 1., 0.], [0., 1., 0.5]];
    let mut points = rim.clone();
    points.extend([
        [0.5, 0.4, 0.3],
        [0.5, 0.6, 0.3],
        [0.5, 0.6, 0.6],
        [0.5, 0.4, 0.6],
    ]);
    let mesh =
        _analysis::splice::from_patch(points, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
    let ctx = RegionContext::new(
        &mesh,
        _analysis::domains::FlagColumns::cleared(mesh.counts()),
        &Budget::start(None),
    )
    .unwrap();
    (ctx, rim)
}

fn crossing_record(rim: &[Point], cycle: Vec<usize>) -> Record {
    let layout = Expanded::mapped(4, rim.to_vec(), vec![cycle]);
    Record {
        ring: vec![0, 1, 2, 3],
        faces: vec![0],
        edges: vec![],
        vertices: vec![],
        counts: Default::default(),
        layout,
        selected: true,
    }
}

fn density_options(factor: f64) -> Options {
    Options {
        mode: "ADAPTIVE".into(),
        loops: Loops::Automatic,
        coarseness: Coarseness::Level(Level::Spacing(1)),
        axes: vec![],
        layers: 0,
        move_boundary: false,
        tangent: false,
        density: Some(DensityRequest {
            factor,
            scan: Scan::Exact,
        }),
        trial_factor: factor,
        reference: Reference::Source,
        border_offset: 0,
        walk: None,
        inset: false,
        allow_tris: false,
        inset_grid_fallback: false,
    }
}

#[test]
fn automatic_search_ceiling_does_not_reduce_surface_row_density() {
    let mut options = density_options(1.);
    options.coarseness = Coarseness::Level(Level::Spacing(20));
    options.density = None;
    let request = |spacing| RowRequest {
        factor: None,
        spacing,
    };
    assert_eq!(options.row_request(), Some(request(20)));
    options.coarseness = Coarseness::Automatic { coarsest: 20 };
    assert_eq!(options.row_request(), Some(request(1)));
}

// The family coordinator scores each fitted family once and publishes the one nearest the
// requested count; with equal layout costs the family order breaks a tie. With two workers,
// Developed starts before Plane, but Plane must be ranked before Developed.
#[test]
fn original_surface_publishes_fitted_rows() {
    let side = 5;
    let points: Vec<Point> = (0..side * side)
        .map(|v| [(v % side) as f32, (v / side) as f32, 0.])
        .collect();
    let faces: Vec<Vec<usize>> = (0..side - 1)
        .flat_map(|y| {
            (0..side - 1).map(move |x| {
                let v = y * side + x;
                vec![v, v + 1, v + side + 1, v + side]
            })
        })
        .collect();
    let mesh = _analysis::splice::from_patch(points, faces).unwrap();
    let budget = Budget::start(None);
    let ctx = RegionContext::new(
        &mesh,
        _analysis::domains::FlagColumns::cleared(mesh.counts()),
        &budget,
    )
    .unwrap();
    let ring: Vec<usize> = (0..5)
        .chain((1..5).map(|y| y * side + 4))
        .chain((0..4).rev().map(|x| 4 * side + x))
        .chain((1..4).rev().map(|y| y * side))
        .collect();
    let members: Vec<usize> = (0..16).collect();
    let disk = _analysis::disk_prepare::prepare_owned(
        &ctx,
        ring.clone(),
        members.iter().copied().collect(),
        vec![],
        vec![],
        false,
        Some(members.iter().copied().collect()),
        None,
        true,
        &[],
        None,
        false,
        None,
        // As `RecoverySearch.solve` prepares a contested disk: rows belong to the families.
        true,
    )
    .unwrap_or_else(|problem| {
        let message = _analysis::errors::Fault::from(problem).to_string();
        panic!("grid disk preparation: {message}")
    });
    let images = vec![_analysis::region_context::images::Image {
        ring,
        faces: members,
        mask: 0,
        selected: true,
    }];
    let options = density_options(2.);
    let quality = _analysis::result_quality::Quality {
        worst_cell: 1.,
        considered: 0,
        exits: 0,
        helical: 0,
        poles: 0,
        mean_cell: 1.,
        path_cost: 0.,
        shape_cost: 0.,
        faces: 1,
        spread: 0.,
    };
    let scored = std::sync::atomic::AtomicUsize::new(0);
    let score = |_: &Finished| {
        scored.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok::<_, Fault>(quality)
    };
    let mut tried = Vec::new();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let finished = pool
        .install(|| {
            contest(
                &disk,
                &images,
                &Default::default(),
                &options,
                None,
                &score,
                &mut tried,
                &budget,
            )
            .map_err(|failure| Fault::from(failure).to_string())
        })
        .unwrap_or_else(|message| panic!("a Density fill: {message}; tried {tried:?}"));
    assert_eq!(scored.into_inner(), 1);
    assert_eq!(
        tried,
        vec![TriedFamily {
            family: Family::Rows,
            faces: Some(finished.records[0].layout.input.faces.len()),
        }]
    );
}

// A generated quad whose stored cycle splits it across a retained face takes its
// other diagonal by a cyclic rotation, and the finished fill no longer crosses it.
#[test]
fn crossing_quad_takes_its_other_diagonal() {
    let (source, rim) = crossing_fixture();
    let budget = Budget::start(None);
    let mut records = vec![crossing_record(&rim, vec![1, 2, 3, 0])];
    let Spliced { phase, moved } = finish_records(
        &source,
        &mut records,
        Default::default(),
        0,
        false,
        false,
        false,
        &budget,
    )
    .ok()
    .expect("the rotated quad clears the retained face");
    let created: BTreeSet<_> = phase.origin.as_ref().unwrap().created[0]
        .iter()
        .map(|&f| f as usize)
        .collect();
    assert_eq!(created.len(), 1);
    let face = *created.first().unwrap();
    let corners: Vec<_> = phase.corners(face).iter().map(|&v| v as usize).collect();
    // The stored cycle now starts on the other diagonal, 2-0, with the same winding.
    assert_eq!(corners, [2, 3, 0, 1]);
    assert_eq!(records[0].layout.input.faces, vec![vec![2, 3, 0, 1]]);
    let crossed =
        _analysis::region_context::untangle::exterior_contacts(&phase, &created, &moved, &budget)
            .unwrap();
    assert!(crossed.is_empty(), "{crossed:?}");

    // Already on the clear diagonal: nothing is rotated.
    let mut records = vec![crossing_record(&rim, vec![0, 1, 2, 3])];
    assert!(
        finish_records(
            &source,
            &mut records,
            Default::default(),
            0,
            false,
            false,
            false,
            &budget,
        )
        .is_ok()
    );
    assert_eq!(records[0].layout.input.faces, vec![vec![0, 1, 2, 3]]);
}

// The same fit and composition used by recovery, with no interpreter on the worker.
#[test]
fn physical_candidate_finishes_and_refuses_on_a_rust_thread() {
    std::thread::spawn(|| {
        let rim = vec![0, 1, 2, 3];
        let points = vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
        let layout = Expanded::mapped(4, points.clone(), vec![rim.clone()]);
        let mesh = _analysis::splice::from_patch(points, vec![rim.clone()]).unwrap();
        let budget = Budget::start(None);
        let ctx = RegionContext::new(
            &mesh,
            _analysis::domains::FlagColumns::cleared(mesh.counts()),
            &budget,
        )
        .unwrap();
        let disk = _analysis::disk_prepare::prepare_owned(
            &ctx,
            rim.clone(),
            [0].into(),
            vec![],
            vec![],
            false,
            None,
            None,
            false,
            &[],
            None,
            false,
            None,
            false,
        )
        .ok()
        .unwrap();
        let mut options = Options {
            mode: "GRID".into(),
            loops: Loops::Automatic,
            coarseness: Coarseness::Level(Level::Spacing(1)),
            axes: vec![],
            layers: 0,
            move_boundary: false,
            tangent: false,
            density: None,
            trial_factor: 1.,
            reference: Reference::Border,
            border_offset: 0,
            walk: None,
            inset: true,
            allow_tris: false,
            inset_grid_fallback: false,
        };
        let images = vec![_analysis::region_context::images::Image {
            ring: rim.clone(),
            faces: vec![0],
            mask: 0,
            selected: true,
        }];
        let members = rim.into_iter().collect();
        let expired = Budget::start(Some(0.));
        assert!(matches!(
            finish_geometry(
                disk.clone(),
                images.clone(),
                Default::default(),
                &options,
                &members,
                layout.clone(),
                FitStatus::default(),
                &expired,
            ),
            Err(Problem::Calculation(Error::Timeout))
        ));
        options.mode = "ADAPTIVE".into();
        options.layers = 1;
        let result = finish_geometry(
            disk,
            images,
            Default::default(),
            &options,
            &members,
            layout,
            FitStatus::default(),
            &expired,
        )
        .ok()
        .unwrap();
        assert_eq!(result.records.len(), 1);
        assert_eq!(result.phase.mesh.topology.offsets.len(), 2);
        assert!(result.moved.is_empty());
    })
    .join()
    .unwrap();
}

/// A measurement the deadline cut off must never rank or read as a good fit.
#[test]
fn unmeasured_fit_is_neither_perfect_nor_unfolded() {
    use _analysis::disk_input::SurfaceFit;
    use _analysis::row_source::ComposedFit;
    let measured = |gap, folded| {
        SurfaceFit::Measured(ComposedFit {
            gap,
            target: 1.,
            source_gap: gap,
            folded,
        })
    };
    let unmeasured = SurfaceFit::default();
    assert_eq!(unmeasured, SurfaceFit::Unmeasured);
    assert!(!unmeasured.unfolded() && unmeasured.source_gap().is_none());
    assert!(measured(0.5, false).unfolded() && !measured(0.5, true).unfolded());
    assert!(measured(0.5, false).rank() < unmeasured.rank());
    let score = |fit: SurfaceFit| {
        let budget = _analysis::budget::Budget::start(None);
        let rank = _analysis::fill_score::Rank::measured(
            Default::default(),
            _analysis::fill_score::Measures {
                fit: fit.rank(),
                faces: 4,
                quality: 1.,
                spread: 0.,
                shallow: 0.,
                seam: 0.,
                allowances: 0,
                gap: fit.source_gap(),
            },
            &budget,
        );
        _analysis::candidate_audit::Score::ranked(rank)
    };
    let has_gap = |fit| score(fit).terms.iter().any(|term| term.name == "gap");
    assert!(has_gap(measured(0.5, false)) && !has_gap(unmeasured));
}

/// A finished fill stands when the time runs out while a better fit of it is being compared.
#[test]
fn a_timeout_in_an_optional_comparison_keeps_the_finished_material_fill() {
    use _analysis::material_recovery::{MaterialFill, finish_materials};
    const SIDE: usize = 5;
    // A curved sheet whose two halves have different materials.
    let points: Vec<Point> = (0..SIDE * SIDE)
        .map(|v| {
            let (x, y) = ((v % SIDE) as f32, (v / SIDE) as f32);
            [x, y, 0.3 * (x * 1.3).sin() * (y * 0.9).cos()]
        })
        .collect();
    let faces: Vec<Vec<usize>> = (0..(SIDE - 1) * (SIDE - 1))
        .map(|f| f / (SIDE - 1) * SIDE + f % (SIDE - 1))
        .map(|v| vec![v, v + 1, v + SIDE + 1, v + SIDE])
        .collect();
    let slots: Vec<i32> = (0..faces.len())
        .map(|f| i32::from(f % (SIDE - 1) >= 2))
        .collect();
    let mesh = _analysis::splice::from_patch(points, faces.clone()).unwrap();
    let mut budget = Budget::start(None);
    // No fill of a curved sheet meets this target, so finishing looks for a better fit.
    budget.retry_surface(1e-6);
    let ctx = RegionContext::new(
        &mesh,
        _analysis::domains::FlagColumns::faces_selected(mesh.counts()),
        &budget,
    )
    .unwrap();
    let last = SIDE - 1;
    let ring: Vec<usize> = (0..last)
        .chain((0..last).map(|y| y * SIDE + last))
        .chain((1..SIDE).rev().map(|x| last * SIDE + x))
        .chain((1..SIDE).rev().map(|y| y * SIDE))
        .collect();
    let members: Vec<usize> = (0..faces.len()).collect();
    let disk = _analysis::disk_prepare::prepare_owned(
        &ctx,
        ring.clone(),
        members.iter().copied().collect(),
        vec![],
        vec![],
        false,
        Some(members.iter().copied().collect()),
        None,
        true,
        &[],
        None,
        true,
        None,
        true,
    )
    .ok()
    .expect("the sheet is a disk");
    let images = vec![_analysis::region_context::images::Image {
        ring,
        faces: members,
        mask: 0,
        selected: true,
    }];
    let options = Options {
        density: None,
        reference: Reference::Border,
        inset: true,
        ..density_options(1.)
    };
    let scored = std::sync::atomic::AtomicUsize::new(0);
    let score = |_: &Finished| {
        scored.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Err(Fault::from(Error::Timeout))
    };
    let MaterialFill {
        finished, slots, ..
    } = finish_materials(
        &disk,
        &images,
        &Default::default(),
        slots,
        &options,
        false,
        false,
        None,
        &score,
        &budget,
    )
    .map_err(|failure| Fault::from(failure).to_string())
    .unwrap_or_else(|message| panic!("the finished fill was dropped: {message}"));
    // Once for the coverage fit and once for the tighter retry.
    assert_eq!(scored.into_inner(), 2);
    assert!(finished.status.limited);
    assert_eq!(slots.len(), finished.records[0].layout.input.faces.len());
}

/// Every factor of the source's face count keeps its count on a resampled source.
#[test]
fn a_resampled_source_keeps_the_requested_counts() {
    use _analysis::density_inset::Direction;
    let options = Options {
        walk: Some(Walk {
            origin: 1.,
            direction: Direction::Denser,
            bounds: [1.25, 1.75],
        }),
        ..density_options(1.5)
    };
    let resampled = options.resampled(20, 40);
    let walk = resampled.walk.unwrap();
    assert_eq!(resampled.trial_factor, 0.75);
    assert_eq!((walk.origin, walk.bounds), (0.5, [0.625, 0.875]));
    let border = Options {
        reference: Reference::Border,
        ..options
    };
    assert_eq!(border.resampled(20, 40).trial_factor, 1.5);
}
