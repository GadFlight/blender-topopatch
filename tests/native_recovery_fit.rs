use super::*;

thread_local! {
    pub(super) static FAIL_WORKER: std::cell::Cell<Option<Family>> = const { std::cell::Cell::new(None) };
}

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
    let mesh = crate::splice::from_patch(points, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
    let ctx = RegionContext::new(
        &mesh,
        [8, 8, 2, 8, 8, 2].map(|n| vec![0; n]).into(),
        &Budget::start(None),
    )
    .unwrap();
    (ctx, rim)
}

fn crossing_record(rim: &[Point], cycle: Vec<usize>) -> Record {
    let layout = Expanded::mapped(4, rim.to_vec(), vec![cycle]);
    (
        vec![0, 1, 2, 3],
        vec![0],
        vec![],
        vec![],
        vec![],
        layout,
        None,
        true,
    )
}

fn density_options(factor: f64) -> Options {
    Options {
        mode: "ADAPTIVE".into(),
        loops: None,
        goal: "ORIGINAL".into(),
        guide: None,
        flat_fallback: false,
        partial: false,
        relax: false,
        spacing: 1,
        automatic: false,
        guided: false,
        axes: vec![],
        layers: 0,
        move_boundary: false,
        tangent: None,
        density: Some((factor, 0)),
        trial_factor: factor,
        density_footprint: None,
        relax_winner: false,
        inset: false,
        allow_tris: false,
    }
}

#[test]
fn automatic_search_ceiling_does_not_reduce_surface_row_density() {
    let mut options = density_options(1.);
    options.spacing = 20;
    options.density = None;
    assert_eq!(options.row_request("ORIGINAL"), Some((None, 20, false)));
    options.automatic = true;
    assert_eq!(options.row_request("ORIGINAL"), Some((None, 1, false)));
}

// The family coordinator scores each fitted family once and publishes the one nearest the
// requested count; with equal layout costs the family order breaks a tie. With two workers,
// Developed starts before Plane, but Plane must be ranked before Developed.
#[test]
fn coordinator_publishes_the_nearest_count_among_fitted_families() {
    Python::initialize();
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
    let mesh = crate::splice::from_patch(points, faces).unwrap();
    let budget = Budget::start(None);
    let ctx = RegionContext::new(
        &mesh,
        [25, 40, 16, 25, 40, 16].map(|n| vec![0; n]).into(),
        &budget,
    )
    .unwrap();
    let ring: Vec<usize> = (0..5)
        .chain((1..5).map(|y| y * side + 4))
        .chain((0..4).rev().map(|x| 4 * side + x))
        .chain((1..4).rev().map(|y| y * side))
        .collect();
    let members: Vec<usize> = (0..16).collect();
    let disk = super::super::prepare_owned(
        &ctx,
        ring.clone(),
        members.iter().copied().collect(),
        vec![],
        vec![],
        "ORIGINAL",
        false,
        Some(members.iter().copied().collect()),
        None,
        Some(false),
        &[],
        None,
        false,
        None,
        // As `RecoverySearch.solve` prepares a contested disk: rows belong to the families.
        true,
        None,
    )
    .unwrap_or_else(|problem| {
        let message = Python::attach(|py| problem.exception(py).value(py).to_string());
        panic!("grid disk preparation: {message}")
    });
    let images = vec![(ring, members, 0, true)];
    let options = density_options(2.);
    let quality = crate::result_quality::Quality {
        worst_cell: 1.,
        worst_bend: 0.,
        considered: 0,
        exits: 0,
        poles: 0,
        mean_cell: 1.,
        mean_bend: 0.,
        mean_winding: 0.,
        worst_winding: 0.,
        path_cost: 0.,
    };
    let mut scored = 0;
    let mut score = |_: &Finished| {
        scored += 1;
        Ok(quality)
    };
    let mut tried = Vec::new();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let (finished, family) = pool
        .install(|| {
            Python::attach(|py| {
                contest(
                    &disk,
                    py,
                    &images,
                    &Default::default(),
                    &options,
                    None,
                    &mut score,
                    &mut tried,
                    &budget,
                )
                .map_err(|failure| failure.exception(py).value(py).to_string())
            })
        })
        .unwrap_or_else(|message| panic!("a Density fill: {message}; tried {tried:?}"));
    assert!(
        matches!(
            tried.as_slice(),
            [
                (Family::Rows, _),
                (Family::Plane, _),
                (Family::Developed, _),
                ..
            ]
        ),
        "{tried:?}"
    );
    let fitted: Vec<_> = tried
        .iter()
        .filter_map(|&(f, count)| count.map(|c| (f, c)))
        .collect();
    // At least two fitted families, so the ranking below has a choice to make.
    assert!(fitted.len() >= 2, "{tried:?}");
    assert_eq!(scored, fitted.len(), "{tried:?}");
    let order = |f: Family| {
        [
            Family::Rows,
            Family::Plane,
            Family::Developed,
            Family::Planned,
        ]
        .iter()
        .position(|&g| g == f)
        .unwrap()
    };
    let error = |count: usize| (count as f64 - 32.).abs();
    let expected = fitted
        .iter()
        .min_by(|a, b| {
            error(a.1)
                .total_cmp(&error(b.1))
                .then(order(a.0).cmp(&order(b.0)))
        })
        .unwrap();
    assert_eq!(family, expected.0, "{tried:?}");
    assert_eq!(finished.records[0].5.input.2.len(), expected.1, "{tried:?}");

    let mut first_layout = None;
    let mut score_calls = 0;
    let mut fail_second_score = |fit: &Finished| {
        score_calls += 1;
        if score_calls == 2 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "injected scoring error",
            ));
        }
        first_layout = Some(fit.records[0].5.input.clone());
        Ok(quality)
    };
    let mut tried_on_error = Vec::new();
    let (retained, retained_family) = pool
        .install(|| {
            Python::attach(|py| {
                contest(
                    &disk,
                    py,
                    &images,
                    &Default::default(),
                    &options,
                    None,
                    &mut fail_second_score,
                    &mut tried_on_error,
                    &budget,
                )
                .map_err(|failure| failure.exception(py).value(py).to_string())
            })
        })
        .expect("an earlier checked fill survives a later scoring error");
    assert_eq!(score_calls, 2);
    assert!(retained.status.limited);
    assert_eq!(retained_family, tried_on_error[0].0);
    assert_eq!(retained.records[0].5.input, first_layout.unwrap());

    let mut tried_on_worker_error = Vec::new();
    let (retained, retained_family) = pool
        .install(|| {
            FAIL_WORKER.set(Some(Family::Developed));
            let result = Python::attach(|py| {
                contest(
                    &disk,
                    py,
                    &images,
                    &Default::default(),
                    &options,
                    None,
                    &mut |_| Ok(quality),
                    &mut tried_on_worker_error,
                    &budget,
                )
                .map_err(|failure| failure.exception(py).value(py).to_string())
            });
            FAIL_WORKER.set(None);
            result
        })
        .expect("an earlier checked fill survives a later worker error");
    assert!(retained.status.limited);
    assert!(matches!(retained_family, Family::Rows | Family::Plane));
    assert_eq!(
        retained.phase.origin.as_ref().unwrap().created[0].len(),
        retained.records[0].5.input.2.len()
    );
}

// A generated quad whose stored cycle splits it across a retained face takes its
// other diagonal by a cyclic rotation, and the finished fill no longer crosses it.
#[test]
fn crossing_quad_takes_its_other_diagonal() {
    let (source, rim) = crossing_fixture();
    let budget = Budget::start(None);
    let mut records = vec![crossing_record(&rim, vec![1, 2, 3, 0])];
    let (phase, moved) = finish_records(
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
    assert_eq!(records[0].5.input.2, vec![vec![2, 3, 0, 1]]);
    let crossed =
        crate::region_context::untangle::exterior_contacts(&phase, &created, &moved, &budget)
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
    assert_eq!(records[0].5.input.2, vec![vec![0, 1, 2, 3]]);
}

// The same fit and composition used by recovery, with no interpreter on the worker.
#[test]
fn physical_candidate_finishes_and_refuses_on_a_rust_thread() {
    std::thread::spawn(|| {
        let rim = vec![0, 1, 2, 3];
        let points = vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
        let layout = Expanded::mapped(4, points.clone(), vec![rim.clone()]);
        let mesh = crate::splice::from_patch(points, vec![rim.clone()]).unwrap();
        let budget = Budget::start(None);
        let ctx = RegionContext::new(
            &mesh,
            [4, 4, 1, 4, 4, 1].map(|n| vec![0; n]).into(),
            &budget,
        )
        .unwrap();
        let disk = super::super::prepare_owned(
            &ctx,
            rim.clone(),
            [0].into(),
            vec![],
            vec![],
            "FLAT",
            false,
            None,
            None,
            None,
            &[],
            None,
            false,
            None,
            false,
            None,
        )
        .ok()
        .unwrap();
        let mut options = Options {
            mode: "GRID".into(),
            loops: None,
            goal: "FLAT".into(),
            guide: None,
            flat_fallback: false,
            partial: false,
            relax: true,
            spacing: 1,
            automatic: false,
            guided: false,
            axes: vec![],
            layers: 0,
            move_boundary: false,
            tangent: None,
            density: None,
            trial_factor: 1.,
            density_footprint: None,
            relax_winner: false,
            inset: true,
            allow_tris: false,
        };
        options.axes.push(0);
        let target = disk
            .fit_target("FLAT", &options, &[], &budget)
            .ok()
            .unwrap();
        assert!(matches!(
            complete_candidate(
                &layout,
                &target,
                &options,
                &[],
                FitStatus::default(),
                None,
                None,
                &budget
            ),
            Err(Error::Solve("Projected fill folds.", 0))
        ));
        options.axes.clear();
        let target = disk
            .fit_target("FLAT", &options, &[], &budget)
            .ok()
            .unwrap();
        let (mapped, relaxed, status) = complete_candidate(
            &layout,
            &target,
            &options,
            &[],
            FitStatus::default(),
            None,
            None,
            &budget,
        )
        .unwrap();
        assert_eq!(relaxed.as_ref().unwrap().input, layout.input);
        let images = vec![(rim.clone(), vec![0], 0, true)];
        let members = rim.into_iter().collect();
        let expired = Budget::start(Some(0.));
        assert!(matches!(
            finish_geometry(
                disk.clone(),
                images.clone(),
                Default::default(),
                &options,
                "FLAT",
                &members,
                mapped.clone(),
                relaxed.clone(),
                status.clone(),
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
            "FLAT",
            &members,
            mapped,
            relaxed,
            status,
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
