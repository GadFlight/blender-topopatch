// SPDX-License-Identifier: CC0-1.0
use _analysis::density_inset::Direction;
use _analysis::fill_score::Rank;
use _analysis::region_context::recovery::*;
/// An offer for `target` whose fill reached `density` at `cost`.
fn held<T>(target: f64, density: f64, cost: f64, fill: T) -> Held<T> {
    Held {
        target,
        stop: _analysis::density_inset::Stop {
            density,
            cost,
            exits: 2,
            considered: 6,
            poles: 0,
        },
        fill,
    }
}

fn chosen<T>(target: f64, fill: T) -> Option<Chosen<T>> {
    Some(Chosen { target, fill })
}

#[test]
fn deadline_stop_keeps_a_directional_fit_inside_the_known_bound() {
    let offers = [
        held(0.95, 0.95, 0.1, ()),
        held(1.15, 1.14, 0.9, ()),
        held(1.36, 1.36, 0.2, ()),
    ];
    assert_eq!(
        completed_stop(&offers, 1., Direction::Denser, Some(1.25)),
        Some(1)
    );
    assert_eq!(
        completed_stop(&offers, 1., Direction::Denser, Some(1.1)),
        None
    );
    assert_eq!(
        completed_stop(&offers, 1., Direction::Denser, None),
        Some(2)
    );
}

#[test]
fn expired_and_finished_walks_keep_completed_fills() {
    let offers = || vec![held(0.95, 0.95, 0.1, 'a'), held(1.15, 1.14, 0.9, 'b')];
    // A deadline publishes the completed directional offer before any reserve.
    let reserve = || {
        Some(Reserved {
            distance: 0.4,
            target: 1.4,
            fill: 'r',
        })
    };
    assert_eq!(
        deadline_stop(&mut offers(), reserve(), 1., Direction::Denser, None),
        chosen(1.15, 'b')
    );
    // Without one, the nearest directional miss is the result; with neither, nothing is.
    let mut behind = vec![held(0.95, 0.95, 0.1, 'a')];
    assert_eq!(
        deadline_stop(&mut behind, reserve(), 1., Direction::Denser, None),
        chosen(1.4, 'r')
    );
    assert_eq!(
        deadline_stop(&mut behind, None, 1., Direction::Denser, None),
        None
    );
    // A finished walk publishes its target, and the reserve only when no known
    // station bounded the walk.
    assert_eq!(
        walked_stop(&mut offers(), reserve(), Some(1.15), false),
        chosen(1.15, 'b')
    );
    assert_eq!(
        walked_stop(&mut offers(), reserve(), None, false),
        chosen(1.4, 'r')
    );
    assert_eq!(walked_stop(&mut offers(), reserve(), None, true), None);

    let mut kept = None;
    retain_directional(&mut kept, 1.5, 'x', 1.5, 1., Direction::Denser, None);
    retain_directional(&mut kept, 1.3, 'y', 1.3, 1., Direction::Denser, None);
    retain_directional(&mut kept, 1.6, 'z', 1.6, 1., Direction::Denser, None);
    assert_eq!(kept.map(Reserved::chosen), chosen(1.3, 'y'));
    // Fits behind the station or beyond the known station are never retained.
    let mut none = None;
    retain_directional(&mut none, 0.9, 'x', 0.9, 1., Direction::Denser, None);
    retain_directional(&mut none, 1.5, 'y', 1.5, 1., Direction::Denser, Some(1.25));
    assert!(none.is_none());
}

#[test]
fn nearby_counts_compete_on_quality() {
    let quality = |path_cost, faces| _analysis::result_quality::Quality {
        worst_cell: 4.,
        considered: 12,
        exits: 9,
        helical: 0,
        poles: 2,
        mean_cell: 2.,
        path_cost,
        shape_cost: 1.,
        faces,
        spread: 0.,
    };
    let budget = _analysis::budget::Budget::start(None);
    let mut incumbent = None;
    let rating = |path, faces| {
        let request = _analysis::fill_score::Request::density(Some(80.));
        Rank::measured(
            request,
            quality(path, faces).measures(Default::default(), None, 0),
            &budget,
        )
    };
    assert!(accept(&mut incumbent, rating(0.1, 85)));
    assert!(!accept(&mut incumbent, rating(1., 80)));
    assert!(accept(&mut incumbent, rating(0.05, 79)));
    assert!(!accept(&mut incumbent, rating(0.0, 200)));
    assert!(!accept(&mut incumbent, rating(f64::NAN, 80)));
}
