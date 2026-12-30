// SPDX-License-Identifier: CC0-1.0
use _analysis::candidate_archive::*;
use _analysis::candidate_audit::{Candidate, Key, PreciseGeometry, Score};
use _analysis::candidate_audit::{Decision, Geometry, Log, Part, Refusal};
use flate2::read::GzDecoder;
use std::io::Read;
use std::sync::Arc;

const NONE: Earlier<'static> = Earlier {
    candidates: "",
    decisions: "",
};

fn text(data: &[u8]) -> String {
    let mut text = String::new();
    GzDecoder::new(data).read_to_string(&mut text).unwrap();
    text
}

#[test]
fn a_failed_writer_is_reported_without_losing_a_later_run() {
    let failed = CandidateArchive::start(|| panic!("expected by this test")).unwrap();
    assert!(failed.0.wait().is_err());
    assert_eq!(failed.stored_bytes(), 0);
    let next = CandidateArchive::start(|| encode(&Log::default(), NONE, 0)).unwrap();
    assert_eq!(
        text(next.0.wait().as_ref().unwrap()),
        r#"{"version":3,"backend":"Rust","candidates":[],"decisions":[]}"#
    );
}

#[test]
fn a_refusal_keeps_its_reasons() {
    let mut log = Log::default();
    log.decisions.push(Decision {
        stage: "refused band rows",
        terms: [Part::new("rows", 63.)].into(),
        refusals: vec![Refusal {
            reason: r#"A "quoted" reason."#.into(),
            trials: 7,
        }],
    });
    assert_eq!(
        text(&encode(&log, NONE, 0).unwrap()),
        concat!(
            r#"{"version":3,"backend":"Rust","candidates":[],"decisions":["#,
            r#"{"stage":"refused band rows","values":{"rows":63.0},"#,
            r#""refusals":{"A \"quoted\" reason.":7}}]}"#
        )
    );
}

#[test]
fn rows_follow_the_python_rows_and_keep_their_parents() {
    let row = |id, parents: &[Arc<Candidate>], input, density, key: Key| {
        Arc::new(Candidate {
            id,
            stage: "test",
            parents: parents.into(),
            input,
            labels: [id as i32].into(),
            score: Score {
                parameters: _analysis::fill_score::parameters(0.5, 8., density),
                terms: [Part {
                    name: "gap",
                    value: 0.25,
                }]
                .into(),
                key,
            },
        })
    };
    let faces = vec![vec![0, 1, 2]];
    let single = Geometry::Mesh(Arc::new(_analysis::adaptive::Input {
        boundary: 3,
        points: vec![[0.5; 3]; 3],
        faces: faces.clone(),
    }));
    let precise = Geometry::Precise(Arc::new(PreciseGeometry {
        boundary: 2,
        points: vec![[0.1; 3]; 3],
        faces,
    }));
    let first = row(
        1,
        &[],
        single,
        None,
        Key::new([Part::new("missed", f64::INFINITY), Part::new("total", 1.)]),
    );
    let second = row(
        2,
        std::slice::from_ref(&first),
        precise,
        Some(6.),
        Key::new([Part::new("total", 0.)]),
    );
    let mut log = Log::default();
    log.rows = vec![first, second];
    let earlier = Earlier {
        candidates: "{}",
        ..NONE
    };
    let written = text(&encode(&log, earlier, 3).unwrap());
    let score = |density: &str, key: &str| {
        format!(
            "\"score\":{{\"parameters\":{{\"target\":0.5,\"weight\":8.0,\"density\":{density},\"band\":1.08,\"density_scale\":4.0,\"triangle_scale\":2.0,\"stopped_fraction\":0.1,\"stopped\":0.04,\"stopped_root\":0.06,\"pole\":0.22,\"helix\":4.0,\"bends\":1.0,\"uneven\":1.0}},\"terms\":{{\"gap\":0.25}},\"key\":[{key}]}}"
        )
    };
    let points = |x: &str| vec![format!("[{x},{x},{x}]"); 3].join(",");
    assert_eq!(
        written,
        format!(
            "{{\"version\":3,\"backend\":\"Rust\",\"candidates\":[{{}},{{\"id\":4,\"stage\":\"test\",\"parents\":[],\"boundary\":3,\"points\":[{}],\"faces\":[[0,1,2]],\"labels\":[1],{}}},{{\"id\":5,\"stage\":\"test\",\"parents\":[4],\"boundary\":2,\"points\":[{}],\"faces\":[[0,1,2]],\"labels\":[2],{}}}],\"decisions\":[]}}",
            points("0.5"),
            score("null", "[\"missed\",\"blocked\"],[\"total\",1.0]"),
            points("0.1"),
            score("6.0", "[\"total\",0.0]"),
        )
    );
}

#[test]
fn nonfinite_numbers_are_refused_and_repeated_terms_keep_the_last() {
    let mut w = Writer::new();
    let part = |name, value| Part { name, value };
    w.terms(&[
        part("a", 1.),
        part("b", 2.5),
        part("a", 1e-7),
        part("c", f64::INFINITY),
    ])
    .unwrap();
    assert_eq!(w.text, "{\"b\":2.5,\"a\":1e-7,\"c\":\"blocked\"}");
    assert!(w.terms(&[part("a", f64::NAN)]).is_err());
    assert!(w.number(f64::NAN).is_err());
}
