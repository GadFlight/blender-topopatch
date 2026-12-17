// SPDX-License-Identifier: CC0-1.0
//! The gzip-compressed JSON written as `candidates.json.gz` (`candidate_audit.py` reads it).
//! Encoding a large search takes seconds, so it runs on its own thread after the operation
//! has published; only a reader waits for it.
use crate::candidate_audit::{Geometry, Log};
use flate2::{Compression, write::GzEncoder};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::fmt::Write as _;
use std::io::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, OnceLock};

type Encoded = Result<Vec<u8>, String>;

#[pyclass(frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct CandidateArchive(Arc<OnceLock<Encoded>>);

impl CandidateArchive {
    pub(crate) fn start(encode: impl FnOnce() -> Encoded + Send + 'static) -> PyResult<Self> {
        let cell = Arc::new(OnceLock::new());
        let result = cell.clone();
        std::thread::Builder::new()
            .name("candidate archive".into())
            .spawn(move || {
                // The cell must always be filled: a reader waits on it.
                let value = catch_unwind(AssertUnwindSafe(encode))
                    .unwrap_or_else(|_| Err("the archive writer stopped unexpectedly".into()));
                let _ = result.set(value);
            })?;
        Ok(Self(cell))
    }
}

#[pymethods]
impl CandidateArchive {
    /// The compressed archive, waiting for the writer if necessary.
    fn data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        match py.detach(|| self.0.wait()) {
            Ok(data) => Ok(PyBytes::new(py, data)),
            Err(error) => Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Could not encode the candidate archive: {error}"
            ))),
        }
    }
    /// The bytes it occupies, zero while it is still being written.
    fn stored_bytes(&self) -> usize {
        match self.0.get() {
            Some(Ok(data)) => data.len(),
            _ => 0,
        }
    }
}

struct Writer {
    gzip: GzEncoder<Vec<u8>>,
    text: String,
}
impl Writer {
    fn new() -> Self {
        Self {
            gzip: GzEncoder::new(Vec::new(), Compression::fast()),
            text: String::new(),
        }
    }
    fn flush(&mut self) -> Result<(), String> {
        self.gzip
            .write_all(self.text.as_bytes())
            .map_err(|e| e.to_string())?;
        self.text.clear();
        Ok(())
    }
    fn finish(mut self) -> Encoded {
        self.flush()?;
        self.gzip.finish().map_err(|e| e.to_string())
    }
    fn number(&mut self, value: f64) -> Result<(), String> {
        if !value.is_finite() {
            return Err(format!("{value} has no JSON representation"));
        }
        let _ = write!(self.text, "{value:?}");
        Ok(())
    }
    fn list<T>(
        &mut self,
        items: impl IntoIterator<Item = T>,
        mut item: impl FnMut(&mut Self, T) -> Result<(), String>,
    ) -> Result<(), String> {
        self.text.push('[');
        for (i, value) in items.into_iter().enumerate() {
            if i > 0 {
                self.text.push(',');
            }
            item(self, value)?;
        }
        self.text.push(']');
        Ok(())
    }
    fn integers(&mut self, items: impl IntoIterator<Item = i64>) -> Result<(), String> {
        self.list(items, |w, v| {
            let _ = write!(w.text, "{v}");
            Ok(())
        })
    }
    /// A repeated name keeps its last value, as the Python reader's dictionary does.
    fn terms(&mut self, terms: &[(&'static str, f64)]) -> Result<(), String> {
        self.text.push('{');
        let mut first = true;
        for (i, &(name, value)) in terms.iter().enumerate() {
            if terms[i + 1..].iter().any(|t| t.0 == name) {
                continue;
            }
            if !first {
                self.text.push(',');
            }
            first = false;
            let _ = write!(self.text, "\"{name}\":");
            self.number(value)?;
        }
        self.text.push('}');
        Ok(())
    }
    fn mesh<T: Copy + Into<f64>>(
        &mut self,
        boundary: usize,
        points: &[[T; 3]],
        faces: &[Vec<usize>],
    ) -> Result<(), String> {
        let _ = write!(self.text, ",\"boundary\":{boundary},\"points\":");
        self.list(points, |w, p| w.list(p, |w, &x| w.number(x.into())))?;
        self.text.push_str(",\"faces\":");
        self.list(faces, |w, f| w.integers(f.iter().map(|&v| v as i64)))
    }
}

pub(crate) fn encode(log: &Log, first: (&str, &str), offset: usize) -> Encoded {
    let mut w = Writer::new();
    w.text
        .push_str("{\"version\":2,\"backend\":\"Rust\",\"candidates\":[");
    w.text.push_str(first.0);
    for (i, c) in log.rows.iter().enumerate() {
        if c.id != i + 1 {
            return Err(format!("candidate {} was recorded as {}", i + 1, c.id));
        }
        if i > 0 || !first.0.is_empty() {
            w.text.push(',');
        }
        let _ = write!(
            w.text,
            "{{\"id\":{},\"stage\":\"{}\",\"parents\":",
            offset + c.id,
            c.stage
        );
        w.integers(c.parents.iter().map(|p| (offset + p.id) as i64))?;
        match &c.input {
            Geometry::Mesh(g) => w.mesh(g.0, &g.1, &g.2)?,
            Geometry::Precise(g) => w.mesh(g.0, &g.1, &g.2)?,
        }
        w.text.push_str(",\"labels\":");
        w.integers(c.labels.iter().map(|&v| i64::from(v)))?;
        w.text.push_str(",\"score\":{\"parameters\":{");
        let p = c.score.parameters;
        for (i, (name, value)) in [
            ("target", Some(p.0)),
            ("weight", Some(p.1)),
            ("density", p.2),
            ("band", Some(p.3)),
            ("density_scale", Some(p.4)),
            ("triangle_scale", Some(p.5)),
            ("stopped_fraction", Some(p.6)),
            ("stopped", Some(p.7)),
            ("stopped_root", Some(p.8)),
            ("pole", Some(p.9)),
        ]
        .into_iter()
        .enumerate()
        {
            let _ = write!(w.text, "{}\"{name}\":", if i > 0 { "," } else { "" });
            match value {
                Some(value) => w.number(value)?,
                None => w.text.push_str("null"),
            }
        }
        w.text.push_str("},\"terms\":");
        w.terms(&c.score.terms)?;
        w.text.push_str(",\"key\":");
        w.list(c.score.key.iter(), |w, &k| {
            if k == f64::INFINITY {
                w.text.push_str("\"blocked\"");
                Ok(())
            } else {
                w.number(k)
            }
        })?;
        w.text.push_str("}}");
        w.flush()?;
    }
    w.text.push_str("],\"decisions\":[");
    w.text.push_str(first.1);
    for (i, (stage, values)) in log.decisions.iter().enumerate() {
        if i > 0 || !first.1.is_empty() {
            w.text.push(',');
        }
        let _ = write!(w.text, "{{\"stage\":\"{stage}\",\"values\":");
        w.terms(values)?;
        w.text.push('}');
    }
    w.text.push_str("]}");
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidate_audit::{Candidate, Score};
    use flate2::read::GzDecoder;
    use std::io::Read;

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
        let next = CandidateArchive::start(|| encode(&Log::default(), ("", ""), 0)).unwrap();
        assert_eq!(
            text(next.0.wait().as_ref().unwrap()),
            r#"{"version":2,"backend":"Rust","candidates":[],"decisions":[]}"#
        );
    }

    #[test]
    fn rows_follow_the_python_rows_and_keep_their_parents() {
        let row = |id, parents: &[Arc<Candidate>], input, density, key: &[f64]| {
            Arc::new(Candidate {
                id,
                stage: "test",
                parents: parents.into(),
                input,
                labels: [id as i32].into(),
                score: Score {
                    parameters: crate::fill_score::parameters(0.5, 8., density),
                    terms: [("gap", 0.25)].into(),
                    key: key.into(),
                },
            })
        };
        let faces = vec![vec![0, 1, 2]];
        let single = Geometry::Mesh(Arc::new((3, vec![[0.5; 3]; 3], faces.clone())));
        let precise = Geometry::Precise(Arc::new((2, vec![[0.1; 3]; 3], faces)));
        let first = row(1, &[], single, None, &[f64::INFINITY, 1.]);
        let second = row(2, std::slice::from_ref(&first), precise, Some(6.), &[0.]);
        let mut log = Log::default();
        log.rows = vec![first, second];
        let written = text(&encode(&log, ("{}", ""), 3).unwrap());
        let score = |density: &str, key: &str| {
            format!(
                "\"score\":{{\"parameters\":{{\"target\":0.5,\"weight\":8.0,\"density\":{density},\"band\":1.08,\"density_scale\":2.0,\"triangle_scale\":2.0,\"stopped_fraction\":0.1,\"stopped\":0.04,\"stopped_root\":0.06,\"pole\":0.22}},\"terms\":{{\"gap\":0.25}},\"key\":[{key}]}}"
            )
        };
        let points = |x: &str| vec![format!("[{x},{x},{x}]"); 3].join(",");
        assert_eq!(
            written,
            format!(
                "{{\"version\":2,\"backend\":\"Rust\",\"candidates\":[{{}},{{\"id\":4,\"stage\":\"test\",\"parents\":[],\"boundary\":3,\"points\":[{}],\"faces\":[[0,1,2]],\"labels\":[1],{}}},{{\"id\":5,\"stage\":\"test\",\"parents\":[4],\"boundary\":2,\"points\":[{}],\"faces\":[[0,1,2]],\"labels\":[2],{}}}],\"decisions\":[]}}",
                points("0.5"),
                score("null", "\"blocked\",1.0"),
                points("0.1"),
                score("6.0", "0.0"),
            )
        );
    }

    #[test]
    fn nonfinite_numbers_are_refused_and_repeated_terms_keep_the_last() {
        let mut w = Writer::new();
        w.terms(&[("a", 1.), ("b", 2.5), ("a", 1e-7)]).unwrap();
        assert_eq!(w.text, "{\"b\":2.5,\"a\":1e-7}");
        assert!(w.number(f64::NAN).is_err());
    }
}
