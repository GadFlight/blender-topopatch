// SPDX-License-Identifier: CC0-1.0
//! The gzip-compressed JSON written as `candidates.json.gz` (`candidate_audit.py` reads it).
//! Encoding a large search takes seconds, so it runs on its own thread after the operation
//! has published; only a reader waits for it.
use crate::candidate_audit::{Geometry, Log, Part};
use flate2::{Compression, write::GzEncoder};
use std::fmt::Write as _;
use std::io::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, OnceLock};

/// The compressed archive, or why it could not be written.
pub type Encoded = Result<Vec<u8>, String>;

#[derive(Clone)]
pub struct CandidateArchive(pub Arc<OnceLock<Encoded>>);

/// Already encoded JSON list items that precede this log's rows.
#[derive(Clone, Copy)]
pub struct Earlier<'a> {
    pub candidates: &'a str,
    pub decisions: &'a str,
}

impl CandidateArchive {
    pub fn start(encode: impl FnOnce() -> Encoded + Send + 'static) -> std::io::Result<Self> {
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

impl CandidateArchive {
    /// The compressed archive, waiting for the writer if necessary.
    pub fn wait(&self) -> &Encoded {
        self.0.wait()
    }
    /// The bytes it occupies, zero while it is still being written.
    pub fn stored_bytes(&self) -> usize {
        match self.0.get() {
            Some(Ok(data)) => data.len(),
            _ => 0,
        }
    }
}

pub struct Writer {
    gzip: GzEncoder<Vec<u8>>,
    pub text: String,
}
impl Default for Writer {
    fn default() -> Self {
        Self::new()
    }
}

impl Writer {
    pub fn new() -> Self {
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
    pub fn number(&mut self, value: f64) -> Result<(), String> {
        if !value.is_finite() {
            return Err(format!("{value} has no JSON representation"));
        }
        let _ = write!(self.text, "{value:?}");
        Ok(())
    }
    /// A measurement. An infinite one, such as a surface gap nobody measured, is `blocked`.
    fn value(&mut self, value: f64) -> Result<(), String> {
        if value == f64::INFINITY {
            self.text.push_str("\"blocked\"");
            Ok(())
        } else {
            self.number(value)
        }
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
    pub fn terms(&mut self, terms: &[Part]) -> Result<(), String> {
        self.text.push('{');
        let mut first = true;
        for (i, &Part { name, value }) in terms.iter().enumerate() {
            if terms[i + 1..].iter().any(|t| t.name == name) {
                continue;
            }
            if !first {
                self.text.push(',');
            }
            first = false;
            let _ = write!(self.text, "\"{name}\":");
            self.value(value).map_err(|e| format!("{name}: {e}"))?;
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

pub fn encode(log: &Log, first: Earlier, offset: usize) -> Encoded {
    let mut w = Writer::new();
    w.text
        .push_str("{\"version\":3,\"backend\":\"Rust\",\"candidates\":[");
    w.text.push_str(first.candidates);
    for (i, c) in log.rows.iter().enumerate() {
        if c.id != i + 1 {
            return Err(format!("candidate {} was recorded as {}", i + 1, c.id));
        }
        if i > 0 || !first.candidates.is_empty() {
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
            Geometry::Mesh(g) => w.mesh(g.boundary, &g.points, &g.faces)?,
            Geometry::Precise(g) => w.mesh(g.boundary, &g.points, &g.faces)?,
        }
        w.text.push_str(",\"labels\":");
        w.integers(c.labels.iter().map(|&v| i64::from(v)))?;
        w.text.push_str(",\"score\":{\"parameters\":{");
        let p = c.score.parameters;
        for (i, (name, value)) in [
            ("target", Some(p.target)),
            ("weight", Some(p.weight)),
            ("density", p.density),
            ("band", Some(p.band)),
            ("density_scale", Some(p.density_scale)),
            ("triangle_scale", Some(p.triangle_scale)),
            ("stopped_fraction", Some(p.stopped_fraction)),
            ("stopped", Some(p.stopped)),
            ("stopped_root", Some(p.stopped_root)),
            ("pole", Some(p.pole)),
            ("helix", Some(p.helix)),
            ("bends", Some(p.bends)),
            ("uneven", Some(p.uneven)),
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
        w.list(c.score.key.parts().iter(), |w, part| {
            let _ = write!(w.text, "[\"{}\",", part.name);
            w.value(part.value)
                .map_err(|e| format!("{}: {e}", part.name))?;
            w.text.push(']');
            Ok(())
        })?;
        w.text.push_str("}}");
        w.flush()?;
    }
    w.text.push_str("],\"decisions\":[");
    w.text.push_str(first.decisions);
    for (i, decision) in log.decisions.iter().enumerate() {
        if i > 0 || !first.decisions.is_empty() {
            w.text.push(',');
        }
        let _ = write!(w.text, "{{\"stage\":\"{}\",\"values\":", decision.stage);
        w.terms(&decision.terms)?;
        if !decision.refusals.is_empty() {
            w.text.push_str(",\"refusals\":{");
            for (i, refusal) in decision.refusals.iter().enumerate() {
                let reason = refusal.reason.replace('\\', "\\\\").replace('"', "\\\"");
                let _ = write!(
                    w.text,
                    "{}\"{reason}\":{}",
                    if i > 0 { "," } else { "" },
                    refusal.trials
                );
            }
            w.text.push('}');
        }
        w.text.push('}');
    }
    w.text.push_str("]}");
    w.finish()
}
