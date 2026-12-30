// SPDX-License-Identifier: CC0-1.0
//! Values kept per mesh domain and per Blender visibility/selection attribute, by name.

/// A mesh domain, named in Python as Blender's selection modes name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    Vertices,
    Edges,
    Faces,
}

/// One value for each mesh domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Domains<T> {
    pub vertices: T,
    pub edges: T,
    pub faces: T,
}

/// One value for each of Blender's visibility and selection attributes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlagColumns<T> {
    pub hidden: Domains<T>,
    pub selected: Domains<T>,
}

impl Domain {
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "VERT" => Some(Self::Vertices),
            "EDGE" => Some(Self::Edges),
            "FACE" => Some(Self::Faces),
            _ => None,
        }
    }
}

impl<T> Domains<T> {
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Domains<U> {
        Domains {
            vertices: f(self.vertices),
            edges: f(self.edges),
            faces: f(self.faces),
        }
    }
    pub fn get(&self, domain: Domain) -> &T {
        match domain {
            Domain::Vertices => &self.vertices,
            Domain::Edges => &self.edges,
            Domain::Faces => &self.faces,
        }
    }
    pub fn get_mut(&mut self, domain: Domain) -> &mut T {
        match domain {
            Domain::Vertices => &mut self.vertices,
            Domain::Edges => &mut self.edges,
            Domain::Faces => &mut self.faces,
        }
    }
    pub fn as_ref(&self) -> Domains<&T> {
        Domains {
            vertices: &self.vertices,
            edges: &self.edges,
            faces: &self.faces,
        }
    }
    /// Combine each value with the same domain's value of `other`.
    pub fn combine<U, V>(self, other: Domains<U>, mut f: impl FnMut(T, U) -> V) -> Domains<V> {
        Domains {
            vertices: f(self.vertices, other.vertices),
            edges: f(self.edges, other.edges),
            faces: f(self.faces, other.faces),
        }
    }
    pub fn all(&self, mut f: impl FnMut(&T) -> bool) -> bool {
        f(&self.vertices) && f(&self.edges) && f(&self.faces)
    }
}

/// The Blender attribute that stores each column.
pub const FLAG_NAMES: FlagColumns<&str> = FlagColumns {
    hidden: Domains {
        vertices: ".hide_vert",
        edges: ".hide_edge",
        faces: ".hide_poly",
    },
    selected: Domains {
        vertices: ".select_vert",
        edges: ".select_edge",
        faces: ".select_poly",
    },
};

impl FlagColumns<Vec<u8>> {
    /// Nothing hidden or selected, for `counts` rows.
    pub fn cleared(counts: Domains<usize>) -> Self {
        let cleared = counts.map(|n| vec![0; n]);
        FlagColumns {
            hidden: cleared.clone(),
            selected: cleared,
        }
    }
    /// Nothing hidden and only every face selected, for `counts` rows.
    pub fn faces_selected(counts: Domains<usize>) -> Self {
        FlagColumns {
            hidden: counts.map(|n| vec![0; n]),
            selected: Domains {
                vertices: vec![0; counts.vertices],
                edges: vec![0; counts.edges],
                faces: vec![1; counts.faces],
            },
        }
    }
}

impl<T> FlagColumns<T> {
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> FlagColumns<U> {
        FlagColumns {
            hidden: self.hidden.map(&mut f),
            selected: self.selected.map(&mut f),
        }
    }
    /// Each column with the name of the attribute that stores it.
    pub fn named(self) -> [(&'static str, T); 6] {
        let FlagColumns { hidden, selected } = self;
        [
            (FLAG_NAMES.hidden.vertices, hidden.vertices),
            (FLAG_NAMES.hidden.edges, hidden.edges),
            (FLAG_NAMES.hidden.faces, hidden.faces),
            (FLAG_NAMES.selected.vertices, selected.vertices),
            (FLAG_NAMES.selected.edges, selected.edges),
            (FLAG_NAMES.selected.faces, selected.faces),
        ]
    }
    /// The columns looked up by attribute name.
    pub fn by_name<E>(mut lookup: impl FnMut(&'static str) -> Result<T, E>) -> Result<Self, E> {
        Ok(FlagColumns {
            hidden: Domains {
                vertices: lookup(FLAG_NAMES.hidden.vertices)?,
                edges: lookup(FLAG_NAMES.hidden.edges)?,
                faces: lookup(FLAG_NAMES.hidden.faces)?,
            },
            selected: Domains {
                vertices: lookup(FLAG_NAMES.selected.vertices)?,
                edges: lookup(FLAG_NAMES.selected.edges)?,
                faces: lookup(FLAG_NAMES.selected.faces)?,
            },
        })
    }
}
