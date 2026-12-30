// SPDX-License-Identifier: CC0-1.0

pub struct Samples {
    nodes: Vec<Node>,
}

struct Node {
    id: usize,
    point: [f32; 3],
    bounds: Bounds,
}

#[derive(Clone, Copy)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
    min_id: usize,
}

/// A sample's squared distance from a query, ordered by distance and then by
/// the smaller sample ID so that ties resolve deterministically.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Closest {
    pub squared: f64,
    pub id: usize,
}

impl Samples {
    /// An index over `points`, each identified by its position in the slice.
    pub fn new(points: &[[f32; 3]]) -> Option<Self> {
        if points.is_empty() {
            return None;
        }
        let mut nodes: Vec<_> = points
            .iter()
            .copied()
            .enumerate()
            .map(|(id, point)| Node {
                id,
                point,
                bounds: Bounds {
                    min: point,
                    max: point,
                    min_id: id,
                },
            })
            .collect();
        build(&mut nodes);
        Some(Self { nodes })
    }

    pub fn closest(&self, query: [f32; 3]) -> Closest {
        let mut best = Closest::NONE;
        search(&self.nodes, query.map(f64::from), &mut best);
        best
    }
}

impl Closest {
    const NONE: Self = Self {
        squared: f64::INFINITY,
        id: usize::MAX,
    };
}

fn build(nodes: &mut [Node]) {
    if nodes.len() <= 1 {
        return;
    }
    let mut bounds = nodes[0].bounds;
    for node in &nodes[1..] {
        for axis in 0..3 {
            bounds.min[axis] = bounds.min[axis].min(node.point[axis]);
            bounds.max[axis] = bounds.max[axis].max(node.point[axis]);
        }
        bounds.min_id = bounds.min_id.min(node.id);
    }
    let extent: [f64; 3] =
        std::array::from_fn(|axis| f64::from(bounds.max[axis]) - f64::from(bounds.min[axis]));
    let mut axis = 0;
    for candidate in 1..3 {
        if extent[candidate] > extent[axis] {
            axis = candidate;
        }
    }
    let (left, root, right) = nodes.select_nth_unstable_by(nodes.len() / 2, |a, b| {
        a.point[axis]
            .total_cmp(&b.point[axis])
            .then_with(|| a.id.cmp(&b.id))
    });
    root.bounds = bounds;
    build(left);
    build(right);
}

fn squared([x, y, z]: [f64; 3]) -> f64 {
    x * x + y * y + z * z
}

fn lower_key(nodes: &[Node], query: [f64; 3]) -> Closest {
    let Some(root) = nodes.get(nodes.len() / 2) else {
        return Closest::NONE;
    };
    let bounds = root.bounds;
    let delta = std::array::from_fn(|axis| {
        let coordinate = query[axis];
        coordinate - coordinate.clamp(f64::from(bounds.min[axis]), f64::from(bounds.max[axis]))
    });
    // The smallest ID bounds the entire subtree when its distance ties the best.
    Closest {
        squared: squared(delta),
        id: bounds.min_id,
    }
}

fn search(nodes: &[Node], query: [f64; 3], best: &mut Closest) {
    let (left, root_and_right) = nodes.split_at(nodes.len() / 2);
    let (root, right) = root_and_right
        .split_first()
        .expect("nonempty sample subtree");
    let delta = std::array::from_fn(|axis| query[axis] - f64::from(root.point[axis]));
    let candidate = Closest {
        squared: squared(delta),
        id: root.id,
    };
    if candidate < *best {
        *best = candidate;
    }
    let left_key = lower_key(left, query);
    let right_key = lower_key(right, query);
    let (near, near_key, far, far_key) = if left_key <= right_key {
        (left, left_key, right, right_key)
    } else {
        (right, right_key, left, left_key)
    };
    if near_key < *best {
        search(near, query, best);
    }
    if far_key < *best {
        search(far, query, best);
    }
}
