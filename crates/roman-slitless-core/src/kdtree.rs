//! Zero-dependency exact 2D KD-tree for astronomical coordinate matching and clustering.

#[derive(Clone, Debug)]
struct Node {
    x: f64,
    y: f64,
    idx: usize,
    left: u32,
    right: u32,
}

const NONE: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct KdTree2D {
    nodes: Vec<Node>,
    root: u32,
}

impl KdTree2D {
    pub fn build(xs: &[f64], ys: &[f64]) -> Self {
        let n = xs.len();
        let mut pts: Vec<(f64, f64, usize)> = (0..n)
            .filter(|&i| xs[i].is_finite() && ys[i].is_finite())
            .map(|i| (xs[i], ys[i], i))
            .collect();
        let mut nodes = Vec::with_capacity(pts.len());
        let root = Self::build_rec(&mut pts, 0, &mut nodes);
        Self { nodes, root }
    }

    fn build_rec(pts: &mut [(f64, f64, usize)], depth: usize, nodes: &mut Vec<Node>) -> u32 {
        if pts.is_empty() {
            return NONE;
        }
        let mid = pts.len() / 2;
        if (depth & 1) == 0 {
            pts.select_nth_unstable_by(mid, |a, b| a.0.total_cmp(&b.0));
        } else {
            pts.select_nth_unstable_by(mid, |a, b| a.1.total_cmp(&b.1));
        }
        let (x, y, idx) = pts[mid];
        let id = nodes.len() as u32;
        nodes.push(Node {
            x,
            y,
            idx,
            left: NONE,
            right: NONE,
        });
        let left = Self::build_rec(&mut pts[..mid], depth + 1, nodes);
        let right = Self::build_rec(&mut pts[mid + 1..], depth + 1, nodes);
        nodes[id as usize].left = left;
        nodes[id as usize].right = right;
        id
    }

    /// Append all point indices within Euclidean distance `<= radius` of `(qx, qy)` to `out`.
    pub fn query_ball_into(&self, qx: f64, qy: f64, radius: f64, out: &mut Vec<usize>) {
        if self.root == NONE || !qx.is_finite() || !qy.is_finite() || radius < 0.0 {
            return;
        }
        let r2 = radius * radius;
        self.ball_rec(self.root, qx, qy, radius, r2, 0, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn ball_rec(
        &self,
        nid: u32,
        qx: f64,
        qy: f64,
        r: f64,
        r2: f64,
        depth: usize,
        out: &mut Vec<usize>,
    ) {
        if nid == NONE {
            return;
        }
        let node = &self.nodes[nid as usize];
        let dx = qx - node.x;
        let dy = qy - node.y;
        if dx * dx + dy * dy <= r2 {
            out.push(node.idx);
        }
        let diff = if (depth & 1) == 0 { dx } else { dy };
        let (first, second) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        self.ball_rec(first, qx, qy, r, r2, depth + 1, out);
        if diff.abs() <= r {
            self.ball_rec(second, qx, qy, r, r2, depth + 1, out);
        }
    }

    /// Nearest point strictly within `max_dist` (or any finite distance if `max_dist == f64::INFINITY`).
    /// Returns `Some((index, dist))` or `None`.
    pub fn nearest_within(&self, qx: f64, qy: f64, max_dist: f64) -> Option<(usize, f64)> {
        if self.root == NONE || !qx.is_finite() || !qy.is_finite() {
            return None;
        }
        let mut best_d2 = if max_dist.is_finite() {
            max_dist * max_dist
        } else {
            f64::INFINITY
        };
        let mut best_idx: Option<usize> = None;
        self.nn_rec(self.root, qx, qy, 0, &mut best_d2, &mut best_idx);
        best_idx.map(|i| (i, best_d2.sqrt()))
    }

    fn nn_rec(
        &self,
        nid: u32,
        qx: f64,
        qy: f64,
        depth: usize,
        best_d2: &mut f64,
        best_idx: &mut Option<usize>,
    ) {
        if nid == NONE {
            return;
        }
        let node = &self.nodes[nid as usize];
        let dx = qx - node.x;
        let dy = qy - node.y;
        let d2 = dx * dx + dy * dy;
        if d2 < *best_d2 {
            *best_d2 = d2;
            *best_idx = Some(node.idx);
        }
        let diff = if (depth & 1) == 0 { dx } else { dy };
        let (first, second) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        self.nn_rec(first, qx, qy, depth + 1, best_d2, best_idx);
        if diff * diff < *best_d2 {
            self.nn_rec(second, qx, qy, depth + 1, best_d2, best_idx);
        }
    }
}
