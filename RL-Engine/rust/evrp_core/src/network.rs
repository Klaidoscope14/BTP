//! Road tables for Track 4, ported from Python.
//!
//! `road_tables` = `build_tables` (traffic/build_tables.py): fastest paths
//!   between the map's nodes on a SUMO road graph, for every day and 15-minute
//!   slot, in parallel threads. Same path weights and sums as the networkx
//!   version; only exact ties between equally fast paths may resolve differently.
//!
//! Large arrays travel as raw float64 bytes (native order), like the solver's.
//! (A Rust port of RoadNetwork's per-episode set-up was tried and dropped: copying
//! the tables across cost more than numpy's vectorised FIFO / Floyd–Warshall.)

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

fn f64s(raw: &[u8], what: &str) -> PyResult<Vec<f64>> {
    if raw.len() % 8 != 0 {
        return Err(PyValueError::new_err(format!("{what}: byte length is not a multiple of 8")));
    }
    Ok(raw.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect())
}

fn to_bytes<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for x in v {
        out.extend_from_slice(&x.to_ne_bytes());
    }
    PyBytes::new(py, &out)
}

// ── road tables ──────────────────────────────────────────────────────────────

#[derive(Copy, Clone, PartialEq)]
struct Item {
    cost: f64,
    node: usize,
}
impl Eq for Item {}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> Ordering {
        // min-heap on cost, then node id for a deterministic order
        o.cost.partial_cmp(&self.cost).unwrap_or(Ordering::Equal).then_with(|| o.node.cmp(&self.node))
    }
}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

struct Graph {
    start: Vec<usize>, // CSR: edges of junction u are start[u]..start[u+1]
    to: Vec<usize>,
    eidx: Vec<usize>, // index into the edge arrays
}

impl Graph {
    fn new(nj: usize, from: &[usize], to: &[usize]) -> Graph {
        let mut deg = vec![0usize; nj + 1];
        for &a in from {
            deg[a + 1] += 1;
        }
        for u in 0..nj {
            deg[u + 1] += deg[u];
        }
        let mut fill = deg.clone();
        let mut t = vec![0; from.len()];
        let mut ei = vec![0; from.len()];
        for (e, (&a, &b)) in from.iter().zip(to).enumerate() {
            t[fill[a]] = b;
            ei[fill[a]] = e;
            fill[a] += 1;
        }
        Graph { start: deg, to: t, eidx: ei }
    }

    /// Fastest paths from `src` by `w`; along each chosen path also sums
    /// `a` and `b` (in path order from the source, as Python's sum() does).
    /// Returns (cost, sum_a, sum_b) per junction; unreachable = infinite cost.
    fn dijkstra(&self, src: usize, w: &[f64], a: &[f64], b: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let nj = self.start.len() - 1;
        let mut cost = vec![f64::INFINITY; nj];
        let mut sa = vec![0.0; nj];
        let mut sb = vec![0.0; nj];
        let mut done = vec![false; nj];
        let mut heap = BinaryHeap::new();
        cost[src] = 0.0;
        heap.push(Item { cost: 0.0, node: src });
        while let Some(Item { cost: c, node: u }) = heap.pop() {
            if done[u] {
                continue;
            }
            done[u] = true;
            for k in self.start[u]..self.start[u + 1] {
                let v = self.to[k];
                let e = self.eidx[k];
                let nc = c + w[e];
                if nc < cost[v] {
                    cost[v] = nc;
                    sa[v] = sa[u] + a[e];
                    sb[v] = sb[u] + b[e];
                    heap.push(Item { cost: nc, node: v });
                }
            }
        }
        (cost, sa, sb)
    }
}

/// build_tables.energy_factor
fn energy_factor(v: f64, v_ref: f64, v_free: f64) -> f64 {
    let (aero, stop_go) = (0.3, 0.3);
    let share = if v_free > 0.0 { v / v_free } else { 1.0 };
    let r = v / v_ref;
    (1.0 - aero) + aero * (r * r) + stop_go * f64::max(0.0, 1.0 - share)
}

/// Road tables between `nodes` (junction indices) of a directed road graph.
///
/// Edges: from / to junction index, length (m), free-flow speed (m/s);
/// speeds: (days, slots, edges) m/s. Returns (dist km (n, n), tt h
/// (days, slots, n, n), ef (days, slots, n, n)) as float64 bytes.
/// `dist` is the length of the fastest free-flow path; tt and ef use the
/// fastest path on each slot's speeds, ef = sum(factor x length) / sum(length).
#[pyfunction]
#[pyo3(signature = (n_junctions, edge_from, edge_to, edge_len, edge_vmax, speeds, days, slots, nodes, v_ref, threads=0))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn road_tables<'py>(
    py: Python<'py>,
    n_junctions: usize,
    edge_from: Vec<usize>,
    edge_to: Vec<usize>,
    edge_len: Vec<f64>,
    edge_vmax: Vec<f64>,
    speeds: &[u8],
    days: usize,
    slots: usize,
    nodes: Vec<usize>,
    v_ref: f64,
    threads: usize,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let ne = edge_from.len();
    if edge_to.len() != ne || edge_len.len() != ne || edge_vmax.len() != ne {
        return Err(PyValueError::new_err("edge arrays differ in length"));
    }
    if edge_from.iter().chain(&edge_to).chain(&nodes).any(|&j| j >= n_junctions) {
        return Err(PyValueError::new_err("junction index out of range"));
    }
    let speeds = f64s(speeds, "speeds")?;
    if speeds.len() != days * slots * ne {
        return Err(PyValueError::new_err("speeds must be (days, slots, edges)"));
    }
    let n = nodes.len();
    let nn = n * n;
    let g = Graph::new(n_junctions, &edge_from, &edge_to);

    // road distance: length of the fastest free-flow path
    let t_free: Vec<f64> = edge_len.iter().zip(&edge_vmax).map(|(l, v)| l / v).collect();
    let zeros = vec![0.0; ne];
    let mut dist = vec![0.0; nn];
    for (i, &src) in nodes.iter().enumerate() {
        let (c, len, _) = g.dijkstra(src, &t_free, &edge_len, &zeros);
        for (j, &dst) in nodes.iter().enumerate() {
            if i == j {
                continue;
            }
            if !c[dst].is_finite() {
                return Err(PyValueError::new_err(format!(
                    "node {j} is not reachable from node {i} on the road network"
                )));
            }
            dist[i * n + j] = len[dst] / 1000.0;
        }
    }

    let tasks = days * slots;
    let mut tt = vec![0.0; tasks * nn];
    let mut ef = vec![1.0; tasks * nn];
    let nthreads = if threads == 0 {
        std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1)
    } else {
        threads
    }
    .min(tasks.max(1));

    py.detach(|| {
        let work = |task: usize, tt_out: &mut [f64], ef_out: &mut [f64]| {
            let sp = &speeds[task * ne..(task + 1) * ne];
            let w: Vec<f64> = edge_len.iter().zip(sp).map(|(l, s)| l / s).collect();
            let f: Vec<f64> = (0..ne).map(|e| energy_factor(sp[e], v_ref, edge_vmax[e]) * edge_len[e]).collect();
            for (i, &src) in nodes.iter().enumerate() {
                let (c, len, fs) = g.dijkstra(src, &w, &edge_len, &f);
                for (j, &dst) in nodes.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    tt_out[i * n + j] = c[dst] / 3600.0;
                    ef_out[i * n + j] = if len[dst] > 0.0 { fs[dst] / len[dst] } else { 1.0 };
                }
            }
        };
        // each thread takes every nthreads-th (day, slot) table
        let mut tt_chunks: Vec<&mut [f64]> = tt.chunks_mut(nn).collect();
        let mut ef_chunks: Vec<&mut [f64]> = ef.chunks_mut(nn).collect();
        let mut buckets: Vec<Vec<(usize, &mut [f64], &mut [f64])>> = (0..nthreads).map(|_| Vec::new()).collect();
        for (task, (t, e)) in tt_chunks.drain(..).zip(ef_chunks.drain(..)).enumerate() {
            buckets[task % nthreads].push((task, t, e));
        }
        std::thread::scope(|s| {
            for bucket in buckets {
                let work = &work;
                s.spawn(move || {
                    for (task, t, e) in bucket {
                        work(task, t, e);
                    }
                });
            }
        });
    });
    Ok((to_bytes(py, &dist), to_bytes(py, &tt), to_bytes(py, &ef)))
}
