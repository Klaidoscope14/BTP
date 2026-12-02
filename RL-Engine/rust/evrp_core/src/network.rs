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
    // f64 -> native-endian bytes in one copy
    let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
    PyBytes::new(py, raw)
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

// ── synthetic traffic tables (utils/traffic.py synthetic_network) ───────────

/// Floyd–Warshall in place (utils.traffic.shortest_path_closure): zero
/// diagonal, then m[i][j] = min(m[i][j], m[i][k] + m[k][j]) for k = 0..n.
/// Row and column k do not change during step k (m[k][k] = 0), so updating in
/// place gives the same values as numpy's buffered np.minimum.
fn closure(m: &mut [f64], n: usize) {
    for i in 0..n {
        m[i * n + i] = 0.0;
    }
    for k in 0..n {
        for i in 0..n {
            let mik = m[i * n + k];
            for j in 0..n {
                let c = mik + m[k * n + j];
                if c < m[i * n + j] {
                    m[i * n + j] = c;
                }
            }
        }
    }
}

/// utils.traffic.make_fifo on (days, slots, n, n): two passes around the day,
/// tt[:, s+1] = max(tt[:, s+1], tt[:, s] - 0.95 * slot_hours).
fn fifo(tt: &mut [f64], days: usize, slots: usize, nn: usize, slot_hours: f64) {
    let floor_drop = 0.95 * slot_hours;
    for _ in 0..2 {
        for s in 0..slots {
            let nxt = (s + 1) % slots;
            for d in 0..days {
                let a = (d * slots + s) * nn;
                let b = (d * slots + nxt) * nn;
                for k in 0..nn {
                    let c = tt[a + k] - floor_drop;
                    if c > tt[b + k] {
                        tt[b + k] = c;
                    }
                }
            }
        }
    }
}

/// The heavy part of synthetic_network + RoadNetwork.__post_init__, given the
/// random draws Python made (so the tables are bit-identical to numpy's):
///   dist0  (n, n)        straight-line distance x detour factor
///   sens   (n, n)        per-pair congestion sensitivity (diagonal 1)
///   profs  (days, slots) congestion profile of each day
/// Returns float64 bytes: dist (n, n), tt and ef (days, slots, n, n), fmin,
/// fmax, tmin, emin_dist (n, n), the fields of a ready RoadNetwork.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn synthetic_tables<'py>(
    py: Python<'py>,
    dist0: &[u8],
    sens: &[u8],
    profs: &[u8],
    n: usize,
    days: usize,
    slots: usize,
    v_free: f64,
    v_ref: f64,
    aero_share: f64,
    stop_go: f64,
    slot_hours: f64,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let nn = n * n;
    let mut dist = f64s(dist0, "dist0")?;
    let sens = f64s(sens, "sens")?;
    let profs = f64s(profs, "profs")?;
    if dist.len() != nn || sens.len() != nn || profs.len() != days * slots {
        return Err(PyValueError::new_err("synthetic_tables: sizes do not match"));
    }
    let total = days * slots * nn;
    // synthetic_network: road distance = closure of the detoured straight lines
    closure(&mut dist, n);
    let mut tt = vec![0.0f64; total];
    let mut ef = vec![0.0f64; total];
    // each day is independent (tables and FIFO repair): one thread per day
    let day_len = slots * nn;
    // per day: (fmin, fmax, tmin) over its slots, combined below
    let per_day: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = py.detach(|| {
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (d, (tt_d, ef_d)) in tt.chunks_mut(day_len).zip(ef.chunks_mut(day_len)).enumerate() {
                let (dist, sens, profs) = (&dist, &sens, &profs);
                handles.push(scope.spawn(move || {
                    for s in 0..slots {
                        let prof = profs[d * slots + s];
                        let o = s * nn;
                        for k in 0..nn {
                            let share = (1.0 - sens[k] * (1.0 - prof)).max(0.2).min(1.2);
                            let v = v_free * share;
                            tt_d[o + k] = if dist[k] > 0.0 { dist[k] / v } else { 0.0 };
                            let r = v / v_ref;
                            ef_d[o + k] = ((1.0 - aero_share) + aero_share * (r * r))
                                + stop_go * (1.0 - share).max(0.0);
                        }
                        for i in 0..n {
                            ef_d[o + i * n + i] = 1.0;
                        }
                    }
                    // RoadNetwork.__post_init__: make_fifo works day by day
                    fifo(tt_d, 1, slots, nn, slot_hours);
                    // min / max are exact whatever the order, so per day then combined
                    let (mut lo, mut hi, mut tm) = (ef_d[..nn].to_vec(), ef_d[..nn].to_vec(), tt_d[..nn].to_vec());
                    for s in 1..slots {
                        let o = s * nn;
                        for k in 0..nn {
                            let e = ef_d[o + k];
                            if e < lo[k] {
                                lo[k] = e;
                            }
                            if e > hi[k] {
                                hi[k] = e;
                            }
                            if tt_d[o + k] < tm[k] {
                                tm[k] = tt_d[o + k];
                            }
                        }
                    }
                    (lo, hi, tm)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    });
    // RoadNetwork.__post_init__
    closure(&mut dist, n);
    let (mut fmin, mut fmax, mut tmin) = per_day[0].clone();
    for (lo, hi, tm) in &per_day[1..] {
        for k in 0..nn {
            if lo[k] < fmin[k] {
                fmin[k] = lo[k];
            }
            if hi[k] > fmax[k] {
                fmax[k] = hi[k];
            }
            if tm[k] < tmin[k] {
                tmin[k] = tm[k];
            }
        }
    }
    closure(&mut tmin, n);
    let mut emin: Vec<f64> = dist.iter().zip(&fmin).map(|(a, b)| a * b).collect();
    closure(&mut emin, n);
    Ok(vec![to_bytes(py, &dist), to_bytes(py, &tt), to_bytes(py, &ef), to_bytes(py, &fmin),
            to_bytes(py, &fmax), to_bytes(py, &tmin), to_bytes(py, &emin)])
}
