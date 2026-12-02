//! Exact solver for the fixed-order EVRP charging problem, as a Python extension.
//!
//! A line-by-line port of `EVRPEnv.simulate` / `charge_target` / `_arrive` /
//! `valid_legs` (envs/evrp_env.py) and the branch-and-bound search in
//! `utils/optimal_solver.py`. Floating-point operations are done in the same
//! order as the Python code so both give the same costs; the Python side
//! (`solve_optimal(..., backend="rust")`) builds the problem dict from an env
//! and the tests check Rust against Python on many random routes.

mod network;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const ENV_EPS: f64 = 1e-6; // envs/evrp_env.py EPS
const EPS: f64 = 1e-9; // utils/optimal_solver.py EPS

struct Problem {
    n: usize,              // number of nodes (distance matrix is n x n)
    dist: Vec<f64>,        // row-major n x n
    seq: Vec<usize>,       // mandatory stops: customers in order, then the depot
    stations: Vec<usize>,  // global node index of each station
    prices: Vec<f64>,      // stations x 24, $/kWh by hour
    levels: Vec<f64>,      // charge levels (fractions of capacity), sorted
    cap: f64,
    cons: f64,             // base kWh per distance unit
    rates: Vec<f64>,       // kWh per distance unit on each leg (load/speed, Track 3)
    uniform: bool,         // every rate == cons (the original model)
    speed: f64,
    charge_rate: f64,      // kWh per hour
    dpc: f64,              // $ per distance unit
    need: Vec<f64>,        // least battery on arriving at stop j (may be inf)
    tw_e: Vec<f64>,        // window opens (per mandatory stop)
    tw_l: Vec<f64>,        // window closes (inf = none)
    late_fixed: f64,
    late_per_hour: f64,
    service: f64,          // hours at each customer (not at the final depot)
    clamp: bool,
    e_station_to_end: Vec<f64>, // legs x stations: energy station -> end of route, direct
    e_suffix: Vec<f64>,    // energy of the direct route after leg j
    taper: bool,           // non-linear charging above the knee
    knee: f64,             // taper_soc * capacity
    taper_k: f64,          // (1 - taper_end_rate) / (capacity - knee)
    p_min: f64,            // cheapest price on the map (lower bound)
    // Track 4: road traffic (this episode's day) and the cost of time
    net: bool,             // false: straight lines at constant speed
    slot_h: f64,           // hours per departure slot
    nslots: usize,
    tt: Vec<f64>,          // slots x n x n travel time (h), slot midpoints
    ef: Vec<f64>,          // slots x n x n energy factor
    fmax: Vec<f64>,        // n x n largest factor over the day
    fmin: Vec<f64>,        // n x n lower bound on distance x factor over any path (emin_dist)
    tmin: Vec<f64>,        // n x n fastest travel time over the day
    lam: f64,              // $ per hour of route time (0 = off)
    t_suffix: Vec<f64>,    // fastest time (+ service) of the direct route after leg j
}

#[derive(Clone, Copy)]
struct Leg {
    station: Option<usize>,
    target: usize,
    energy: f64,
    battery: f64,
    time: f64,
    objective: f64,
    arrival: f64,          // reaching the stop (lateness is judged on this)
}

impl Problem {
    #[inline]
    fn d(&self, a: usize, b: usize) -> f64 {
        self.dist[a * self.n + b]
    }
    #[inline]
    fn m(&self) -> usize {
        self.stations.len()
    }
    fn n_actions(&self) -> usize {
        1 + self.m() * self.levels.len()
    }
    #[inline]
    fn energy_for_dist(&self, d: f64) -> f64 {
        d * self.cons
    }
    /// `EVRPEnv.leg_energy`: distance d on leg `leg` (that leg's load and speed).
    #[inline]
    fn leg_energy(&self, d: f64, leg: usize) -> f64 {
        d * self.rates[leg]
    }
    /// `World.charge_time`: hours to add `energy` kWh starting from `start` kWh.
    fn charge_time(&self, energy: f64, start: f64) -> f64 {
        if !self.taper {
            return energy / self.charge_rate;
        }
        let knee = self.knee;
        let end = start + energy;
        let mut t = 0.0;
        if start < knee {
            t += (end.min(knee) - start) / self.charge_rate;
        }
        if end > knee {
            let x0 = start.max(knee);
            let k = self.taper_k;
            t += ((1.0 - k * (x0 - knee)) / (1.0 - k * (end - knee))).ln() / (self.charge_rate * k);
        }
        t
    }
    #[inline]
    fn price_at(&self, s: usize, t: f64) -> f64 {
        // Python: int(t % 24.0) % 24
        let hour = (t.rem_euclid(24.0) as usize) % 24;
        self.prices[s * 24 + hour]
    }

    /// `World.travel_time` / `RoadNetwork._interp`: same operations, same order.
    fn interp(&self, table: &[f64], a: usize, b: usize, t: f64) -> f64 {
        let x = t.rem_euclid(24.0) / self.slot_h - 0.5;
        let i = x.floor();
        let f = x - i;
        let s = self.nslots as i64;
        let i0 = (i as i64).rem_euclid(s) as usize;
        let i1 = ((i as i64) + 1).rem_euclid(s) as usize;
        let n = self.n;
        table[(i0 * n + a) * n + b] * (1.0 - f) + table[(i1 * n + a) * n + b] * f
    }
    fn travel_time(&self, a: usize, b: usize, t: f64) -> f64 {
        if !self.net {
            return self.d(a, b) / self.speed;
        }
        if a == b {
            return 0.0;
        }
        self.interp(&self.tt, a, b, t)
    }
    /// `EVRPEnv.leg_energy_at`
    fn leg_energy_at(&self, a: usize, b: usize, leg: usize, t: f64) -> f64 {
        let e = self.leg_energy(self.d(a, b), leg);
        if !self.net {
            return e;
        }
        let f = if a == b { 1.0 } else { self.interp(&self.ef, a, b, t) };
        e * f
    }
    /// `EVRPEnv.leg_energy_max`
    fn leg_energy_max(&self, a: usize, b: usize, leg: usize) -> f64 {
        let e = self.leg_energy(self.d(a, b), leg);
        if !self.net {
            return e;
        }
        e * self.fmax[a * self.n + b]
    }
    fn service_at(&self, leg: usize) -> f64 {
        if leg + 1 < self.seq.len() { self.service } else { 0.0 }
    }

    fn charge_target(&self, s: usize, level: usize, leg: usize) -> f64 {
        let target = self.seq[leg];
        let enough = self.leg_energy_max(self.stations[s], target, leg) + self.need[leg];
        let mut goal = self.cap.min((self.levels[level] * self.cap).max(enough));
        if self.clamp {
            let finish = self.e_station_to_end[leg * self.m() + s];
            goal = goal.min(enough.max(finish));
        }
        goal
    }

    /// `_arrive`: apply stop `leg`'s time window to a leg reaching it.
    fn arrive(&self, leg: usize, start: f64, cost: f64, arrival: f64, mut out: Leg) -> Leg {
        let early = self.tw_e[leg];
        let late = self.tw_l[leg];
        out.time = arrival.max(early);
        if self.service != 0.0 && leg + 1 < self.seq.len() {
            out.time = out.time + self.service;
        }
        let late_h = arrival - late;
        let penalty = if late_h > ENV_EPS {
            self.late_fixed + self.late_per_hour * late_h
        } else {
            0.0
        };
        out.objective = cost + penalty;
        if self.lam != 0.0 {
            out.objective = out.objective + self.lam * (out.time - start);
        }
        out
    }

    /// `simulate`: drive leg `leg` from (node, battery, time) with `action`.
    fn simulate(&self, node: usize, battery: f64, time: f64, leg: usize, action: usize) -> Option<Leg> {
        if self.net {
            return self.simulate_traffic(node, battery, time, leg, action);
        }
        let target = self.seq[leg];
        if action == 0 {
            let d = self.d(node, target);
            let e = self.leg_energy(d, leg);
            if e > battery + ENV_EPS {
                return None;
            }
            let arrival = time + d / self.speed;
            let cost = d * self.dpc + 0.0;
            let leg_out = Leg { station: None, target, energy: 0.0, battery: battery - e, time: arrival, objective: 0.0, arrival };
            return Some(self.arrive(leg, time, cost, arrival, leg_out));
        }
        let nl = self.levels.len();
        let station = (action - 1) / nl;
        let level = (action - 1) % nl;
        let s_glob = self.stations[station];
        let d1 = self.d(node, s_glob);
        let d2 = self.d(s_glob, target);
        let e1 = self.leg_energy(d1, leg);
        let e2 = self.leg_energy(d2, leg);
        if e1 > battery + ENV_EPS {
            return None;
        }
        let b_station = battery - e1;
        let t_station = time + d1 / self.speed;
        let leave = b_station.max(self.charge_target(station, level, leg));
        if e2 > leave + ENV_EPS {
            return None;
        }
        let energy = leave - b_station;
        let price = self.price_at(station, t_station);
        let t_leave = t_station + self.charge_time(energy, b_station);
        let d = d1 + d2;
        let cost = d * self.dpc + price * energy;
        let arrival = t_leave + d2 / self.speed;
        let leg_out = Leg { station: Some(station), target, energy, battery: leave - e2, time: arrival, objective: 0.0, arrival };
        Some(self.arrive(leg, time, cost, arrival, leg_out))
    }

    /// `EVRPEnv._simulate_traffic`: time-dependent travel and energy.
    fn simulate_traffic(&self, node: usize, battery: f64, time: f64, leg: usize, action: usize) -> Option<Leg> {
        let target = self.seq[leg];
        if action == 0 {
            let d = self.d(node, target);
            let e = self.leg_energy_at(node, target, leg, time);
            if e > battery + ENV_EPS {
                return None;
            }
            let arrival = time + self.travel_time(node, target, time);
            let cost = d * self.dpc + 0.0;
            let leg_out = Leg { station: None, target, energy: 0.0, battery: battery - e, time: arrival, objective: 0.0, arrival };
            return Some(self.arrive(leg, time, cost, arrival, leg_out));
        }
        let nl = self.levels.len();
        let station = (action - 1) / nl;
        let level = (action - 1) % nl;
        let s_glob = self.stations[station];
        let d1 = self.d(node, s_glob);
        let d2 = self.d(s_glob, target);
        let e1 = self.leg_energy_at(node, s_glob, leg, time);
        if e1 > battery + ENV_EPS {
            return None;
        }
        let b_station = battery - e1;
        let t_station = time + self.travel_time(node, s_glob, time);
        let leave = b_station.max(self.charge_target(station, level, leg));
        let energy = leave - b_station;
        let price = self.price_at(station, t_station);
        let t_leave = t_station + self.charge_time(energy, b_station);
        let e2 = self.leg_energy_at(s_glob, target, leg, t_leave);
        if e2 > leave + ENV_EPS {
            return None;
        }
        let arrival = t_leave + self.travel_time(s_glob, target, t_leave);
        let d = d1 + d2;
        let cost = d * self.dpc + price * energy;
        let leg_out = Leg { station: Some(station), target, energy, battery: leave - e2, time: arrival, objective: 0.0, arrival };
        Some(self.arrive(leg, time, cost, arrival, leg_out))
    }

    /// `valid_legs`: actions that keep the route finishable (and charge something).
    fn valid_legs(&self, node: usize, battery: f64, time: f64, leg: usize, out: &mut Vec<(usize, Leg)>) {
        out.clear();
        let need = self.need[leg];
        for a in 0..self.n_actions() {
            if let Some(r) = self.simulate(node, battery, time, leg, a) {
                if r.battery < need - ENV_EPS {
                    continue;
                }
                if r.station.is_some() && r.energy <= ENV_EPS {
                    continue;
                }
                out.push((a, r));
            }
        }
    }
}

#[inline]
fn round_key(x: f64, scale: f64) -> i64 {
    (x * scale).round() as i64
}

struct Search<'a> {
    p: &'a Problem,
    suffix: Vec<f64>,
    best_cost: f64,
    best_actions: Vec<usize>,
    memo: HashMap<(usize, i64, i64), f64>,
    path: Vec<usize>,
    nodes: u64,
    stop: bool,
    start: Instant,
    time_limit: f64,
    max_nodes: Option<u64>,
}

impl<'a> Search<'a> {
    fn lower_bound(&self, node: usize, battery: f64, leg: usize, cost: f64) -> f64 {
        let n_legs = self.p.seq.len();
        if leg >= n_legs {
            return cost;
        }
        let d0 = self.p.d(node, self.p.seq[leg]);
        let d = d0 + self.suffix[leg];
        let target = self.p.seq[leg];
        let energy = if self.p.uniform {
            self.p.energy_for_dist(d)
        } else if !self.p.net {
            self.p.leg_energy(d0, leg) + self.p.e_suffix[leg]
        } else {
            self.p.leg_energy(self.p.fmin[node * self.p.n + target], leg) + self.p.e_suffix[leg]
        };
        let missing = (energy - battery).max(0.0);
        let mut lb = cost + d * self.p.dpc + missing * self.p.p_min;
        if self.p.lam != 0.0 {
            let t0 = if self.p.net { self.p.tmin[node * self.p.n + target] } else { d0 / self.p.speed };
            // the missing energy must be charged, at no more than full power
            lb += self.p.lam * (t0 + self.p.service_at(leg) + self.p.t_suffix[leg]
                                + missing / self.p.charge_rate);
        }
        lb
    }

    fn dfs(&mut self, node: usize, battery: f64, t: f64, leg: usize, cost: f64) {
        if self.stop {
            return;
        }
        self.nodes += 1;
        if self.nodes % 2048 == 0 {
            let over_time = self.start.elapsed().as_secs_f64() > self.time_limit;
            let over_nodes = self.max_nodes.map_or(false, |m| self.nodes > m);
            if over_time || over_nodes {
                self.stop = true;
                return;
            }
        }
        if leg >= self.p.seq.len() {
            if cost < self.best_cost - EPS {
                self.best_cost = cost;
                self.best_actions = self.path.clone();
            }
            return;
        }
        let key = (leg, round_key(battery, 1e6), round_key(t, 1e6));
        if let Some(&seen) = self.memo.get(&key) {
            if seen <= cost + EPS {
                return;
            }
        }
        self.memo.insert(key, cost);

        let mut legs = Vec::with_capacity(self.p.n_actions());
        self.p.valid_legs(node, battery, t, leg, &mut legs);
        let mut outcomes: HashSet<(i64, i64, i64)> = HashSet::with_capacity(legs.len());
        let mut children: Vec<(f64, usize, Leg, f64)> = Vec::with_capacity(legs.len());
        for (a, r) in legs {
            let c = cost + r.objective;
            let sig = (round_key(r.battery, 1e6), round_key(r.time, 1e6), round_key(c, 1e9));
            if !outcomes.insert(sig) {
                continue; // same outcome as a cheaper-indexed action
            }
            let lb = self.lower_bound(r.target, r.battery, leg + 1, c);
            if lb < self.best_cost - EPS {
                children.push((lb, a, r, c));
            }
        }
        children.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        for (lb, a, r, c) in children {
            if lb >= self.best_cost - EPS {
                break;
            }
            self.path.push(a);
            self.dfs(r.target, r.battery, r.time, leg + 1, c);
            self.path.pop();
        }
    }
}

fn get<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    d.get_item(key)?
        .ok_or_else(|| PyKeyError::new_err(key.to_string()))?
        .extract::<T>()
        .map_err(Into::into)
}

/// A float array: a list of floats, or the raw bytes of a float64 array
/// (`np.ascontiguousarray(a, np.float64).tobytes()`), which skips building a
/// Python list for the large traffic tables.
fn get_f64s(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    let item = d.get_item(key)?.ok_or_else(|| PyKeyError::new_err(key.to_string()))?;
    if let Ok(b) = item.cast::<PyBytes>() {
        let raw = b.as_bytes();
        if raw.len() % 8 != 0 {
            return Err(PyValueError::new_err(format!("{key}: byte length is not a multiple of 8")));
        }
        return Ok(raw.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect());
    }
    item.extract::<Vec<f64>>().map_err(Into::into)
}

fn problem_from_dict(problem: &Bound<'_, PyDict>) -> PyResult<Problem> {
    let p = Problem {
        n: get(problem, "n")?,
        dist: get_f64s(problem, "dist")?,
        seq: get(problem, "seq")?,
        stations: get(problem, "stations")?,
        prices: get_f64s(problem, "prices")?,
        levels: get(problem, "levels")?,
        cap: get(problem, "cap")?,
        cons: get(problem, "cons")?,
        rates: get(problem, "rates")?,
        uniform: get(problem, "uniform")?,
        speed: get(problem, "speed")?,
        charge_rate: get(problem, "charge_rate")?,
        dpc: get(problem, "dpc")?,
        need: get(problem, "need")?,
        tw_e: get(problem, "tw_earliest")?,
        tw_l: get(problem, "tw_latest")?,
        late_fixed: get(problem, "late_fixed")?,
        late_per_hour: get(problem, "late_per_hour")?,
        service: get(problem, "service")?,
        clamp: get(problem, "clamp")?,
        e_station_to_end: get_f64s(problem, "e_station_to_end")?,
        e_suffix: get(problem, "e_suffix")?,
        taper: get(problem, "taper")?,
        knee: get(problem, "knee")?,
        taper_k: get(problem, "taper_k")?,
        p_min: get(problem, "p_min")?,
        net: get(problem, "net")?,
        slot_h: get(problem, "slot_h")?,
        nslots: get(problem, "nslots")?,
        tt: get_f64s(problem, "tt")?,
        ef: get_f64s(problem, "ef")?,
        fmax: get_f64s(problem, "fmax")?,
        fmin: get_f64s(problem, "fmin")?,
        tmin: get_f64s(problem, "tmin")?,
        lam: get(problem, "lam")?,
        t_suffix: get(problem, "t_suffix")?,
    };
    let n_legs = p.seq.len();
    if p.dist.len() != p.n * p.n
        || p.prices.len() != p.m() * 24
        || p.need.len() != n_legs
        || p.tw_e.len() != n_legs
        || p.tw_l.len() != n_legs
        || p.e_station_to_end.len() != n_legs * p.m()
        || p.rates.len() != n_legs
        || p.e_suffix.len() != n_legs
        || p.t_suffix.len() != n_legs
        || (p.net && (p.tt.len() != p.nslots * p.n * p.n || p.ef.len() != p.tt.len()
                      || p.fmax.len() != p.n * p.n || p.fmin.len() != p.n * p.n
                      || p.tmin.len() != p.n * p.n || p.nslots == 0))
    {
        return Err(PyValueError::new_err("inconsistent problem sizes"));
    }
    Ok(p)
}

/// solve(problem: dict) -> (cost, actions, proven, nodes, seconds)
///
/// `problem` holds the route and the start state; see utils/optimal_solver.py
/// (`_rust_problem`) for how it is built from an EVRPEnv. Optional keys
/// "incumbent_cost" and "incumbent_actions": a known feasible plan and its
/// cost, used as the first best-so-far (the search proves it optimal or finds
/// a cheaper plan).
#[pyfunction]
fn solve(problem: &Bound<'_, PyDict>) -> PyResult<(f64, Vec<usize>, bool, u64, f64)> {
    let p = problem_from_dict(problem)?;
    let n_legs = p.seq.len();
    let node: usize = get(problem, "node")?;
    let battery: f64 = get(problem, "battery")?;
    let time: f64 = get(problem, "time")?;
    let leg: usize = get(problem, "leg")?;
    let time_limit: f64 = get(problem, "time_limit")?;
    let max_nodes: Option<u64> = get(problem, "max_nodes")?;
    let inc_cost: Option<f64> = match problem.get_item("incumbent_cost")? {
        Some(v) => v.extract()?,
        None => None,
    };
    let inc_actions: Vec<usize> = match problem.get_item("incumbent_actions")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => Vec::new(),
    };

    // suffix[j] = direct distance seq[j] -> seq[j+1] -> ... -> depot
    let mut suffix = vec![0.0; n_legs + 1];
    for j in (0..n_legs.saturating_sub(1)).rev() {
        suffix[j] = p.d(p.seq[j], p.seq[j + 1]) + suffix[j + 1];
    }

    let mut s = Search {
        p: &p,
        suffix,
        best_cost: inc_cost.unwrap_or(f64::INFINITY),
        best_actions: if inc_cost.is_some() { inc_actions } else { Vec::new() },
        memo: HashMap::new(),
        path: Vec::new(),
        nodes: 0,
        stop: false,
        start: Instant::now(),
        time_limit,
        max_nodes,
    };
    s.dfs(node, battery, time, leg, 0.0);
    let secs = s.start.elapsed().as_secs_f64();
    Ok((s.best_cost, s.best_actions, !s.stop, s.nodes, secs))
}

/// The environment's action mask (`EVRPEnv.action_masks`) for one episode:
/// built once per reset from the same problem dict as `solve`, then asked
/// once per step. Same transitions, same floating-point operations as the
/// Python code, so the masks are identical (tested).
#[pyclass]
struct MaskEngine {
    p: Problem,
    buf: Vec<(usize, Leg)>,
}

#[pymethods]
impl MaskEngine {
    #[new]
    fn new(problem: &Bound<'_, PyDict>) -> PyResult<Self> {
        let p = problem_from_dict(problem)?;
        let cap = p.n_actions();
        Ok(MaskEngine { p, buf: Vec::with_capacity(cap) })
    }

    /// Number of actions on this map: 1 + stations x levels (no padding slots).
    fn n_actions(&self) -> usize {
        self.p.n_actions()
    }

    /// fastest(node, battery, time, leg) -> (action, battery, arrival, target)
    /// of the safe action that reaches the stop first (ties: lowest action),
    /// or None: the reference plan behind random time windows.
    fn fastest(&mut self, node: usize, battery: f64, time: f64, leg: usize)
        -> Option<(usize, f64, f64, usize)> {
        if leg >= self.p.seq.len() {
            return None;
        }
        let mut buf = std::mem::take(&mut self.buf);
        self.p.valid_legs(node, battery, time, leg, &mut buf);
        let mut best: Option<(usize, f64, f64, usize)> = None;
        for (a, r) in buf.iter() {
            if best.map_or(true, |b| r.arrival < b.2) {
                best = Some((*a, r.battery, r.arrival, r.target));
            }
        }
        self.buf = buf;
        best
    }

    /// mask(node, battery, time, leg, deadline) -> list[bool] of n_actions():
    /// safe actions that reach the stop by `deadline` (latest_arrival + EPS)
    /// when there are any, else every safe action, else every drivable one,
    /// else only "go direct" (stranded).
    fn mask(&mut self, node: usize, battery: f64, time: f64, leg: usize, deadline: f64) -> Vec<bool> {
        let n = self.p.n_actions();
        let mut m = vec![false; n];
        if leg >= self.p.seq.len() {
            m[0] = true;
            return m;
        }
        let mut buf = std::mem::take(&mut self.buf);
        self.p.valid_legs(node, battery, time, leg, &mut buf);
        let mut any = false;
        for (a, r) in buf.iter() {
            if r.arrival <= deadline {
                m[*a] = true;
                any = true;
            }
        }
        if !any {
            for (a, _) in buf.iter() {
                m[*a] = true;
                any = true;
            }
        }
        self.buf = buf;
        if !any {
            for a in 0..n {
                if self.p.simulate(node, battery, time, leg, a).is_some() {
                    m[a] = true;
                    any = true;
                }
            }
        }
        if !any {
            m[0] = true;
        }
        m
    }
}

#[pymodule]
fn evrp_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_class::<MaskEngine>()?;
    m.add_function(wrap_pyfunction!(network::road_tables, m)?)?;
    Ok(())
}
