//! Batched training environment (plan A): `EVRPEnv.step` and the
//! station-encoder observation for many episodes at once.
//!
//! Episodes are generated in Python (`EVRPEnv.reset`, so the random maps,
//! routes and windows are exactly the Python ones) and handed over with
//! `EVRPEnv.export_episode()`. Each step then runs here: transition (the
//! solver's `Problem::simulate`), reward and totals, the action mask and the
//! observation. Floating-point operations follow envs/evrp_env.py in the same
//! order and the same precision (numpy's float32 where it uses float32), so
//! observations, masks and rewards match the Python env (tests/test_tracks.py).

use super::{get, get_f64s, problem_from_dict, Leg, Problem, ENV_EPS};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

const PHYSICS_GLOBAL: usize = 7;

#[inline]
fn squash(x: f64, scale: f64) -> f64 {
    let x = x.max(0.0);
    x / (x + scale)
}

/// Layout and options shared by every env of the batch.
#[derive(Clone)]
struct Cfg {
    k: usize,      // hourly prices ahead (price_lookahead)
    h: usize,      // legs ahead (route_horizon)
    slots: usize,  // station slots (max_stations)
    levels: usize, // charge levels
    physics: bool,
    lambda_obs: bool,
    tw_obs_scale: f64,
    bonus: f64,
    global_dim: usize,
    row_dim: usize,
    obs_dim: usize,
    n_actions: usize, // 1 + slots x levels
}

/// One episode: its fixed data (from Python) and the running state.
struct Episode {
    p: Problem,
    // whole-route tables (EVRPEnv._compute_route_tables)
    leg_len: Vec<f64>,
    leg_prefix: Vec<f64>,
    detour: Vec<f64>,     // legs x stations
    to_station: Vec<f64>, // legs x stations
    leg_start: Vec<usize>,
    e_prefix: Vec<f64>,
    e_to_station_max: Vec<f64>, // legs x stations (road network only)
    leg_load: Vec<f64>,
    latest: Vec<f64>, // latest_arrival
    xy: Vec<f64>,     // node x 2, already normalised as EVRPEnv._xy
    price_min: f64,
    price_max: f64,
    max_dist: f64,    // distance_matrix.max() + EPS
    dmax32: f32,      // distance_matrix.max() (float32, death penalty)
    payload: f64,
    taper_soc: f64,
    taper_end: f64,
    // state
    node: usize,
    battery: f64,
    time: f64,
    leg: usize,
    done: bool,
    // totals (EVRPEnv.summary)
    tot: [f64; 10],
    mask: Vec<bool>, // padded to cfg.n_actions
    buf: Vec<(usize, Leg)>,
}

// indices into Episode::tot
const T_DIST: usize = 0;
const T_DCOST: usize = 1;
const T_CCOST: usize = 2;
const T_ENERGY: usize = 3;
const T_PEN: usize = 4;
const T_TCOST: usize = 5;
const T_LATE_N: usize = 6;
const T_LATE_H: usize = 7;
const T_WAIT: usize = 8;
const T_CHARGES: usize = 9;

impl Episode {
    fn from_dict(d: &Bound<'_, PyDict>, cfg: &Cfg) -> PyResult<Episode> {
        let p = problem_from_dict(d)?;
        let l = p.seq.len();
        let m = p.m();
        let leg_start: Vec<usize> = get(d, "leg_start")?;
        let ep = Episode {
            leg_len: get_f64s(d, "leg_len")?,
            leg_prefix: get_f64s(d, "leg_prefix")?,
            detour: get_f64s(d, "detour")?,
            to_station: get_f64s(d, "to_station")?,
            leg_start,
            e_prefix: get_f64s(d, "e_prefix")?,
            e_to_station_max: get_f64s(d, "e_to_station_max")?,
            leg_load: get_f64s(d, "leg_load")?,
            latest: get_f64s(d, "latest_arrival")?,
            xy: get_f64s(d, "xy")?,
            price_min: get(d, "price_min")?,
            price_max: get(d, "price_max")?,
            max_dist: get(d, "max_dist")?,
            dmax32: get::<f64>(d, "dmax")? as f32,
            payload: get(d, "payload")?,
            taper_soc: get(d, "taper_soc")?,
            taper_end: get(d, "taper_end_rate")?,
            node: get(d, "node")?,
            battery: get(d, "battery")?,
            time: get(d, "time")?,
            leg: get(d, "leg")?,
            done: false,
            tot: [0.0; 10],
            mask: vec![false; cfg.n_actions],
            buf: Vec::with_capacity(p.n_actions()),
            p,
        };
        let bad = ep.leg_len.len() != l
            || ep.leg_prefix.len() != l + 1
            || ep.detour.len() != l * m
            || ep.to_station.len() != l * m
            || ep.leg_start.len() != l
            || ep.e_prefix.len() != l + 1
            || (ep.p.net && ep.e_to_station_max.len() != l * m)
            || ep.leg_load.len() != l
            || ep.latest.len() != l
            || ep.xy.len() != 2 * ep.p.n
            || m > cfg.slots
            || ep.p.levels.len() != cfg.levels;
        if bad {
            return Err(PyValueError::new_err("export_episode: inconsistent sizes"));
        }
        Ok(ep)
    }

    fn pnorm(&self, p: f64) -> f64 {
        (p - self.price_min) / (self.price_max - self.price_min + ENV_EPS)
    }

    fn refresh_mask(&mut self) {
        let a = self.p.n_actions();
        for x in self.mask.iter_mut() {
            *x = false;
        }
        let j = self.leg;
        let deadline = if j < self.p.seq.len() { self.latest[j] + ENV_EPS } else { 0.0 };
        let (node, b, t) = (self.node, self.battery, self.time);
        let mut buf = std::mem::take(&mut self.buf);
        self.p.mask_into(node, b, t, j, deadline, &mut buf, &mut self.mask[..a]);
        self.buf = buf;
    }

    fn station_valid(&self, s: usize, levels: usize) -> bool {
        self.mask[1 + s * levels..1 + (s + 1) * levels].iter().any(|&x| x)
    }

    /// EVRPEnv._death_penalty, in numpy's precision (the distance matrix is float32).
    fn death_penalty(&self) -> f64 {
        let remaining = (self.p.seq.len() - self.leg) as f64;
        let extra = if self.p.lam != 0.0 { remaining * self.p.lam * 24.0 } else { 0.0 };
        let per = (self.p.cap * self.price_max) as f32 + (2.0f32 * self.dmax32) * (self.p.dpc as f32);
        let v = 100.0f32 + (remaining as f32) * per;
        (v + extra as f32) as f64
    }

    /// EVRPEnv.step(action) -> (reward, terminated, dead)
    fn step(&mut self, action: usize, cfg: &Cfg) -> (f64, bool, bool) {
        let j = self.leg;
        let r = if action < self.p.n_actions() {
            self.p.simulate(self.node, self.battery, self.time, j, action)
        } else {
            None // padding slot: no such station on this map
        };
        let r = match r {
            None => {
                self.done = true;
                return (-self.death_penalty(), true, true);
            }
            Some(r) => r,
        };
        if r.station.is_some() {
            self.tot[T_CHARGES] += 1.0;
        }
        self.battery = r.battery;
        self.time = r.time;
        self.node = r.target;
        self.tot[T_DIST] += r.distance;
        self.tot[T_DCOST] += r.distance_cost;
        self.tot[T_CCOST] += r.charge_cost;
        self.tot[T_ENERGY] += r.energy;
        self.tot[T_PEN] += r.penalty;
        self.tot[T_TCOST] += r.time_cost;
        self.tot[T_WAIT] += r.time - r.arrival - r.service_hours;
        if r.late_hours > 0.0 {
            self.tot[T_LATE_N] += 1.0;
            self.tot[T_LATE_H] += r.late_hours;
        }
        // EVRPEnv.step: reward = -leg.objective (+ completion bonus at the end);
        // Leg.objective = (distance_cost + charge_cost) + penalty + time_cost
        let objective = (r.distance_cost + r.charge_cost) + r.penalty + r.time_cost;
        let mut reward = -objective;
        self.leg += 1;
        let terminated = self.leg >= self.p.seq.len();
        if terminated {
            self.done = true;
            reward += cfg.bonus;
        }
        (reward, terminated, false)
    }

    /// EVRPEnv._price_view (graph_version 2) for this map's stations: 4M + 4 values.
    fn price_view(&self) -> Vec<f32> {
        let p = &self.p;
        let m = p.m();
        let cap = p.cap;
        let j0 = self.leg;
        let n_legs = p.seq.len();
        let mut out = vec![0.0f32; 4 * m + 4];
        for s in 0..m {
            out[s] = 1.0;
            out[3 * m + s] = 1.0;
        }
        out[4 * m] = 1.0;
        out[4 * m + 1] = 1.0;
        if j0 >= n_legs {
            return out;
        }
        let rows = n_legs - j0;
        // arrival time and energy for (leg j0 + r, station s)
        let mut t_at = vec![0.0f64; rows * m];
        let mut energy = vec![0.0f64; rows * m];
        for r in 0..rows {
            let jj = j0 + r;
            for s in 0..m {
                let d = (self.leg_prefix[jj] - self.leg_prefix[j0]) + self.to_station[jj * m + s];
                if !p.net {
                    t_at[r * m + s] = self.time + d / p.speed;
                }
                energy[r * m + s] = if p.uniform {
                    d * p.cons
                } else if !p.net {
                    (self.e_prefix[jj] - self.e_prefix[j0]) + self.to_station[jj * m + s] * p.rates[jj]
                } else {
                    (self.e_prefix[jj] - self.e_prefix[j0]) + self.e_to_station_max[jj * m + s]
                };
            }
        }
        if p.net {
            // _arrival_estimates: drive the route direct from now, time-dependent
            let mut t = self.time;
            for r in 0..rows {
                let jj = j0 + r;
                let a = self.leg_start[jj];
                for s in 0..m {
                    let sg = p.stations[s];
                    let tt = if sg == a { 0.0 } else { p.interp(&p.tt, a, sg, t) };
                    t_at[r * m + s] = t + tt;
                }
                let sv = if jj + 1 < n_legs { p.service } else { 0.0 };
                t = t + p.travel_time(a, p.seq[jj], t) + sv;
            }
        } else if p.service != 0.0 {
            for r in 0..rows {
                let add = p.service * (r as f64);
                for s in 0..m {
                    t_at[r * m + s] = t_at[r * m + s] + add;
                }
            }
        }
        // prices in float32, as numpy computes them (float32 schedule, NEP 50)
        let pmin32 = self.price_min as f32;
        let span32 = (self.price_max - self.price_min + ENV_EPS) as f32;
        let mut prices = vec![0.0f32; rows * m];
        let mut ok = vec![false; rows * m];
        for i in 0..rows * m {
            let hour = (t_at[i].rem_euclid(24.0) as i64 as usize) % 24;
            let s = i % m;
            prices[i] = ((p.prices[s * 24 + hour] as f32) - pmin32) / span32;
            ok[i] = energy[i] <= self.battery + ENV_EPS;
        }
        for s in 0..m {
            // first reachable leg with the cheapest price at s
            let mut best: Option<(usize, f32)> = None;
            for r in 0..rows {
                let i = r * m + s;
                if ok[i] && best.map_or(true, |(_, v)| prices[i] < v) {
                    best = Some((r, prices[i]));
                }
            }
            if let Some((jr, v)) = best {
                out[s] = v;
                out[m + s] = squash(jr as f64, 10.0) as f32;
                out[2 * m + s] = (self.detour[(j0 + jr) * m + s].max(0.0) / self.max_dist) as f32;
            }
        }
        if rows > 1 {
            for s in 0..m {
                let mut mn = f32::INFINITY;
                for r in 1..rows {
                    mn = mn.min(prices[r * m + s]);
                }
                out[3 * m + s] = mn;
            }
            // row-major first minimum, as np.argmin on the flattened array
            let mut rl: Option<(usize, f32)> = None;
            let mut lat: Option<(usize, f32)> = None;
            for i in m..rows * m {
                let v = prices[i];
                if ok[i] && rl.map_or(true, |(_, b)| v < b) {
                    rl = Some((i, v));
                }
                if lat.map_or(true, |(_, b)| v < b) {
                    lat = Some((i, v));
                }
            }
            if let Some((i, v)) = rl {
                out[4 * m] = v;
                out[4 * m + 2] = ((self.battery - energy[i]) / cap) as f32;
            }
            let (i, v) = lat.unwrap();
            let (r, s) = (i / m, i % m);
            out[4 * m + 1] = v;
            out[4 * m + 3] = (self.p.e_station_to_end[(j0 + r) * m + s] / cap).min(1.0) as f32;
        }
        out
    }

    /// EVRPEnv._get_obs with station_encoder=True, written into `out` (obs_dim).
    fn obs(&self, cfg: &Cfg, out: &mut [f32]) {
        let p = &self.p;
        let m = p.m();
        let (k, h) = (cfg.k, cfg.h);
        let cap = p.cap;
        let max_dist = self.max_dist;
        let seq = &p.seq;
        let n_legs = seq.len();
        let j = self.leg;
        let has_next = j < n_legs;
        let next_idx = if has_next { seq[j] } else { self.node };
        let node = self.node;

        let battery_soc = self.battery / cap;
        let progress = j as f64 / n_legs as f64;
        let dist_to_next = p.d(node, next_idx);
        let time_norm = self.time.rem_euclid(24.0) / 24.0;
        // Python's sum() of floats (CPython >= 3.12: Neumaier compensated sum)
        let rem_energy = {
            let (mut f, mut c) = (0.0f64, 0.0f64);
            let mut a = node;
            for (i, &b) in seq[j.min(n_legs)..].iter().enumerate() {
                let x = p.leg_energy_max(a, b, j + i);
                let t = f + x;
                if f.abs() >= x.abs() {
                    c += (f - t) + x;
                } else {
                    c += (x - t) + f;
                }
                f = t;
                a = b;
            }
            if c != 0.0 && c.is_finite() { f + c } else { f }
        };
        let shortfall = (rem_energy - self.battery).max(0.0);
        let following = if j + 1 < n_legs { p.d(next_idx, seq[j + 1]) } else { 0.0 };
        let legs_left = (n_legs - j) as f64;
        let (mut tw_active, mut tw_slack, mut tw_wait) = (0.0, 1.0, 0.0);
        if has_next {
            tw_active = if p.tw_l[j..].iter().any(|l| l.is_finite()) { 1.0 } else { 0.0 };
            let t_direct = self.time + p.travel_time(node, next_idx, self.time);
            let la = self.latest[j];
            if la.is_finite() {
                tw_slack = 0.5 + 0.5 * ((la - t_direct) / cfg.tw_obs_scale).tanh();
            }
            tw_wait = squash(p.tw_e[j] - t_direct, cfg.tw_obs_scale / 2.0);
        }

        for x in out.iter_mut() {
            *x = 0.0;
        }
        let mut g = 0usize;
        let mut put = |out: &mut [f32], v: f64| {
            out[g] = v as f32;
            g += 1;
        };
        for v in [battery_soc, progress, dist_to_next / max_dist, time_norm,
                  squash(rem_energy, 2.0 * cap), squash(shortfall, cap), following / max_dist,
                  squash(legs_left, 10.0), tw_active, tw_slack, tw_wait] {
            put(out, v);
        }
        put(out, self.xy[2 * node]);
        put(out, self.xy[2 * node + 1]);
        for hh in 0..h {
            let jj = j + 1 + hh;
            if jj < n_legs {
                put(out, self.leg_len[jj] / max_dist);
                let mut mn = f64::INFINITY;
                for s in 0..m {
                    mn = mn.min(self.detour[jj * m + s]);
                }
                put(out, mn.max(0.0) / max_dist);
            } else {
                put(out, 0.0);
                put(out, 0.0);
            }
        }
        let pv = self.price_view();
        for v in &pv[4 * m..4 * m + 4] {
            out[g] = *v;
            g += 1;
        }
        // physics inputs (EVRPEnv._physics_features)
        let mut phys_row = vec![0.0f32; m];
        if cfg.physics {
            let n_cust = n_legs as i64 - 1;
            let load = if has_next { self.leg_load[j] / self.payload } else { 0.0 };
            let extra = if has_next { p.rates[j] / p.cons - 1.0 } else { 0.0 };
            let full_h = p.charge_time((cap - self.battery).max(0.0), self.battery);
            let rest = (n_cust - j as i64).max(0) as f64;
            for v in [load, extra.max(0.0).min(1.0),
                      if p.taper { self.taper_soc } else { 1.0 },
                      if p.taper { self.taper_end } else { 1.0 },
                      squash(full_h, 1.0), squash(p.service, 0.25),
                      squash(p.service * rest, 4.0)] {
                out[g] = v as f32;
                g += 1;
            }
            if has_next {
                for s in 0..m {
                    let b = self.battery - p.leg_energy_at(node, p.stations[s], j, self.time);
                    let add = p.charge_target(s, 0, j) - b;
                    if b >= 0.0 && add > 0.0 {
                        phys_row[s] = squash(p.charge_time(add, b), 0.5) as f32;
                    }
                }
            }
        }
        if cfg.lambda_obs {
            out[g] = squash(p.lam, 10.0) as f32;
            g += 1;
        }
        debug_assert_eq!(g, cfg.global_dim);

        // one row per station slot (padding rows stay zero, present flag 0)
        for s in 0..m {
            let sg = p.stations[s];
            let row = &mut out[cfg.global_dim + s * cfg.row_dim..cfg.global_dim + (s + 1) * cfg.row_dim];
            let mut c = 0usize;
            let mut w = |v: f32| {
                row[c] = v;
                c += 1;
            };
            w(self.pnorm(p.price_at(s, self.time)) as f32);
            w(self.pnorm(p.price_at(s, self.time + p.travel_time(node, sg, self.time))) as f32);
            for kk in 0..k {
                w(self.pnorm(p.price_at(s, (self.time + kk as f64) + 1.0)) as f32);
            }
            let (mut det, mut minc) = (0.0f64, 0.0f64);
            if has_next {
                let d_to_s = p.d(node, sg);
                det = (d_to_s + p.d(sg, next_idx) - dist_to_next) / max_dist;
                let b_at_s = self.battery - p.leg_energy_at(node, sg, j, self.time);
                minc = (p.charge_target(s, 0, j) - b_at_s) / cap;
            }
            w(det as f32);
            w(minc as f32);
            w(if has_next && self.station_valid(s, cfg.levels) { 1.0 } else { 0.0 });
            w(self.xy[2 * sg] as f32);
            w(self.xy[2 * sg + 1] as f32);
            w(pv[s]);
            w(pv[m + s]);
            w(pv[2 * m + s]);
            w(pv[3 * m + s]);
            if cfg.physics {
                w(phys_row[s]);
            }
            w(1.0);
            debug_assert_eq!(c, cfg.row_dim);
        }
        for x in out.iter_mut() {
            *x = x.clamp(0.0, 1.0);
        }
    }

    fn totals(&self) -> Vec<f64> {
        let mut v = self.tot.to_vec();
        v.push(self.battery);
        v.push(self.time);
        v
    }
}

/// N training environments stepped in one call.
#[pyclass]
pub struct BatchEnv {
    cfg: Cfg,
    eps: Vec<Option<Episode>>,
}

impl BatchEnv {
    fn ep(&self, i: usize) -> PyResult<&Episode> {
        self.eps.get(i).and_then(|e| e.as_ref()).ok_or_else(|| PyIndexError::new_err("no episode loaded"))
    }
}

#[pymethods]
impl BatchEnv {
    /// BatchEnv(n_envs, cfg): cfg keys price_lookahead, route_horizon,
    /// max_stations, n_levels, physics_obs, lambda_obs, tw_obs_scale,
    /// completion_bonus (the EVRPEnv settings).
    #[new]
    fn new(n_envs: usize, cfg: &Bound<'_, PyDict>) -> PyResult<Self> {
        let k: usize = get(cfg, "price_lookahead")?;
        let h: usize = get(cfg, "route_horizon")?;
        let slots: usize = get(cfg, "max_stations")?;
        let levels: usize = get(cfg, "n_levels")?;
        let physics: bool = get(cfg, "physics_obs")?;
        let lambda_obs: bool = get(cfg, "lambda_obs")?;
        let global_dim = 11 + 2 + 2 * h + 4 + if physics { PHYSICS_GLOBAL } else { 0 } + usize::from(lambda_obs);
        let row_dim = 11 + k + 1 + usize::from(physics);
        let c = Cfg {
            k, h, slots, levels, physics, lambda_obs,
            tw_obs_scale: get(cfg, "tw_obs_scale")?,
            bonus: get(cfg, "completion_bonus")?,
            global_dim, row_dim,
            obs_dim: global_dim + slots * row_dim,
            n_actions: 1 + slots * levels,
        };
        Ok(BatchEnv { cfg: c, eps: (0..n_envs).map(|_| None).collect() })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.cfg.obs_dim
    }

    #[getter]
    fn n_actions(&self) -> usize {
        self.cfg.n_actions
    }

    /// Start episode `i` from EVRPEnv.export_episode() (state right after reset).
    fn load(&mut self, i: usize, episode: &Bound<'_, PyDict>) -> PyResult<()> {
        if i >= self.eps.len() {
            return Err(PyIndexError::new_err("env index out of range"));
        }
        let mut ep = Episode::from_dict(episode, &self.cfg)?;
        ep.refresh_mask();
        self.eps[i] = Some(ep);
        Ok(())
    }

    /// Observation of env i (float32 bytes, obs_dim values).
    fn obs<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyBytes>> {
        let ep = self.ep(i)?;
        let mut o = vec![0.0f32; self.cfg.obs_dim];
        ep.obs(&self.cfg, &mut o);
        Ok(f32_bytes(py, &o))
    }

    /// Action masks of every env (bool bytes, n_envs x n_actions).
    fn masks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut out = Vec::with_capacity(self.eps.len() * self.cfg.n_actions);
        for i in 0..self.eps.len() {
            out.extend(self.ep(i)?.mask.iter().map(|&b| b as u8));
        }
        Ok(PyBytes::new(py, &out))
    }

    /// Totals of env i: distance, distance cost, charge cost, energy, penalty,
    /// time cost, late stops, late hours, wait hours, charges, battery, time.
    fn totals(&self, i: usize) -> PyResult<Vec<f64>> {
        Ok(self.ep(i)?.totals())
    }

    /// Step every env with its action. Returns (obs float32 bytes n x obs_dim,
    /// rewards, terminated, dead). Finished envs keep their final state until
    /// `load` starts the next episode.
    fn step<'py>(&mut self, py: Python<'py>, actions: Vec<usize>)
        -> PyResult<(Bound<'py, PyBytes>, Vec<f64>, Vec<bool>, Vec<bool>)> {
        let n = self.eps.len();
        if actions.len() != n {
            return Err(PyValueError::new_err("one action per env"));
        }
        let cfg = self.cfg.clone();
        let dim = cfg.obs_dim;
        let mut obs = vec![0.0f32; n * dim];
        let mut rewards = vec![0.0; n];
        let mut done = vec![false; n];
        let mut dead = vec![false; n];
        for (i, slot) in self.eps.iter_mut().enumerate() {
            let ep = slot.as_mut().ok_or_else(|| PyIndexError::new_err("no episode loaded"))?;
            if ep.done {
                return Err(PyValueError::new_err(format!("env {i}: episode is done, load the next one")));
            }
            let (r, d, x) = ep.step(actions[i], &cfg);
            ep.refresh_mask();
            ep.obs(&cfg, &mut obs[i * dim..(i + 1) * dim]);
            rewards[i] = r;
            done[i] = d;
            dead[i] = x;
        }
        Ok((f32_bytes(py, &obs), rewards, done, dead))
    }
}

fn f32_bytes<'py>(py: Python<'py>, v: &[f32]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_ne_bytes());
    }
    PyBytes::new(py, &out)
}
