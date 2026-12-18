//! Exact changepoints in the mean of a Gaussian series, by penalised likelihood.
//!
//! The series is scaled by a noise estimate σ̂ = MAD(diff y) / (√2 · 0.6745) (a floor, a fraction of the range, keeps
//! smooth simulated curves from being cut into many small steps). The cost of a segment is its residual sum of squares
//! in σ̂ units; the optimum over all segmentations minimises Σ cost + β · (changepoints) (+ log(length) per segment for
//! MBIC, as R's changepoint package defines it: β = 3 ln n). BIC: β = 2 ln n, no length term.
//!
//! Three solvers of the same problem: `op` (optimal partitioning, every candidate, O(n²), the reference), `pelt`
//! (inequality pruning) and `dust` (functional pruning in its 1-D closed form: a candidate is dropped when the interval
//! of means where it could still win lies inside the interval where an older or newer candidate beats it). All three
//! return the same optimum; the pruning only changes the time.

/// The penalty of a changepoint: β per changepoint, and for MBIC a length term per segment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Penalty {
    /// Modified BIC, as R's changepoint package defines it: β = 3 ln n, plus ln(length) per segment.
    Mbic,
    /// BIC: β = 2 ln n, no length term.
    Bic,
}

/// Prefix sums of a series and of its squares, so the cost of any segment is O(1).
pub struct Prefix {
    s1: Vec<f64>,
    s2: Vec<f64>,
}

impl Prefix {
    /// The prefix sums of `y` (n + 1 entries each, starting at 0).
    pub fn new(y: &[f64]) -> Self {
        let mut s1 = Vec::with_capacity(y.len() + 1);
        let mut s2 = Vec::with_capacity(y.len() + 1);
        let (mut a, mut b) = (0.0, 0.0);
        s1.push(0.0);
        s2.push(0.0);
        for &v in y {
            a += v;
            b += v * v;
            s1.push(a);
            s2.push(b);
        }
        Prefix { s1, s2 }
    }
    /// Residual sum of squares of points s+1..t (1-based) and their mean.
    #[inline(always)]
    fn cost(&self, s: usize, t: usize) -> (f64, f64) {
        let n = (t - s) as f64;
        let a = self.s1[t] - self.s1[s];
        let m = a / n;
        ((self.s2[t] - self.s2[s] - a * m).max(0.0), m)
    }
}

/// The optimum a solver found, and how much work its pruning left.
pub struct Result {
    /// First index (0-based) of each new segment.
    pub changepoints: Vec<usize>,
    /// Optimal penalised cost.
    pub cost: f64,
    /// Candidates kept, summed over t (pruning work).
    pub kept: u64,
}

fn beta(pen: Penalty, n: usize) -> f64 {
    let ln = (n.max(2) as f64).ln();
    match pen {
        Penalty::Mbic => 3.0 * ln,
        Penalty::Bic => 2.0 * ln,
    }
}

#[inline(always)]
fn seg(pen: Penalty, len: usize) -> f64 {
    match pen {
        Penalty::Mbic => (len as f64).ln(),
        Penalty::Bic => 0.0,
    }
}

fn backtrack(last: &[usize], n: usize) -> Vec<usize> {
    let mut cps = Vec::new();
    let mut t = n;
    while t > 0 {
        let s = last[t];
        if s > 0 {
            cps.push(s);
        }
        t = s;
    }
    cps.reverse();
    cps
}

/// Optimal partitioning: every candidate at every step.
pub fn op(y: &[f64], pen: Penalty, minseg: usize) -> Result {
    let n = y.len();
    let p = Prefix::new(y);
    let b = beta(pen, n);
    let mut f = vec![f64::INFINITY; n + 1];
    let mut last = vec![0usize; n + 1];
    f[0] = -b;
    let mut kept = 0u64;
    for t in minseg..=n {
        let (mut best, mut arg) = (f64::INFINITY, 0);
        for s in 0..=(t - minseg) {
            if s != 0 && s < minseg {
                continue;
            }
            kept += 1;
            let v = f[s] + b + p.cost(s, t).0 + seg(pen, t - s);
            if v < best {
                best = v;
                arg = s;
            }
        }
        f[t] = best;
        last[t] = arg;
    }
    Result { changepoints: backtrack(&last, n), cost: f[n], kept }
}

/// PELT: drop s when F(s) + C(s, t) + K > F(t); K = 0 for BIC, −ln n for MBIC (the length terms break additivity by at
/// most ln n).
pub fn pelt(y: &[f64], pen: Penalty, minseg: usize) -> Result {
    let n = y.len();
    let p = Prefix::new(y);
    let b = beta(pen, n);
    let k = match pen {
        Penalty::Mbic => -(n.max(2) as f64).ln(),
        Penalty::Bic => 0.0,
    };
    let mut f = vec![f64::INFINITY; n + 1];
    let mut last = vec![0usize; n + 1];
    f[0] = -b;
    let mut cand: Vec<usize> = vec![0];
    let mut kept = 0u64;
    for t in minseg..=n {
        let (mut best, mut arg) = (f64::INFINITY, 0);
        for &s in &cand {
            if t - s < minseg {
                continue;
            }
            let v = f[s] + b + p.cost(s, t).0 + seg(pen, t - s);
            if v < best {
                best = v;
                arg = s;
            }
        }
        f[t] = best;
        last[t] = arg;
        kept += cand.len() as u64;
        cand.retain(|&s| t - s < minseg || f[s] + p.cost(s, t).0 + seg(pen, t - s) + k <= f[t]);
        if t + minseg <= n && t >= minseg {
            cand.push(t);
        }
    }
    Result { changepoints: backtrack(&last, n), cost: f[n], kept }
}

/// DUST, 1-D Gaussian (minimum segment length 1). Candidate s at time t: the means θ where it can still beat a new
/// segment form the interval I_s = {n_s (θ − m_s)² ≤ F(t) − F(s) − V_s}; empty → dropped (the PELT rule). Against the
/// nearest older kept candidate r, s loses wherever Σ_{r<i≤s}(y_i − θ)² < F(s) − F(r) − c (c = ln((t−r)/(t−s)) for
/// MBIC, whose length terms only move this gap against s later): an interval J; I_s ⊂ J → dropped. Against the next
/// newer candidate r, s loses wherever Σ_{s<i≤r}(y_i − θ)² > F(r) − F(s) (for MBIC the length terms favour r less and
/// less, never below this): outside an interval; I_s outside it → dropped.
pub fn dust(y: &[f64], pen: Penalty) -> Result {
    let n = y.len();
    let p = Prefix::new(y);
    let b = beta(pen, n);
    let mut f = vec![f64::INFINITY; n + 1];
    let mut last = vec![0usize; n + 1];
    f[0] = -b;
    let mut cand: Vec<usize> = vec![0];
    let mut next: Vec<usize> = Vec::new();
    let mut kept = 0u64;
    for t in 1..=n {
        let (mut best, mut arg) = (f64::INFINITY, 0);
        for &s in &cand {
            let v = f[s] + b + p.cost(s, t).0 + seg(pen, t - s);
            if v < best {
                best = v;
                arg = s;
            }
        }
        f[t] = best;
        last[t] = arg;
        kept += cand.len() as u64;
        next.clear();
        let m = cand.len();
        for i in 0..m {
            let s = cand[i];
            let (v_s, m_s) = p.cost(s, t);
            let ns = (t - s) as f64;
            let r2 = (f[t] - f[s] - v_s) / ns;
            if r2 < 0.0 {
                continue;
            }
            let rad = r2.sqrt();
            if let Some(&r) = next.last() {
                let c = match pen {
                    Penalty::Mbic => (((t - r) as f64) / ((t - s) as f64)).ln(),
                    Penalty::Bic => 0.0,
                };
                let (v_rs, m_rs) = p.cost(r, s);
                let nrs = (s - r) as f64;
                let q = (f[s] - f[r] - c - v_rs) / nrs;
                if q > 0.0 && (m_s - m_rs).abs() + rad < q.sqrt() {
                    continue;
                }
            }
            if i + 1 < m {
                let r = cand[i + 1];
                let (v_sr, m_sr) = p.cost(s, r);
                let nsr = (r - s) as f64;
                let q = (f[r] - f[s] - v_sr) / nsr;
                let w = q.max(0.0).sqrt();
                if (m_s - m_sr).abs() - rad > w {
                    continue;
                }
            }
            next.push(s);
        }
        next.push(t);
        std::mem::swap(&mut cand, &mut next);
    }
    Result { changepoints: backtrack(&last, n), cost: f[n], kept }
}

/// σ̂ = MAD(diff y) / (√2 · 0.6745).
pub fn noise_sd(y: &[f64]) -> f64 {
    if y.len() < 3 {
        return 0.0;
    }
    let mut d: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
    let med = median(&mut d);
    let mut a: Vec<f64> = d.iter().map(|v| (v - med).abs()).collect();
    median(&mut a) / (std::f64::consts::SQRT_2 * 0.674_489_750_196_081_7)
}

fn median(v: &mut [f64]) -> f64 {
    let n = v.len();
    let k = n / 2;
    v.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap());
    let hi = v[k];
    if n % 2 == 1 {
        hi
    } else {
        let lo = v[..k].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

/// One change of level: `at` the first index after it (for a ramp, the first index past the half-way level),
/// `from`..`to` the indices it spans (`from` = `to` = `at` for a single step).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Change {
    /// The first index after the change.
    pub at: usize,
    /// The first index the change spans.
    pub from: usize,
    /// The last index the change spans.
    pub to: usize,
}

/// A gradual change is fitted by a mean-change model as a staircase of steps in one direction. Two consecutive steps
/// are one ramp when they go the same way and the segment between them still moves that way by at least half the
/// smaller step (least-squares rise over the segment; a one-point segment counts as moving). A plateau between two
/// real steps does not move, so they stay apart.
pub fn merge_ramps(z: &[f64], cps: &[usize]) -> Vec<Change> {
    let n = z.len();
    if cps.is_empty() {
        return Vec::new();
    }
    let mut b = Vec::with_capacity(cps.len() + 2);
    b.push(0);
    b.extend_from_slice(cps);
    b.push(n);
    let mean = |a: usize, e: usize| z[a..e].iter().sum::<f64>() / (e - a) as f64;
    let m: Vec<f64> = b.windows(2).map(|w| mean(w[0], w[1])).collect();
    let rise = |a: usize, e: usize| -> Option<f64> {
        let len = e - a;
        if len < 2 {
            return None;
        }
        let xm = (len as f64 - 1.0) / 2.0;
        let ym = mean(a, e);
        let (mut sxy, mut sxx) = (0.0, 0.0);
        for (i, v) in z[a..e].iter().enumerate() {
            let dx = i as f64 - xm;
            sxy += dx * (v - ym);
            sxx += dx * dx;
        }
        Some(sxy / sxx * (len as f64 - 1.0))
    };
    let mut out = Vec::new();
    let mut j = 0;
    while j < cps.len() {
        let mut k = j; // the run of steps j..=k is one change
        while k + 1 < cps.len() {
            let (s1, s2) = (m[k + 1] - m[k], m[k + 2] - m[k + 1]);
            if s1.signum() != s2.signum() {
                break;
            }
            let moving = match rise(b[k + 1], b[k + 2]) {
                None => true,
                Some(r) => r * s1.signum() >= 0.5 * s1.abs().min(s2.abs()),
            };
            if !moving {
                break;
            }
            k += 1;
        }
        let (from, to) = (cps[j], cps[k]);
        let at = if j == k {
            from
        } else {
            let (lo, hi) = (m[j], m[k + 1]);
            let half = 0.5 * (lo + hi);
            let up = hi > lo;
            (from..=to).find(|&i| if up { z[i] >= half } else { z[i] <= half }).unwrap_or(from)
        };
        out.push(Change { at, from, to });
        j = k + 1;
    }
    out
}

/// The detector as the Explorer runs it: centre, scale by max(σ̂, floor · range), DUST, then ramps merged.
pub fn detect(y: &[f64], pen: Penalty, floor: f64) -> Vec<Change> {
    let n = y.len();
    if n < 3 || y.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let (lo, hi) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let sd = noise_sd(y).max(floor * (hi - lo));
    if !(sd > 0.0) {
        return Vec::new();
    }
    let mean = y.iter().sum::<f64>() / n as f64;
    let z: Vec<f64> = y.iter().map(|v| (v - mean) / sd).collect();
    merge_ramps(&z, &dust(&z, pen).changepoints)
}

// ------------------------------------------------------------------------------------------- WASM interface (C ABI)

/// Buffer for the caller to fill: `len` f64 values. Free with `cp_free`.
#[unsafe(no_mangle)]
pub extern "C" fn cp_alloc(len: usize) -> *mut f64 {
    let mut v = vec![0.0f64; len.max(1)];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// Free a buffer from `cp_alloc`.
///
/// # Safety
/// `p` and `len` must come from `cp_alloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cp_free(p: *mut f64, len: usize) {
    unsafe { drop(Vec::from_raw_parts(p, len.max(1), len.max(1))) };
}

/// Detect the changes of `y[0..n]`; writes `at, from, to` (as f64) of each into `out` (room for 3·n values) and
/// returns their number. `pen`: 0 = MBIC, 1 = BIC. `floor`: noise floor as a fraction of the range.
///
/// # Safety
/// `y` must point to `n` f64 values and `out` to 3·n (both from `cp_alloc`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cp_detect(y: *const f64, n: usize, pen: u32, floor: f64, out: *mut f64) -> usize {
    let ys = unsafe { std::slice::from_raw_parts(y, n) };
    let res = detect(ys, if pen == 1 { Penalty::Bic } else { Penalty::Mbic }, floor);
    let o = unsafe { std::slice::from_raw_parts_mut(out, 3 * n) };
    for (i, c) in res.iter().enumerate() {
        o[3 * i] = c.at as f64;
        o[3 * i + 1] = c.from as f64;
        o[3 * i + 2] = c.to as f64;
    }
    res.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn normal(seed: &mut u64) -> f64 {
        let (u, v) = (lcg(seed).max(1e-300), lcg(seed));
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }

    #[test]
    fn ramps_merge_plateaus_do_not() {
        // a logistic rise sampled densely: one change at its half-way point
        let y: Vec<f64> = (0..400).map(|i| 2.0 / (1.0 + (-((i as f64) - 200.0) / 12.0).exp())).collect();
        let c = detect(&y, Penalty::Mbic, 0.1);
        assert_eq!(c.len(), 1, "{c:?}");
        assert!((c[0].at as i64 - 200).abs() <= 2 && c[0].from < 200 && c[0].to > 200, "{c:?}");
        // two sharp steps up with a long plateau between: two changes
        let y: Vec<f64> = (0..300).map(|i| if i < 100 { 0.0 } else if i < 200 { 1.0 } else { 2.0 }).collect();
        let c = detect(&y, Penalty::Mbic, 0.1);
        assert_eq!(c.iter().map(|x| x.at).collect::<Vec<_>>(), vec![100, 200], "{c:?}");
        // up then down: two changes
        let y: Vec<f64> = (0..300).map(|i| if (100..200).contains(&i) { 1.0 } else { 0.0 }).collect();
        assert_eq!(detect(&y, Penalty::Mbic, 0.1).len(), 2);
    }

    #[test]
    fn solvers_agree() {
        let mut seed = 7u64;
        for case in 0..2000 {
            let n = 3 + (case % 80) * 5;
            let k = case % 7;
            let mut y = Vec::with_capacity(n);
            let mut level = 0.0;
            for i in 0..n {
                if k > 0 && i % (n / (k + 1)).max(1) == 0 {
                    level = (1 + case % 4) as f64 * normal(&mut seed);
                }
                y.push(level + normal(&mut seed));
            }
            if case % 5 == 0 {
                for v in y.iter_mut() {
                    *v = (*v * 2.0).round(); // ties
                }
            }
            for pen in [Penalty::Mbic, Penalty::Bic] {
                let a = op(&y, pen, 1);
                let b = pelt(&y, pen, 1);
                let c = dust(&y, pen);
                assert!((a.cost - b.cost).abs() < 1e-7 * (1.0 + a.cost.abs()), "pelt cost {case} {pen:?}");
                assert!((a.cost - c.cost).abs() < 1e-7 * (1.0 + a.cost.abs()), "dust cost {case} {pen:?}");
                assert_eq!(a.changepoints, b.changepoints, "pelt cps {case} {pen:?}");
                assert_eq!(a.changepoints, c.changepoints, "dust cps {case} {pen:?}");
            }
        }
    }
}
