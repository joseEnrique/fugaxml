//! Special functions, distribution quantiles and two-sample statistics.
//!
//! Used by [`crate::optwin::Optwin`] (Student-t and F quantiles) and by the
//! data-drift detectors of the Python layer (two-sample tests and
//! distances between a reference sample and a window).
//!
//! The two-sample tests reproduce what SciPy returns (statistic and
//! p-value), because that is what CapyMOA's data-drift detectors report:
//! `ks_2samp`, `cramervonmises_2samp`, `anderson_ksamp(variant="midrank")`,
//! `chi2_contingency`, `wasserstein_distance` and `energy_distance`. They
//! follow the formulas of SciPy's (BSD-3) Python implementation; the exact
//! Kolmogorov-Smirnov probabilities are computed with a normalised lattice
//! path recurrence (Hodges 1958) instead of SciPy's compiled routine.

use crate::error::{Error, Result};

const EPS: f64 = 1e-16;
const TINY: f64 = 1e-300;

/// `ln Γ(x)`.
#[inline]
pub fn ln_gamma(x: f64) -> f64 {
    libm::lgamma(x)
}

/// `ln B(a, b)`.
#[inline]
pub fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

/// Continued fraction of the incomplete beta function (modified Lentz).
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..100_000 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularised incomplete beta function `I_x(a, b)`; NaN for invalid
/// arguments (`a <= 0`, `b <= 0` or NaN).
pub fn beta_inc(a: f64, b: f64, x: f64) -> f64 {
    if !(a > 0.0 && b > 0.0) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front = (a * x.ln() + b * (-x).ln_1p() - ln_beta(a, b)).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_cf(a, b, x) / a
    } else {
        1.0 - front * beta_cf(b, a, 1.0 - x) / b
    }
}

/// Solves `I_x(a, b) = p` for `x` in `[0, upper]` (safeguarded Newton).
fn beta_inc_solve(a: f64, b: f64, p: f64, upper: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, upper);
    let lnb = ln_beta(a, b);
    let mut x = 0.5 * upper;
    for _ in 0..300 {
        let f = beta_inc(a, b, x) - p;
        if f > 0.0 {
            hi = x;
        } else {
            lo = x;
        }
        let pdf = ((a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - lnb).exp();
        let mut next = if pdf > 0.0 && pdf.is_finite() { x - f / pdf } else { f64::NAN };
        if !(next > lo && next < hi) {
            // Geometric bisection while the bracket spans orders of magnitude.
            next = if lo > 0.0 && hi / lo > 4.0 { (lo * hi).sqrt() } else { 0.5 * (lo + hi) };
        }
        if (next - x).abs() <= 2e-16 * x || next == lo || next == hi {
            return next;
        }
        x = next;
    }
    x
}

/// Inverse of the regularised incomplete beta function: returns
/// `(x, 1 - x)` with `I_x(a, b) = p`, both to full relative precision.
pub fn beta_inc_inv(a: f64, b: f64, p: f64) -> (f64, f64) {
    if !(a > 0.0 && b > 0.0) || !(0.0..=1.0).contains(&p) {
        return (f64::NAN, f64::NAN);
    }
    if p == 0.0 {
        return (0.0, 1.0);
    }
    if p == 1.0 {
        return (1.0, 0.0);
    }
    if beta_inc(a, b, 0.5) >= p {
        let x = beta_inc_solve(a, b, p, 0.5);
        (x, 1.0 - x)
    } else {
        let y = beta_inc_solve(b, a, 1.0 - p, 0.5);
        (1.0 - y, y)
    }
}

/// Quantile of the F distribution with `d1`, `d2` degrees of freedom (not
/// necessarily integers); NaN if a parameter is not positive.
pub fn f_ppf(q: f64, d1: f64, d2: f64) -> f64 {
    let (x, y) = beta_inc_inv(0.5 * d1, 0.5 * d2, q);
    d2 * x / (d1 * y)
}

/// Upper tail of Student's t with `df` degrees of freedom, `t >= 0`.
fn t_sf(t: f64, df: f64) -> f64 {
    0.5 * beta_inc(0.5 * df, 0.5, df / (df + t * t))
}

/// Quantile of Student's t distribution with `df` degrees of freedom (not
/// necessarily an integer); NaN if `df` is not positive.
pub fn t_ppf(q: f64, df: f64) -> f64 {
    if !(df > 0.0) || !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }
    if q == 0.5 {
        return 0.0;
    }
    if q < 0.5 {
        return -t_ppf(1.0 - q, df);
    }
    if q == 1.0 {
        return f64::INFINITY;
    }
    let tail = 1.0 - q;
    // Start from the incomplete beta inverse, polish with Newton on the tail.
    let (x, y) = beta_inc_inv(0.5 * df, 0.5, 2.0 * tail);
    let mut t = (df * y / x).sqrt();
    let ln_c = ln_gamma(0.5 * (df + 1.0)) - ln_gamma(0.5 * df) - 0.5 * (df * std::f64::consts::PI).ln();
    for _ in 0..8 {
        let pdf = (ln_c - 0.5 * (df + 1.0) * (t * t / df).ln_1p()).exp();
        let step = (t_sf(t, df) - tail) / pdf;
        if !step.is_finite() {
            break;
        }
        t += step;
        if step.abs() <= 4e-16 * t.abs() {
            break;
        }
    }
    t
}

/// Regularised upper incomplete gamma function `Q(a, x)`.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if !(a > 0.0) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    let ln_front = a * x.ln() - x - ln_gamma(a);
    if x < a + 1.0 {
        // Series for P(a, x).
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut n = a;
        for _ in 0..100_000 {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term.abs() < sum.abs() * EPS {
                break;
            }
        }
        1.0 - sum * ln_front.exp()
    } else {
        // Continued fraction for Q(a, x) (modified Lentz).
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..100_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < EPS {
                break;
            }
        }
        ln_front.exp() * h
    }
}

/// `exp(x) * K_nu(x)` (modified Bessel function of the second kind) for
/// `x > 0`, by the trapezoid rule on
/// `K_nu(x) = ∫ exp(-x cosh t) cosh(nu t) dt`.
pub fn bessel_k_scaled(nu: f64, x: f64) -> f64 {
    const H: f64 = 0.0625;
    let mut sum = 0.5;
    let mut t = 0.0;
    loop {
        t += H;
        let e = x * (t.cosh() - 1.0);
        if e > 745.0 {
            break;
        }
        sum += (-e).exp() * (nu * t).cosh();
    }
    sum * H
}

fn sorted(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s
}

fn check_samples(x: &[f64], y: &[f64], min: usize) -> Result<()> {
    if x.len() < min || y.len() < min {
        return Err(Error::InvalidConfig(format!("both samples need at least {min} observation(s)")));
    }
    if x.iter().chain(y).any(|v| v.is_nan()) {
        return Err(Error::InvalidConfig("samples must not contain NaN".into()));
    }
    Ok(())
}

/// Alternative hypothesis of [`ks_2samp`] (SciPy's naming).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alternative {
    /// The two distributions differ; the statistic is the largest absolute difference of
    /// the empirical CDFs.
    TwoSided,
    /// The CDF of `x` lies below that of `y`; the statistic is the largest `F_y - F_x`.
    Less,
    /// The CDF of `x` lies above that of `y`; the statistic is the largest `F_x - F_y`.
    Greater,
}

/// How [`ks_2samp`] computes its p-value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KsMethod {
    /// Exact up to 10 000 observations per sample, asymptotic beyond.
    Auto,
    /// Always the exact distribution of the statistic.
    Exact,
    /// Always the asymptotic formula (not implemented for the two-sided alternative).
    Asymptotic,
}

/// Probability that a uniformly random lattice path from `(0, 0)` to
/// `(m, n)` leaves the band `|n x - m y| < bound` (`two_sided`) or reaches
/// `n x - m y >= bound`.
///
/// The path is followed as a Markov chain (from `(x, y)` it moves in `x`
/// with probability `(m - x) / (m + n - x - y)`); the probability of the
/// paths that are still inside is carried column by column and whatever
/// steps outside is added up, so that small probabilities keep their
/// relative precision.
fn ks_path_prob(m: usize, n: usize, bound: u64, two_sided: bool) -> f64 {
    let (m64, n64) = (m as i128, n as i128);
    let bound = bound as i128;
    let inside = |x: usize, y: usize| {
        let v = n64 * x as i128 - m64 * y as i128;
        v < bound && (!two_sided || v > -bound)
    };
    // Rows of column x that are inside: lo(x)..=hi(x).
    let range = |x: usize| -> (usize, usize) {
        let low = n64 * x as i128 - bound;
        let lo = if low < 0 { 0 } else { (low / m64 + 1) as usize };
        let hi = if two_sided { (((n64 * x as i128 + bound - 1) / m64) as usize).min(n) } else { n };
        (lo, hi)
    };
    let mut cur = vec![0.0f64; n + 2];
    let mut next = vec![0.0f64; n + 2];
    let mut outside = 0.0;
    cur[0] = 1.0;
    for x in 0..=m {
        let (lo, hi) = range(x);
        for y in lo..=hi.min(n) {
            let mass = cur[y];
            if mass == 0.0 {
                continue;
            }
            let left = (m - x + n - y) as f64;
            if left == 0.0 {
                break;
            }
            if y < n {
                let up = mass * (n - y) as f64 / left;
                if inside(x, y + 1) {
                    cur[y + 1] += up;
                } else {
                    outside += up;
                }
            }
            if x < m {
                let right = mass * (m - x) as f64 / left;
                if inside(x + 1, y) {
                    next[y] += right;
                } else {
                    outside += right;
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
        next.iter_mut().for_each(|v| *v = 0.0);
    }
    outside.clamp(0.0, 1.0)
}

/// Proportion of the lattice paths from `(0, 0)` to `(n, n)` that touch
/// one of the lines `x - y = ±h`: `2 (C(2n, n-h) - C(2n, n-2h) + ...) /
/// C(2n, n)`, evaluated in the nested form SciPy uses, which stays accurate
/// for very small probabilities.
fn ks_prob_outside_square(n: u64, h: u64) -> f64 {
    let nf = n as f64;
    let mut p = 0.0;
    for k in (0..=n / h).rev() {
        let mut p1 = 1.0;
        for j in 0..h {
            p1 = (nf - (k * h) as f64 - j as f64) * p1 / (nf + (k * h) as f64 + j as f64 + 1.0);
        }
        p = p1 * (1.0 - p);
    }
    2.0 * p
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Two-sample Kolmogorov-Smirnov test: `(statistic, p_value)` as
/// `scipy.stats.ks_2samp`.
///
/// The asymptotic two-sided p-value (SciPy's `kstwo` distribution, only
/// used by `Auto` when a sample has more than 10 000 observations) is not
/// implemented and returns an error.
pub fn ks_2samp(x: &[f64], y: &[f64], alternative: Alternative, method: KsMethod) -> Result<(f64, f64)> {
    check_samples(x, y, 1)?;
    let (a, b) = (sorted(x), sorted(y));
    let (n1, n2) = (a.len(), b.len());
    // Largest positive and negative difference of the empirical CDFs.
    let (mut i, mut j) = (0usize, 0usize);
    let (mut max_s, mut min_s) = (f64::NEG_INFINITY, f64::INFINITY);
    while i < n1 || j < n2 {
        let v = match (a.get(i), b.get(j)) {
            (Some(&p), Some(&q)) => p.min(q),
            (Some(&p), None) => p,
            (None, Some(&q)) => q,
            (None, None) => unreachable!(),
        };
        while i < n1 && a[i] <= v {
            i += 1;
        }
        while j < n2 && b[j] <= v {
            j += 1;
        }
        let diff = i as f64 / n1 as f64 - j as f64 / n2 as f64;
        max_s = max_s.max(diff);
        min_s = min_s.min(diff);
    }
    let min_s = (-min_s).clamp(0.0, 1.0);
    let mut d = if alternative == Alternative::Less || (alternative == Alternative::TwoSided && min_s > max_s) {
        min_s
    } else {
        max_s
    };
    let exact = match method {
        KsMethod::Auto => n1.max(n2) <= 10_000,
        KsMethod::Exact => true,
        KsMethod::Asymptotic => false,
    };
    let prob = if exact {
        let g = gcd(n1, n2);
        let lcm = (n1 / g) as u64 * n2 as u64;
        let h = (d * lcm as f64).round() as u64;
        d = h as f64 / lcm as f64;
        if h == 0 {
            1.0
        } else if n1 == n2 && alternative != Alternative::TwoSided {
            (0..h).fold(1.0, |acc, k| acc * ((n1 as f64 - k as f64) / (n1 as f64 + k as f64 + 1.0)))
        } else if n1 == n2 {
            ks_prob_outside_square(n1 as u64, h)
        } else {
            // |x/n1 - y/n2| >= h/lcm  <=>  |n2 x - n1 y| >= h g
            ks_path_prob(n1, n2, h * g as u64, alternative == Alternative::TwoSided)
        }
    } else {
        if alternative == Alternative::TwoSided {
            return Err(Error::InvalidConfig(
                "the asymptotic two-sided Kolmogorov-Smirnov p-value is not implemented (use the exact method, \
                 available up to 10000 observations per sample)"
                    .into(),
            ));
        }
        let (m, n) = (n1.max(n2) as f64, n1.min(n2) as f64);
        let en = m * n / (m + n);
        let z = en.sqrt() * d;
        (-2.0 * z * z - 2.0 * z * (m + 2.0 * n) / (m * n * (m + n)).sqrt() / 3.0).exp()
    };
    Ok((d, prob.clamp(0.0, 1.0)))
}

/// Mid-ranks (1-based, ties averaged) of `x` followed by `y` in the pooled
/// sample; both must be sorted.
fn pooled_ranks(x: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut rx, mut ry) = (vec![0.0; x.len()], vec![0.0; y.len()]);
    let (mut i, mut j, mut seen) = (0usize, 0usize, 0usize);
    while i < x.len() || j < y.len() {
        let v = match (x.get(i), y.get(j)) {
            (Some(&p), Some(&q)) => p.min(q),
            (Some(&p), None) => p,
            (None, Some(&q)) => q,
            (None, None) => unreachable!(),
        };
        let (i0, j0) = (i, j);
        while i < x.len() && x[i] == v {
            i += 1;
        }
        while j < y.len() && y[j] == v {
            j += 1;
        }
        let ties = (i - i0) + (j - j0);
        let rank = seen as f64 + (ties as f64 + 1.0) / 2.0;
        rx[i0..i].fill(rank);
        ry[j0..j].fill(rank);
        seen += ties;
    }
    (rx, ry)
}

/// Limiting distribution function of the Cramér-von Mises statistic
/// (Csörgő & Faraway 1996, eq. 1.3), summed as SciPy does (until a term
/// is below 1e-7).
fn cvm_cdf_inf(x: f64) -> f64 {
    let mut total = 0.0;
    for k in 0..1000 {
        let kf = k as f64;
        let u = (ln_gamma(kf + 0.5) - ln_gamma(kf + 1.0)).exp() / (std::f64::consts::PI.powf(1.5) * x.sqrt());
        let y = 4.0 * kf + 1.0;
        let q = y * y / (16.0 * x);
        let z = u * y.sqrt() * (-2.0 * q).exp() * bessel_k_scaled(0.25, q);
        total += z;
        if z.abs() < 1e-7 {
            break;
        }
    }
    total
}

/// Exact p-value of the two-sample Cramér-von Mises statistic by
/// enumerating the distribution of the (integer) statistic.
fn cvm_pvalue_exact(u: f64, m: usize, n: usize) -> f64 {
    use std::collections::BTreeMap;
    let g = gcd(m, n) as i128;
    let (mi, ni) = (m as i128, n as i128);
    let lcm = mi / g * ni;
    let (a, b) = (lcm / mi, lcm / ni);
    let mn = mi * ni;
    // zeta = lcm^2 (m+n) (6 u - mn (4 mn - 1)) // (6 mn^2); u is an integer
    // or half-integer multiple, as in SciPy the product is floored.
    let num = (lcm * lcm) as f64 * (mi + ni) as f64 * (6.0 * u - (mn * (4 * mn - 1)) as f64);
    let zeta = (num / (6 * mn * mn) as f64).floor() as i128;
    let mut gs: Vec<BTreeMap<i128, f64>> = vec![BTreeMap::new(); m + 1];
    gs[0].insert(0, 1.0);
    for u_ in 0..=ni {
        let mut next: Vec<BTreeMap<i128, f64>> = Vec::with_capacity(m + 1);
        let mut tmp: BTreeMap<i128, f64> = BTreeMap::new();
        for (v, gv) in gs.iter().enumerate() {
            for (&val, &freq) in gv {
                *tmp.entry(val).or_insert(0.0) += freq;
            }
            let res = (a * v as i128 - b * u_).pow(2);
            tmp = tmp.into_iter().map(|(val, freq)| (val + res, freq)).collect();
            next.push(tmp.clone());
        }
        gs = next;
    }
    let (mut tail, mut all) = (0.0, 0.0);
    for (&val, &freq) in &gs[m] {
        all += freq;
        if val >= zeta {
            tail += freq;
        }
    }
    tail / all
}

/// Two-sample Cramér-von Mises test: `(statistic, p_value)` as
/// `scipy.stats.cramervonmises_2samp`. `exact = None` chooses the exact
/// p-value when both samples have at most 20 observations (SciPy's
/// `method="auto"`).
pub fn cramervonmises_2samp(x: &[f64], y: &[f64], exact: Option<bool>) -> Result<(f64, f64)> {
    check_samples(x, y, 2)?;
    let (xa, ya) = (sorted(x), sorted(y));
    let (nx, ny) = (xa.len(), ya.len());
    let (rx, ry) = pooled_ranks(&xa, &ya);
    let sq = |r: &[f64]| r.iter().enumerate().map(|(i, r)| (r - (i as f64 + 1.0)).powi(2)).sum::<f64>();
    let u = nx as f64 * sq(&rx) + ny as f64 * sq(&ry);
    let (k, n) = ((nx * ny) as f64, (nx + ny) as f64);
    let t = u / (k * n) - (4.0 * k - 1.0) / (6.0 * n);
    let p = if exact.unwrap_or(nx.max(ny) <= 20) {
        cvm_pvalue_exact(u, nx, ny)
    } else {
        let et = (1.0 + 1.0 / n) / 6.0;
        let vt = (n + 1.0) * (4.0 * k * n - 3.0 * ((nx * nx + ny * ny) as f64) - 2.0 * k) / (45.0 * n * n * 4.0 * k);
        let tn = 1.0 / 6.0 + (t - et) / (45.0 * vt).sqrt();
        if tn >= 0.003 {
            (1.0 - cvm_cdf_inf(tn)).max(0.0)
        } else {
            1.0
        }
    };
    Ok((t, p))
}

/// Least-squares polynomial of degree 2 through `(x, y)`, evaluated at `at`.
fn quadratic_fit_eval(x: &[f64], y: &[f64], at: f64) -> f64 {
    // Orthogonalise on centred/scaled abscissas to keep it well conditioned.
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let scale = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    let z: Vec<f64> = x.iter().map(|v| (v - mean) / scale).collect();
    // Normal equations for [1, z, z^2].
    let mut s = [0.0f64; 5];
    let mut r = [0.0f64; 3];
    for (zi, yi) in z.iter().zip(y) {
        let mut p = 1.0;
        for (k, sk) in s.iter_mut().enumerate() {
            *sk += p;
            if k < 3 {
                r[k] += p * yi;
            }
            p *= zi;
        }
    }
    let mut a = [[s[0], s[1], s[2], r[0]], [s[1], s[2], s[3], r[1]], [s[2], s[3], s[4], r[2]]];
    for col in 0..3 {
        let pivot = (col..3).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap_or(col);
        a.swap(col, pivot);
        for row in 0..3 {
            if row != col {
                let f = a[row][col] / a[col][col];
                for k in col..4 {
                    a[row][k] -= f * a[col][k];
                }
            }
        }
    }
    let c: Vec<f64> = (0..3).map(|i| a[i][3] / a[i][i]).collect();
    let za = (at - mean) / scale;
    c[0] + c[1] * za + c[2] * za * za
}

/// Two-sample Anderson-Darling test, mid-rank variant: `(statistic,
/// p_value)` as `scipy.stats.anderson_ksamp([x, y], variant="midrank")`.
/// As there, the p-value is interpolated and limited to `[0.001, 0.25]`.
pub fn anderson_2samp(x: &[f64], y: &[f64]) -> Result<(f64, f64)> {
    check_samples(x, y, 1)?;
    let samples = [sorted(x), sorted(y)];
    let mut z: Vec<f64> = samples[0].iter().chain(&samples[1]).copied().collect();
    z.sort_by(f64::total_cmp);
    let nn = z.len();
    let n_tot = nn as f64;
    // Distinct values with their multiplicity and the count of smaller values.
    let mut distinct: Vec<(f64, f64, f64)> = Vec::new();
    let mut i = 0;
    while i < nn {
        let mut j = i;
        while j < nn && z[j] == z[i] {
            j += 1;
        }
        distinct.push((z[i], i as f64, (j - i) as f64));
        i = j;
    }
    if distinct.len() < 2 {
        return Err(Error::InvalidConfig("anderson_ksamp needs more than one distinct observation".into()));
    }
    if nn < 4 {
        return Err(Error::InvalidConfig("anderson_ksamp needs at least 4 observations in total".into()));
    }
    let mut a2akn = 0.0;
    for s in &samples {
        let ni = s.len() as f64;
        let (mut le, mut lt) = (0usize, 0usize);
        let mut inner = 0.0;
        for &(v, left, lj) in &distinct {
            while le < s.len() && s[le] <= v {
                le += 1;
            }
            while lt < s.len() && s[lt] < v {
                lt += 1;
            }
            let fij = (le - lt) as f64;
            let mij = le as f64 - fij / 2.0;
            let bj = left + lj / 2.0;
            inner += lj / n_tot * (n_tot * mij - bj * ni).powi(2) / (bj * (n_tot - bj) - n_tot * lj / 4.0);
        }
        a2akn += inner / ni;
    }
    a2akn *= (n_tot - 1.0) / n_tot;

    let k = 2.0f64;
    let h_cap: f64 = samples.iter().map(|s| 1.0 / s.len() as f64).sum();
    // hs_cs = cumsum(1 / arange(N - 1, 1, -1)); g = sum(hs_cs / arange(2, N))
    let (mut cs, mut g) = (0.0, 0.0);
    for (idx, den) in (2..nn).rev().enumerate() {
        cs += 1.0 / den as f64;
        g += cs / (idx as f64 + 2.0);
    }
    let h = cs + 1.0;
    let a = (4.0 * g - 6.0) * (k - 1.0) + (10.0 - 6.0 * g) * h_cap;
    let b = (2.0 * g - 4.0) * k * k + 8.0 * h * k + (2.0 * g - 14.0 * h - 4.0) * h_cap - 8.0 * h + 4.0 * g - 6.0;
    let c = (6.0 * h + 2.0 * g - 2.0) * k * k + (4.0 * h - 4.0 * g + 6.0) * k + (2.0 * h - 6.0) * h_cap + 4.0 * h;
    let d = (2.0 * h + 6.0) * k * k - 4.0 * h * k;
    let sigmasq = (a * n_tot.powi(3) + b * n_tot.powi(2) + c * n_tot + d) / ((n_tot - 1.0) * (n_tot - 2.0) * (n_tot - 3.0));
    let m = k - 1.0;
    let a2 = (a2akn - m) / sigmasq.sqrt();
    const B0: [f64; 7] = [0.675, 1.281, 1.645, 1.96, 2.326, 2.573, 3.085];
    const B1: [f64; 7] = [-0.245, 0.25, 0.678, 1.149, 1.822, 2.364, 3.615];
    const B2: [f64; 7] = [-0.105, -0.305, -0.362, -0.391, -0.396, -0.345, -0.154];
    const SIG: [f64; 7] = [0.25, 0.1, 0.05, 0.025, 0.01, 0.005, 0.001];
    let critical: Vec<f64> = (0..7).map(|i| B0[i] + B1[i] / m.sqrt() + B2[i] / m).collect();
    let p = if a2 < critical[0] {
        0.25
    } else if a2 > critical[6] {
        0.001
    } else {
        let ln_sig: Vec<f64> = SIG.iter().map(|s| s.ln()).collect();
        quadratic_fit_eval(&critical, &ln_sig, a2).exp()
    };
    Ok((a2, p))
}

/// Chi-square test of independence on a `2 x k` table of counts:
/// `(statistic, p_value)` as `scipy.stats.chi2_contingency` (Yates'
/// continuity correction when there is one degree of freedom).
pub fn chi2_two_rows(ref_counts: &[f64], test_counts: &[f64]) -> Result<(f64, f64)> {
    if ref_counts.len() != test_counts.len() || ref_counts.is_empty() {
        return Err(Error::InvalidConfig("the two rows of counts must have the same, non-zero length".into()));
    }
    if ref_counts.iter().chain(test_counts).any(|c| !(*c >= 0.0)) {
        return Err(Error::InvalidConfig("counts must be non-negative".into()));
    }
    let rows = [ref_counts.iter().sum::<f64>(), test_counts.iter().sum::<f64>()];
    let total = rows[0] + rows[1];
    let cols: Vec<f64> = ref_counts.iter().zip(test_counts).map(|(a, b)| a + b).collect();
    if rows.iter().chain(&cols).any(|v| *v == 0.0) {
        return Err(Error::InvalidConfig(
            "the table of expected frequencies has a zero element (an empty sample or category)".into(),
        ));
    }
    let dof = cols.len() - 1;
    if dof == 0 {
        return Ok((0.0, 1.0));
    }
    let mut stat = 0.0;
    for (r, observed) in [ref_counts, test_counts].into_iter().enumerate() {
        for (o, col) in observed.iter().zip(&cols) {
            let expected = rows[r] * col / total;
            let mut o = *o;
            if dof == 1 {
                let diff = expected - o;
                o += diff.abs().min(0.5) * if diff > 0.0 { 1.0 } else if diff < 0.0 { -1.0 } else { 0.0 };
            }
            stat += (o - expected).powi(2) / expected;
        }
    }
    Ok((stat, gamma_q(0.5 * dof as f64, 0.5 * stat)))
}

/// `sqrt(∫ |F_x - F_y|^p)` over the pooled sample (`p` = 1 or 2).
fn cdf_distance(x: &[f64], y: &[f64], squared: bool) -> Result<f64> {
    check_samples(x, y, 1)?;
    let (a, b) = (sorted(x), sorted(y));
    let (n1, n2) = (a.len() as f64, b.len() as f64);
    let (mut i, mut j) = (0usize, 0usize);
    let mut total = 0.0;
    let mut prev = a[0].min(b[0]);
    while i < a.len() || j < b.len() {
        let v = match (a.get(i), b.get(j)) {
            (Some(&p), Some(&q)) => p.min(q),
            (Some(&p), None) => p,
            (None, Some(&q)) => q,
            (None, None) => unreachable!(),
        };
        // The CDFs on [prev, v) are those of the values consumed so far.
        let diff = (i as f64 / n1 - j as f64 / n2).abs();
        total += if squared { diff * diff } else { diff } * (v - prev);
        prev = v;
        if i < a.len() && a[i] == v {
            i += 1;
        } else {
            j += 1;
        }
    }
    Ok(total)
}

/// First Wasserstein (earth mover's) distance between two samples, as
/// `scipy.stats.wasserstein_distance`.
pub fn wasserstein_distance(x: &[f64], y: &[f64]) -> Result<f64> {
    cdf_distance(x, y, false)
}

/// Energy distance between two samples, as `scipy.stats.energy_distance`.
pub fn energy_distance(x: &[f64], y: &[f64]) -> Result<f64> {
    Ok(std::f64::consts::SQRT_2 * cdf_distance(x, y, true)?.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1.0)
    }

    #[test]
    fn incomplete_beta_and_quantiles_are_consistent() {
        // I_x(1, 1) = x; I_x(2, 1) = x^2; symmetry.
        assert!(close(beta_inc(1.0, 1.0, 0.3), 0.3, 1e-14));
        assert!(close(beta_inc(2.0, 1.0, 0.3), 0.09, 1e-14));
        assert!(close(beta_inc(2.5, 4.0, 0.3) + beta_inc(4.0, 2.5, 0.7), 1.0, 1e-14));
        for &(a, b, p) in &[(0.5, 0.5, 0.2), (3.0, 7.5, 0.9), (450.0, 14.5, 0.99975), (14.5, 450.0, 0.01)] {
            let (x, y) = beta_inc_inv(a, b, p);
            assert!(close(x + y, 1.0, 1e-15));
            assert!(close(beta_inc(a, b, x), p, 1e-12), "{a} {b} {p}");
        }
        // t with 1 degree of freedom is Cauchy: quantile tan(pi (q - 1/2)).
        assert!(close(t_ppf(0.975, 1.0), 12.706204736174694, 1e-12));
        assert!(close(t_ppf(0.1, 1.0), -3.0776835371752536, 1e-12));
        // F(2, d2): closed form quantile d2/2 ((1-q)^(-2/d2) - 1).
        let d2 = 7.5;
        assert!(close(f_ppf(0.95, 2.0, d2), d2 / 2.0 * (0.05f64.powf(-2.0 / d2) - 1.0), 1e-12));
        assert!(t_ppf(0.9, -1.0).is_nan() && f_ppf(0.9, 0.0, 3.0).is_nan());
    }

    #[test]
    fn gamma_and_bessel() {
        // Q(1, x) = exp(-x); Q(1/2, x) = erfc(sqrt(x)).
        assert!(close(gamma_q(1.0, 2.5), (-2.5f64).exp(), 1e-14));
        assert!(close(gamma_q(0.5, 0.3), libm::erfc(0.3f64.sqrt()), 1e-13));
        assert!(close(gamma_q(0.5, 9.0), libm::erfc(3.0), 1e-13));
        // K_{1/2}(x) = sqrt(pi / (2x)) exp(-x).
        for x in [0.01, 0.5, 3.0, 80.0] {
            assert!(close(bessel_k_scaled(0.5, x), (std::f64::consts::PI / (2.0 * x)).sqrt(), 1e-13), "{x}");
        }
    }

    #[test]
    fn kolmogorov_smirnov_small_cases() {
        // Disjoint samples of sizes 3 and 3: D = 1, two-sided p = 2 / C(6,3) = 0.1.
        let (d, p) = ks_2samp(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], Alternative::TwoSided, KsMethod::Exact).unwrap();
        assert!(close(d, 1.0, 1e-15) && close(p, 0.1, 1e-14), "{d} {p}");
        // Sizes 2 and 3, disjoint: p = 2 / C(5,2) = 0.2.
        let (d, p) = ks_2samp(&[1.0, 2.0], &[4.0, 5.0, 6.0], Alternative::TwoSided, KsMethod::Auto).unwrap();
        assert!(close(d, 1.0, 1e-15) && close(p, 0.2, 1e-14), "{d} {p}");
        // One-sided: only one of the C(5,2) orderings reaches D+ = 1.
        let (_, p) = ks_2samp(&[1.0, 2.0], &[4.0, 5.0, 6.0], Alternative::Greater, KsMethod::Exact).unwrap();
        assert!(close(p, 0.1, 1e-14), "{p}");
        let same = [1.0, 2.0, 3.0, 4.0];
        let (d, p) = ks_2samp(&same, &same, Alternative::TwoSided, KsMethod::Auto).unwrap();
        assert!(d == 0.0 && p == 1.0);
        assert!(ks_2samp(&[], &same, Alternative::TwoSided, KsMethod::Auto).is_err());
    }

    #[test]
    fn distances_and_chi_square() {
        assert!(close(wasserstein_distance(&[0.0, 1.0, 3.0], &[5.0, 6.0, 8.0]).unwrap(), 5.0, 1e-14));
        assert!(close(wasserstein_distance(&[0.0, 1.0], &[0.0, 1.0]).unwrap(), 0.0, 1e-14));
        // Point masses at 0 and 1: energy distance = sqrt(2 * 1) .
        assert!(close(energy_distance(&[0.0], &[1.0]).unwrap(), std::f64::consts::SQRT_2, 1e-14));
        // 2x2 table [[10, 20], [20, 10]] with Yates: chi2 = 60 * (|100-400| - 30)^2 / (30^4).
        let (stat, p) = chi2_two_rows(&[10.0, 20.0], &[20.0, 10.0]).unwrap();
        assert!(close(stat, 60.0 * 270.0f64.powi(2) / 30.0f64.powi(4), 1e-13), "{stat}");
        assert!(close(p, libm::erfc((stat / 2.0).sqrt()), 1e-13));
        assert_eq!(chi2_two_rows(&[5.0], &[7.0]).unwrap(), (0.0, 1.0));
        assert!(chi2_two_rows(&[5.0, 0.0], &[7.0, 0.0]).is_err());
    }

    #[test]
    fn cramer_von_mises_and_anderson_darling_sanity() {
        let x: Vec<f64> = (0..30).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..30).map(|i| i as f64 + 0.5).collect();
        let far: Vec<f64> = (0..30).map(|i| i as f64 + 100.0).collect();
        let (t_near, p_near) = cramervonmises_2samp(&x, &y, None).unwrap();
        let (t_far, p_far) = cramervonmises_2samp(&x, &far, None).unwrap();
        assert!(t_far > t_near && p_near > 0.9 && p_far < 1e-6, "{p_near} {p_far}");
        // Exact p-value: for disjoint samples of 3 and 3 only the two extreme
        // orderings out of C(6,3) reach the maximum statistic.
        let (_, p) = cramervonmises_2samp(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], None).unwrap();
        assert!(close(p, 0.1, 1e-14), "{p}");
        let (a_near, p_near) = anderson_2samp(&x, &y).unwrap();
        let (a_far, p_far) = anderson_2samp(&x, &far).unwrap();
        assert!(a_far > a_near && p_near == 0.25 && p_far == 0.001);
        assert!(anderson_2samp(&[1.0, 1.0], &[1.0, 1.0]).is_err());
    }
}
