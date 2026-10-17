#!/usr/bin/env python
"""
Which distribution standardizes the BCMv8 water balance (P - PET) into SPEI
without infinite values? The SPEI of append_climate_indexes.py fits a
three-parameter gamma (maximum likelihood) to each cell's 1980-2005
reference. Its lower bound sits just below the driest reference year, so
water years drier than the reference (2015 in much of the Sierra) get a CDF
of exactly 0 and an SPEI of -inf.

The reference stays 1980-2005, so that data not yet seen (later years,
forecasts) are standardized without refitting. Candidates:
- gamma3: three-parameter gamma, maximum likelihood (the current SPEI);
- loglogistic: three-parameter log-logistic (generalized logistic), fitted
  by unbiased probability-weighted (L-) moments, the original SPEI
  (Vicente-Serrano et al. 2010; Begueria et al. 2014);
- pearson3, gev: Pearson type III and generalized extreme value by
  L-moments (Hosking & Wallis 1997; Stagge et al. 2015);
- skewnorm, johnsonsu: skew-normal and Johnson SU by maximum likelihood
  (unbounded support);
- normal: (x - mean) / SD of the reference;
- kde: Gaussian kernel density (Silverman bandwidth), unbounded support;
- empirical: plotting-position probability (Farahmand & AghaKouchak 2015),
  bounded at the reference range.
z = Phi^-1(F(x)), computed from log F or log(1 - F) so that tails do not
underflow.

Per AOI, on BCM cells under its forest pixels (a sample of --n-cells), for
SPEI1-4 (water-year sums over 1-4 years):
- fit failures, and non-finite z in 2006-2024 and in water year 2015;
- the 2015 z (median, 1st percentile, minimum) and its Spearman rho with
  the plain anomaly (x - mean) / SD, which ranks cells without any fit;
- the reference years standardized in sample: mean, SD and the share of
  cells passing a Shapiro-Wilk test (p > 0.05);
- leave-one-out over the reference years (--n-loo cells): each year is
  standardized by a fit to the other years. The pooled probabilities
  should be uniform. Reported: their Kolmogorov-Smirnov distance from
  uniform, the shares below 0.05 and above 0.95 (0.05 each if calibrated),
  and the non-finite share, which shows how each fit extrapolates to a
  year outside its range. The driest reference year, standardized by a fit
  to the others, is the case of a record-dry year not seen in fitting.
  Cells share their dry and wet years, so the pooled distance mostly
  reflects the years, not the fits.

    python proto_spei_distributions.py $E/hls_results/spei_dist
"""
import warnings
import click
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from scipy import stats
from scipy.special import gamma as G, logsumexp, ndtri_exp

import response_common as rc

AOIS = ('neon_soap_teak', 'sierra_nf', 'stanislaus', 'yosemite_rest')
REF = (1980, 2005)
FOCAL = (2006, 2024)
SPANS = (1, 2, 3, 4)
DISTS = ('gamma3', 'loglogistic', 'pearson3', 'gev', 'skewnorm', 'johnsonsu',
         'normal', 'kde', 'empirical')


def lmoments(x):
    """Unbiased sample L-moments l1, l2 and t3 (Hosking & Wallis 1997)"""
    x = np.sort(x)
    n = len(x)
    i = np.arange(n)
    b0 = x.mean()
    b1 = np.sum(i / (n - 1) * x) / n
    b2 = np.sum(i * (i - 1) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    return l1, l2, l3 / l2


class GLO:
    """Generalized logistic (three-parameter log-logistic) by L-moments"""
    def __init__(self, x):
        l1, l2, t3 = lmoments(x)
        k = -t3
        if abs(k) < 1e-6:
            self.k, self.a, self.xi = 0.0, l2, l1
        else:
            self.k = k
            self.a = l2 * np.sin(k * np.pi) / (k * np.pi)
            self.xi = l1 - self.a * (1 / k - np.pi / np.sin(k * np.pi))

    def _y(self, x):
        if self.k == 0:
            return (x - self.xi) / self.a
        with np.errstate(divide='ignore', invalid='ignore'):
            arg = 1 - self.k * (x - self.xi) / self.a
            y = -np.log(arg) / self.k
        # outside the support: below a lower bound (k < 0) or above an
        # upper bound (k > 0)
        return np.where(arg > 0, y, -np.inf if self.k < 0 else np.inf)

    def logcdf(self, x):
        return -np.logaddexp(0, -self._y(x))

    def logsf(self, x):
        return -np.logaddexp(0, self._y(x))


def pe3_params(x):
    l1, l2, t3 = lmoments(x)
    t = abs(t3)
    if t < 1e-6:
        return 0.0, l1, l2 * np.sqrt(np.pi)
    if t < 1 / 3:
        z = 3 * np.pi * t3 ** 2
        a = (1 + 0.2906 * z) / (z + 0.1882 * z ** 2 + 0.0442 * z ** 3)
    else:
        z = 1 - t
        a = ((0.36067 * z - 0.59567 * z ** 2 + 0.25361 * z ** 3) /
             (1 - 2.78861 * z + 2.56096 * z ** 2 - 0.77045 * z ** 3))
    skew = 2 * np.sign(t3) / np.sqrt(a)
    sigma = l2 * np.sqrt(np.pi) * np.sqrt(a) * G(a) / G(a + 0.5)
    return skew, l1, sigma


def gev_params(x):
    l1, l2, t3 = lmoments(x)
    c = 2 / (3 + t3) - np.log(2) / np.log(3)
    k = 7.8590 * c + 2.9554 * c ** 2
    a = l2 * k / ((1 - 2 ** -k) * G(1 + k))
    return k, l1 - a * (1 - G(1 + k)) / k, a


class KDE:
    def __init__(self, x):
        self.x = x
        iqr = np.subtract(*np.percentile(x, [75, 25]))
        s = min(x.std(ddof=1), iqr / 1.34) or x.std(ddof=1)
        self.h = 0.9 * s * len(x) ** -0.2

    def logcdf(self, v):
        u = (np.asarray(v)[..., None] - self.x) / self.h
        return logsumexp(stats.norm.logcdf(u), axis=-1) - np.log(len(self.x))

    def logsf(self, v):
        u = (np.asarray(v)[..., None] - self.x) / self.h
        return logsumexp(stats.norm.logsf(u), axis=-1) - np.log(len(self.x))


class Empirical:
    def __init__(self, x):
        self.x = np.sort(x)

    def _p(self, v):
        n = len(self.x)
        return (np.searchsorted(self.x, v, side='right') + 0.5) / (n + 1)

    def logcdf(self, v):
        return np.log(self._p(v))

    def logsf(self, v):
        return np.log1p(-self._p(v))


def fit(dist, ref):
    """A frozen distribution with logcdf and logsf, fitted to ref"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if dist == 'gamma3':
            return stats.gamma(*stats.gamma.fit(ref))
        if dist == 'loglogistic':
            return GLO(ref)
        if dist == 'pearson3':
            return stats.pearson3(*pe3_params(ref))
        if dist == 'gev':
            return stats.genextreme(*gev_params(ref))
        if dist == 'skewnorm':
            return stats.skewnorm(*stats.skewnorm.fit(ref))
        if dist == 'johnsonsu':
            return stats.johnsonsu(*stats.johnsonsu.fit(ref))
        if dist == 'normal':
            return stats.norm(ref.mean(), ref.std(ddof=1))
        if dist == 'kde':
            return KDE(ref)
        if dist == 'empirical':
            return Empirical(ref)
    raise ValueError(dist)


def zscore(f, v):
    """Phi^-1(F(v)) without underflow in either tail"""
    v = np.asarray(v, float)
    with np.errstate(all='ignore'):
        lc, ls = f.logcdf(v), f.logsf(v)
        lower = lc < np.log(0.5)
        z = np.where(lower, ndtri_exp(np.minimum(lc, 0)),
                     -ndtri_exp(np.minimum(ls, 0)))
    return np.where(np.isnan(v), np.nan, z)


def cell_series(aoi, n, seed):
    """Water-year P - PET (1980-2024) at a sample of the BCM cells under the
    AOI's forest pixels"""
    from proto_heldout_strata import site_pixels
    env = rc.open_env(aoi)
    cells = np.unique(env.bcm_cell.values[site_pixels(env, aoi)])
    rng = np.random.default_rng(seed)
    cells = rng.choice(cells, min(n, len(cells)), replace=False)
    ann = xr.open_dataset(rc.E / 'BCMv8/BCMv8_annual.nc4')
    r, c = cells // 10000, cells % 10000
    win = dict(northing=slice(r.min(), r.max() + 1),
               easting=slice(c.min(), c.max() + 1))
    sub = ann[['ppt', 'pet']].isel(**win).sel(
        year=slice(REF[0], FOCAL[1])).load()  # one read of the window
    sel = dict(northing=xr.DataArray(r - r.min(), dims='cell'),
               easting=xr.DataArray(c - c.min(), dims='cell'))
    return cells, (sub.ppt - sub.pet).isel(**sel)


def cell_rows(wb_span, years, spans_done=None):
    """Standardize one cell's series (span already summed) with every
    distribution; returns per-distribution arrays"""
    ref_m = (years >= REF[0]) & (years <= REF[1]) & np.isfinite(wb_span)
    ref = wb_span[ref_m]
    out = {}
    for d in DISTS:
        try:
            f = fit(d, ref)
            out[d] = zscore(f, wb_span)
        except Exception:
            out[d] = np.full(len(wb_span), np.nan)
    return out, ref_m


def loo_pits(ref):
    """Leave-one-out probabilities of each reference year, per distribution"""
    out = {d: np.full(len(ref), np.nan) for d in DISTS}
    for i in range(len(ref)):
        rest = np.delete(ref, i)
        for d in DISTS:
            try:
                z = zscore(fit(d, rest), ref[i:i + 1])[0]
                out[d][i] = stats.norm.cdf(z) if np.isfinite(z) else (
                    0.0 if z < 0 else 1.0 if z > 0 else np.nan)
            except Exception:
                pass
    return out


def run_cell(series, years, do_loo):
    res = {}
    for s in SPANS:
        ws = pd.Series(series).rolling(s).sum().values
        z, ref_m = cell_rows(ws, years)
        loo = loo_pits(ws[ref_m]) if do_loo else None
        res[s] = (z, ref_m, ws, loo)
    return res


@click.command()
@click.argument('outputdir', type=click.Path(path_type=Path))
@click.option('-a', '--aoi', 'aois', multiple=True, default=AOIS,
              show_default=True)
@click.option('--n-cells', default=1500, show_default=True)
@click.option('--n-loo', default=250, show_default=True)
def main(outputdir, aois, n_cells, n_loo):
    outputdir.mkdir(parents=True, exist_ok=True)
    rows, loo_rows, z15 = [], [], []
    for ai, aoi in enumerate(aois):
        cells, wb = cell_series(aoi, n_cells, ai)
        years = wb.year.values
        series = wb.transpose('cell', 'year').values
        import proto_spei_distributions as me  # workers import by name
        res = rc.pmap(me.run_cell, [dict(series=series[i], years=years,
                                      do_loo=i < n_loo)
                                 for i in range(len(cells))])
        click.echo(f'[{aoi}] {len(cells)} BCM cells')
        foc = (years >= FOCAL[0]) & (years <= FOCAL[1])
        i15 = list(years).index(2015)
        for s in SPANS:
            for d in DISTS:
                Z = np.stack([r[s][0][d] for r in res])
                refm = res[0][s][1]
                zr = Z[:, refm]
                anom = np.stack([(r[s][2] - np.nanmean(r[s][2][r[s][1]])) /
                                 np.nanstd(r[s][2][r[s][1]], ddof=1)
                                 for r in res])
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    sw = np.array([stats.shapiro(v[np.isfinite(v)]).pvalue
                                   if np.isfinite(v).sum() > 3 else np.nan
                                   for v in zr])
                z = Z[:, i15]
                fin = np.isfinite(z)
                rows.append(dict(
                    aoi=aoi, span=s, dist=d, n_cells=len(cells),
                    fit_fail=float(np.isnan(zr).all(1).mean()),
                    nonfinite_focal=float((~np.isfinite(Z[:, foc])).mean()),
                    nonfinite_2015=float((~fin).mean()),
                    z2015_median=np.nanmedian(np.where(fin, z, np.nan)),
                    z2015_p01=np.nanpercentile(np.where(fin, z, np.nan), 1),
                    z2015_min=np.nanmin(np.where(fin, z, np.nan)),
                    z2015_ties=(float(pd.Series(z[fin]).round(6)
                                      .value_counts().iloc[0] / fin.sum())
                                if fin.any() else np.nan),
                    rho_anom_2015=(stats.spearmanr(z[fin], anom[fin, i15])[0]
                                   if fin.sum() > 2 else np.nan),
                    ref_mean=float(np.nanmean(zr)),
                    ref_sd=float(np.nanmean(np.nanstd(zr, 1))),
                    shapiro_pass=float(np.nanmean(sw > 0.05))))
                if res[0][s][3] is not None:
                    lr = [r for r in res if r[s][3] is not None]
                    P = np.concatenate([r[s][3][d] for r in lr])
                    # the driest reference year, fitted on the other years
                    pmin = np.array([r[s][3][d][np.nanargmin(
                        r[s][2][r[s][1]])] if r[s][1].any() else np.nan
                        for r in lr])
                    zmin = stats.norm.ppf(pmin)
                    P = P[np.isfinite(P)]
                    loo_rows.append(dict(
                        aoi=aoi, span=s, dist=d, n=len(P),
                        ks_uniform=stats.kstest(P, 'uniform').statistic,
                        below_05=float((P < 0.05).mean()),
                        above_95=float((P > 0.95).mean()),
                        outside_support=float(((P == 0) | (P == 1)).mean()),
                        driest_nonfinite=float((~np.isfinite(zmin)).mean()),
                        driest_z_median=float(np.nanmedian(
                            np.where(np.isfinite(zmin), zmin, np.nan))),
                        driest_z_p05=float(np.nanpercentile(
                            np.where(np.isfinite(zmin), zmin, np.nan), 5))))
                z15.append(pd.DataFrame({'aoi': aoi, 'span': s, 'dist': d,
                                         'cell': cells, 'z2015': z}))
            r = pd.DataFrame(rows)
            click.echo(r[(r.aoi == aoi) & (r.span == s)][
                ['dist', 'nonfinite_focal', 'nonfinite_2015', 'z2015_median',
                 'z2015_min', 'shapiro_pass']].round(3).to_string(
                index=False))
        pd.DataFrame(rows).to_csv(outputdir / 'spei_dist_summary.csv',
                                  index=False)
        pd.DataFrame(loo_rows).to_csv(outputdir / 'spei_dist_loo.csv',
                                      index=False)
        pd.concat(z15).to_csv(outputdir / 'spei_dist_z2015.csv.gz',
                              index=False)


if __name__ == '__main__':
    main()
