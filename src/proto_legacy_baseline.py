#!/usr/bin/env python
"""
Is the reversal of resilience ranks between the 2012-16 and 2020-22
droughts built in? Pilot AOIs only (their cycle-2 responses already exist).

The cycle-1 resilience (2017-19 against 2008-11) and the cycle-2 resilience
(2023-25 against 2017-19) share the 2017-19 window with opposite signs.
With independent noise in each window around a stable cell mean, that
coupling alone gives a rank correlation near -0.5. Less resistant trees
can also recover more (Lloret et al. 2011), and a wet recovery can
overshoot (Jump et al. 2017; Zhang et al. 2021).

1. Baseline: the cycle-2 responses against 2008-11 as well as 2017-19
   (the harmonized c2 composites throughout, so the sensor does not change
   between windows; the c2l7/c2oli responses of build_cycle are the
   reference). Reported: the cycle-1 -> cycle-2 Spearman rho of each
   response, and the legacy gain (Env+S -> Env+S+Leg) in R^2 for each
   cycle-2 response (hgb_tuned, 1 km block CV, averaged over FOLD_SEEDS).
2. Mean-reversion null: the same window structure with no drought between
   windows, R1 = W2 - W1 and R2 = W3 - W2 (W1 2000-03, W2 2004-07,
   W3 2008-11), and single years 2008-11 (the null on data already on disk).
3. Depletion vs overshoot: cycle-2 NDMI resistance on Env+S plus each of
   - canopy loss measured without Landsat: at NEON, the 2013 crown area of
     the Hemming-Schroeder lidar trees dead by 2019 (share of the cell);
     at both pilots, the 2015 -> 2019 change in the annual GEDI-fused
     canopy height (h_lsm, fetch_gedi_fusion.py);
   - overshoot: the positive part of the cycle-1 NDMI resilience;
   - cycle-1 NDMI resistance;
   alone and together: the R^2 gain and the partial Spearman rho
   (cross-fitted residuals on Env+S).

    python proto_legacy_baseline.py $E/hls_results/legacy_baseline \
        -a neon_soap_teak -a sierra_nf
"""
import click
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from scipy.stats import spearmanr

import response_common as rc
from proto_response_metrics import metrics, S_WALL
from proto_response_transfer import CYCLES, ENV, TARGETS, build_cycle, \
    cycle_forcing

PILOTS = ('neon_soap_teak', 'sierra_nf')
COMP = rc.E / 'landsat_composites'
PRE = COMP / 'pre2008'
WINDOW = 'doy182-273'
INDICES = ('ndmi', 'nirv')
RESP = ('resistance', 'recovery', 'resilience')
BASES = {'2017-19': (2017, 2019), '2008-11': (2008, 2011)}
NULL = ((2000, 2003), (2004, 2007), (2008, 2011))
LEARNER = 'hgb_tuned'
KEY = ['cell_row', 'cell_col']


def stack(aoi, years):
    """Annual c2 composites (pre-2008 years from the pre2008 fetch)"""
    paths = [COMP / f'{aoi}_c2_{WINDOW}.nc', PRE / f'{aoi}_c2_{WINDOW}.nc']
    ds = [xr.open_dataset(p) for p in paths if p.exists()]
    ds = xr.concat(ds, 'year').sortby('year') if len(ds) > 1 else ds[0]
    have = [y for y in years if y in ds.year.values]
    return {v: ds[v].sel(year=have).values for v in INDICES + ('ndvi',)}, have


def window_mean(a, years, span):
    i = [years.index(y) for y in range(span[0], span[1] + 1)]
    with np.errstate(all='ignore'):
        return np.nanmean(a[i], 0)


def diff(v, a, b):
    """b relative to a: NIRv as a ratio, NDMI as a difference (as metrics)"""
    with np.errstate(all='ignore'):
        return b / a if v == 'nirv' else b - a


def cell_series(aoi, k, valid):
    """Cell means of every year 2000-2025 that exists, on cells valid in
    every year 2008-2025"""
    rc.check_cycle2(aoi)
    years = list(range(2000, 2026))
    st, have = stack(aoi, years)
    ok = valid.copy()
    for v in INDICES:
        for y in range(2008, 2026):
            ok &= np.isfinite(st[v][have.index(y)])
    layers = {f'{v}_{y}': st[v][i] for v in INDICES for i, y in
              enumerate(have)}
    d = rc.cell_table(layers, ok, k)
    return d, have


def responses(d, have, base, drought, post):
    years = list(range(base[0], post[1] + 1))
    series = {v: np.stack([d[f'{v}_{y}'].values for y in years])
              for v in INDICES}
    spei = np.zeros((len(years), len(d)))
    m = metrics(series, years, spei, base, drought, post,
                ((base[0], base[0]), (base[1], base[1])))
    return pd.DataFrame({t: m[t] for t in TARGETS}, index=d.index)


def boot_rho(x, y, blocks, n_boot=500, seed=0):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, blocks = x[ok], y[ok], blocks[ok]
    est = spearmanr(x, y)[0]
    ub = np.unique(blocks)
    pos = {u: np.flatnonzero(blocks == u) for u in ub}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = np.concatenate([pos[u] for u in rng.choice(ub, len(ub))])
        bs.append(spearmanr(x[i], y[i])[0])
    return est, *np.quantile(bs, [.025, .975]), int(ok.sum())


def rho_rows(aoi, c1, c2, blocks, source, base):
    rows = []
    for v in INDICES:
        for r1 in RESP:
            for r2 in RESP:
                if r1 != r2 and r1 != 'resilience':
                    continue
                est, lo, hi, n = boot_rho(c1[f'{v}_{r1}'].values,
                                          c2[f'{v}_{r2}'].values, blocks)
                rows.append(dict(aoi=aoi, source=source, cycle2_base=base,
                                 index=v, cycle1=r1, cycle2=r2, n=n,
                                 rho=est, lo=lo, hi=hi))
    return rows


def null_rows(aoi, d, have, blocks):
    """Resilience-like differences across windows with no drought between"""
    rows = []
    tests = []
    if all(y in have for w in NULL for y in range(w[0], w[1] + 1)):
        tests.append(('4-year windows 2000-03/2004-07/2008-11', NULL))
    for y0 in (2008, 2009):
        tests.append((f'single years {y0}/{y0 + 1}/{y0 + 2}',
                      tuple((y, y) for y in (y0, y0 + 1, y0 + 2))))
    for name, (w1, w2, w3) in tests:
        for v in INDICES:
            a = {w: window_mean(np.stack([d[f'{v}_{y}'].values for y in
                                          have]), have, w)
                 for w in (w1, w2, w3)}
            r1, r2 = diff(v, a[w1], a[w2]), diff(v, a[w2], a[w3])
            est, lo, hi, n = boot_rho(r1, r2, blocks)
            rows.append(dict(aoi=aoi, null=name, index=v, n=n, rho=est,
                             lo=lo, hi=hi))
    return rows


def canopy_loss(aoi, k, valid):
    """Canopy change measured without Landsat, per cell"""
    g = xr.open_dataset(rc.E / 'structure' / f'{aoi}_gedi_fusion.nc')
    layers = {'dh_lsm_1519': g.h_lsm_2019.values - g.h_lsm_2015.values}
    t = rc.cell_table(layers, valid, k)[KEY + ['dh_lsm_1519']]
    if aoi != 'neon_soap_teak':
        return t
    from proto_predisposition_neon import load_trees, pixel_index
    transform, shape, _ = rc.aoi_info(aoi)
    df = load_trees(rc.E / 'hemming_schroeder2023')
    row, col = pixel_index(df, transform, shape)
    df = df[row >= 0].assign(cell_row=row[row >= 0] // k,
                             cell_col=col[row >= 0] // k)
    live = df[df.live2013 == 1]
    dead = live[(live.live2019 == 0)]
    area = (rc.RES * k) ** 2
    hs = pd.DataFrame({
        'ca_dead_1319': dead.groupby(KEY).ca2013.sum() / area,
        'ca_live13': live.groupby(KEY).ca2013.sum() / area}).fillna(
        {'ca_dead_1319': 0}).reset_index()
    hs['frac_ca_dead_1319'] = hs.ca_dead_1319 / hs.ca_live13
    return t.merge(hs, on=KEY, how='left')


def ladder_rows(d, target, fsets, pairs, n_boot, **tags):
    rows, _ = rc.ladder_splits(d, target, fsets, 'block1000', rc.FOLD_SEEDS,
                               n_boot=n_boot, pairs=pairs, learner=LEARNER)
    for r in rows:
        r.update(tags)
    for r in rows:
        if r['compare'] and r['fold_seed'] == 'mean':
            click.echo(f'    {target:18s} {r["features"]:24s} - '
                       f'{r["compare"]:10s} {r["r2"]:+.3f} '
                       f'[{r["lo"]:+.3f},{r["hi"]:+.3f}] {tags}')
    return rows


def partial_rho(d, target, x, cols):
    sub = d[d[target].notna() & d[x].notna()]
    ry = rc.crossfit_residuals(sub, target, cols, 'block1000',
                               learner=LEARNER)
    rx = rc.crossfit_residuals(sub, x, cols, 'block1000', learner=LEARNER)
    est, lo, hi, n = boot_rho(rx.values, ry.values, sub.block1000.values)
    return dict(partial_rho=est, lo=lo, hi=hi, n=n)


@click.command()
@click.argument('outputdir', type=click.Path(path_type=Path))
@click.option('-a', '--aoi', 'aois', multiple=True, default=PILOTS,
              show_default=True)
@click.option('-k', default=3, show_default=True)
@click.option('--n-boot', default=1000, show_default=True)
@click.option('--parts', default='1,2,3', show_default=True)
def main(outputdir, aois, k, n_boot, parts):
    parts = set(parts.split(','))
    outputdir.mkdir(parents=True, exist_ok=True)
    rho, null, lad, part = [], [], [], []
    for aoi in aois:
        assert aoi not in rc.HELD_OUT
        env = rc.open_env(aoi)
        valid = rc.undisturbed(env, 2025)
        d, have = cell_series(aoi, k, valid)
        click.echo(f'[{aoi}] {len(d)} cells; years {have[0]}-{have[-1]}')
        cy1, cy2 = CYCLES[1], CYCLES[2]
        c1 = responses(d, have, cy1['base'], cy1['drought'], cy1['post'])
        c2 = {b: responses(d, have, w, cy2['drought'], cy2['post'])
              for b, w in BASES.items()}
        blocks = d.block1000.values
        # the reference: build_cycle's c2l7 / c2oli responses
        r1, r2 = build_cycle(aoi, k, 1, valid), build_cycle(aoi, k, 2, valid)
        ref = d[KEY].merge(r1[KEY + TARGETS], on=KEY, how='left').merge(
            r2[KEY + TARGETS], on=KEY, how='left', suffixes=('', '_c2'))
        ref2 = ref[[f'{t}_c2' for t in TARGETS]].set_axis(TARGETS, axis=1)
        rho += rho_rows(aoi, ref, ref2, blocks, 'c2l7/c2oli', '2017-19')
        for b in BASES:
            rho += rho_rows(aoi, c1, c2[b], blocks, 'c2', b)
        null += null_rows(aoi, d, have, blocks)
        pd.DataFrame(rho).to_csv(outputdir / 'reversal_rho.csv', index=False)
        pd.DataFrame(null).to_csv(outputdir / 'reversal_null.csv',
                                  index=False)
        click.echo(pd.DataFrame(rho).query('aoi == @aoi and cycle1 == '
                                           '"resilience"').round(3)
                   .to_string())
        click.echo(pd.DataFrame(null).query('aoi == @aoi').round(3)
                   .to_string())

        f = cycle_forcing(aoi, 2)
        forc = rc.cell_table({c: f[c] for c in ENV + S_WALL}, valid, k)
        base = d[KEY + ['block1000']].merge(forc[KEY + ENV + S_WALL],
                                            on=KEY, how='left')
        leg = c1.set_axis([f'leg_{t}' for t in TARGETS], axis=1)
        es = ENV + S_WALL
        legall = list(leg.columns)
        if '1' in parts:
            for b in BASES:
                dd = pd.concat([base, leg, c2[b]], axis=1)
                for t in TARGETS:
                    lad += ladder_rows(
                        dd, t, {'Env+S': es, 'Env+S+Leg': es + legall},
                        [('Env+S', 'Env+S+Leg')], n_boot, aoi=aoi,
                        cycle2_base=b, part='baseline')
                pd.DataFrame(lad).to_csv(outputdir / 'legacy_ladder.csv',
                                         index=False)
        if '3' in parts:
            dd = pd.concat([base, c2['2017-19']], axis=1)
            dd['overshoot'] = np.clip(c1['ndmi_resilience'].values, 0, None)
            dd['c1_resistance'] = c1['ndmi_resistance'].values
            dd = dd.merge(canopy_loss(aoi, k, valid), on=KEY, how='left')
            xs = ['dh_lsm_1519', 'overshoot', 'c1_resistance']
            if 'frac_ca_dead_1319' in dd:
                xs = ['frac_ca_dead_1319'] + xs
            t = 'ndmi_resistance'
            sub = dd.dropna(subset=xs + es + [t])
            click.echo(f'  depletion vs overshoot: {len(sub)} cells')
            fs = {'Env+S': es, **{f'Env+S+{x}': es + [x] for x in xs},
                  'Env+S+all': es + xs}
            lad += ladder_rows(sub, t, fs, [('Env+S', n) for n in fs
                                            if n != 'Env+S'], n_boot,
                               aoi=aoi, cycle2_base='2017-19',
                               part='depletion')
            for x in xs:
                part.append(dict(aoi=aoi, target=t, feature=x,
                                 **partial_rho(sub, t, x, es)))
                click.echo(f'    partial rho {x}: {part[-1]}')
            pd.DataFrame(lad).to_csv(outputdir / 'legacy_ladder.csv',
                                     index=False)
            pd.DataFrame(part).to_csv(outputdir / 'depletion_partial.csv',
                                      index=False)


if __name__ == '__main__':
    main()
