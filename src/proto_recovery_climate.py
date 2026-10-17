#!/usr/bin/env python
"""
Does the climate of the recovery years explain the trait gain for
post-drought recovery? On the pilot AOIs (neon_soap_teak, sierra_nf),
cycle 1 (baseline 2008-11, drought 2014-16, post 2017-19); the 2017 and
2019 water years were wet, so recovery mixes canopy repair with a
rainfall response (Schwarz et al. 2020; Kannenberg et al. 2020).

1. Climate-adjusted recovery (an Ovenden et al. 2021-style
   counterfactual). Per cell and baseline year (2008-11), the NDMI
   anomaly (index minus the cell's 2008-11 mean; NIRv: log ratio) is
   fitted on that year's BCMv8 water-year PPT (ratio to the cell's 2008-11
   mean), CWD and Tmax (differences), pooled over the cells of each
   LANDFIRE 2014 forest type (proto_trait_directions.forest_type): a
   linear model, and gradient boosting that also sees the cell's 1981-2010
   CWD and PPT normals and elevation. Skill: 1 km block CV R² within
   2008-11, and R² on 2012-13 (dry, before most of the die-off). The fit
   predicts each year's counterfactual level, and
       adjusted recovery  = recovery minus the counterfactual's own
                            drought-to-post change (NIRv: ratio of ratios)
       post departure     = 2017-19 mean minus the counterfactual 2017-19
                            mean (NIRv: ratio)
   The trait ladder (Env+S | +T | +Tres, and Env+S+L | +T | +Tres on the
   NEON 2013 lidar cells, Tres residualized on the base) is rerun for both,
   next to the unadjusted recovery, and the within-stratum ρ of residual N,
   LMA and the structural-carbon score (mean z of residual lignin and
   cellulose) is reported for each.
2. Recovery-window wetness: the 2017-19 PPT ratio to normal and CWD
   anomaly (Wr) added to Env+S; the Tres gain beyond Env+S+Wr (Tres
   residualized on Env+S+Wr); residual N's within-stratum ρ with recovery
   by tercile of the 2017-19 PPT ratio; and the mean |SHAP interaction| of
   N with Wr in an Env+S+Wr+T model.
3. Censoring: the share of cells whose recovery time is "not back by
   2019" (rectime 4: impacted, below base minus 1 SD in a drought year, and
   below it in every post year); the trait gain on recovery in censored,
   recovered (rectime 1-3) and unimpacted (0) cells; and, for the pilots'
   cycle-2 (2020-22) responses, whether the cycle-1 censoring flag or
   recovery time adds to Env+S+Leg (proto_forward_pilot.build; averaged
   over the fixed fold assignments, as in the averaged rule).

Ladders use the tuned learner (hgb_tuned), residuals the default hgb; 90 m
cells, 1 km block CV and block-bootstrap CIs. --check-hgb first reruns the
unadjusted Env+S -> +T step with hgb, which should reproduce
response_traits{,_sierra}/response_traits_ladder.csv.

    ECOPRO_JOBS=2 OMP_NUM_THREADS=1 python proto_recovery_climate.py \
        $E/hls_results/recovery_climate -a neon_soap_teak -a sierra_nf
"""
import click
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

import response_common as rc
from proto_response_metrics import ENV, S_WALL
from proto_response_traits import (build, feature_sets, structure_cells,
                                   STRUCTURES)
from proto_trait_directions import (forest_type, strata_of,
                                    rho_within_draws)
from proto_forward_pilot import zmean

DIRS = {'neon_soap_teak': ('response', 'trait_dynamics'),
        'sierra_nf': ('response_sierra', 'trait_dynamics_sierra')}
CLIM = ['ppt', 'cwd', 'tmx']
BASE, DROUGHT, POST, CHECK = ((2008, 2009, 2010, 2011), (2014, 2015, 2016),
                              (2017, 2018, 2019), (2012, 2013))
YEARS = list(range(2008, 2020))
STATIC = ['cwd_clim', 'ppt_clim', 'elevation']
INDICES = ['ndmi', 'nirv']
WR = ['ppt_ratio_1719', 'cwd_anom_1719']
FOCUS = ['Nitrogen', 'LMA']
SCORE_OF = ('Lignin', 'Cellulose')
CYCLE2_TARGETS = ['ndmi_resistance', 'ndmi_recovery', 'ndmi_resilience',
                  'nirv_resistance']
MIN_CELLS = 500


def climate_cells(aoi, k):
    env = rc.open_env(aoi)
    layers = {f'{v}_{y}': env[v].sel(year=y).values.astype(np.float32)
              for v in CLIM for y in YEARS}
    t = rc.cell_table(layers, rc.undisturbed(env, 2019), k)
    return t[['cell_row', 'cell_col'] + list(layers)]


def table(aoi, k):
    rdir, ddir = DIRS[aoi]
    d = build(aoi, k, rc.E / 'hls_results' / rdir,
              rc.E / 'hls_results' / ddir)
    d = d.merge(climate_cells(aoi, k), on=['cell_row', 'cell_col'],
                how='left')
    ft = forest_type(aoi, k)
    d = d.merge(ft[['cell_row', 'cell_col', 'ftype']],
                on=['cell_row', 'cell_col'], how='left')
    d['ftype'] = d.ftype.fillna('mixed')
    post = lambda v: d[[f'{v}_{y}' for y in POST]].mean(axis=1)
    d['ppt_ratio_1719'] = post('ppt') / d.ppt_clim
    d['cwd_anom_1719'] = post('cwd') - d.cwd_clim
    return d.reset_index(drop=True)


def anomalies(d, v, years):
    """Long table of (cell, year): the index anomaly from the cell's
    2008-11 mean and the climate anomalies of that year"""
    base = d[[f'{v}_{y}' for y in BASE]].mean(axis=1)
    cb = {c: d[[f'{c}_{y}' for y in BASE]].mean(axis=1) for c in CLIM}
    rows = []
    for y in years:
        a = d[f'{v}_{y}']
        f = pd.DataFrame({
            'cell': d.index, 'year': y, 'ftype': d.ftype.values,
            'block1000': d.block1000.values,
            'y': (a - base) if v == 'ndmi' else np.log(a / base),
            'ppt_a': d[f'ppt_{y}'] / cb['ppt'],
            'cwd_a': d[f'cwd_{y}'] - cb['cwd'],
            'tmx_a': d[f'tmx_{y}'] - cb['tmx']})
        for c in STATIC:
            f[c] = d[c].values
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


A_COLS = ['ppt_a', 'cwd_a', 'tmx_a']
MODELS = {'lin': A_COLS, 'gbm': A_COLS + STATIC}


def fit(model, X, y):
    return (LinearRegression() if model == 'lin' else rc.hgb()).fit(X, y)


def counterfactual(d, v, model):
    """Counterfactual anomalies for every year 2008-19 (cells x years), and
    skill rows per forest type"""
    tr = anomalies(d, v, BASE)
    allr = anomalies(d, v, YEARS)
    cols = MODELS[model]
    pred = pd.Series(np.nan, index=allr.index)
    skill = []
    for g, gtr in tr.groupby('ftype'):
        gtr = gtr[np.isfinite(gtr[['y'] + cols]).all(axis=1)]
        if gtr.cell.nunique() < 100:
            continue
        cv = np.full(len(gtr), np.nan)
        for a, b in GroupKFold(rc.N_SPLITS).split(gtr, groups=gtr.block1000):
            cv[b] = fit(model, gtr[cols].values[a],
                        gtr.y.values[a]).predict(gtr[cols].values[b])
        m = fit(model, gtr[cols].values, gtr.y.values)
        ga = allr[(allr.ftype == g) & np.isfinite(allr[cols]).all(axis=1)]
        pred[ga.index] = m.predict(ga[cols].values)
        chk = ga[ga.year.isin(CHECK) & np.isfinite(ga.y)]
        post = ga[ga.year.isin(POST)]
        lo, hi = gtr[A_COLS].min(), gtr[A_COLS].max()
        outside = ((post[A_COLS] < lo) | (post[A_COLS] > hi)).any(axis=1)
        skill.append(dict(
            index=v, model=model, ftype=g, n_cells=gtr.cell.nunique(),
            n_rows=len(gtr), cv_r2=rc.wr2(gtr.y.values, cv),
            r2_2012_13=rc.wr2(chk.y.values, pred[chk.index].values),
            r_2012_13=float(np.corrcoef(chk.y.values,
                                        pred[chk.index].values)[0, 1]),
            bias_2012_13=float(np.mean(chk.y.values -
                                       pred[chk.index].values)),
            cf_post_mean=float(pred[post.index].mean()),
            cf_drought_mean=float(pred[ga.index[ga.year.isin(
                DROUGHT)]].mean()),
            post_outside_base_range=float(outside.mean()),
            post_ppt_a_median=float(post.ppt_a.median()),
            base_ppt_a_max=float(hi.ppt_a)))
    a = allr.assign(p=pred.values).pivot(index='cell', columns='year',
                                         values='p')
    return a.reindex(d.index), skill


def adjusted(d, v, cf):
    """Adjusted recovery and post departure from the counterfactual
    anomalies cf (cells x years)"""
    base = d[[f'{v}_{y}' for y in BASE]].mean(axis=1)
    lvl = lambda f: base + f if v == 'ndmi' else base * np.exp(f)
    m = lambda f, ys: f[list(ys)].mean(axis=1)
    obs = lambda ys: d[[f'{v}_{y}' for y in ys]].mean(axis=1)
    cf_post, cf_dro = lvl(m(cf, POST)), lvl(m(cf, DROUGHT))
    if v == 'ndmi':
        return (d[f'{v}_recovery'] - (cf_post - cf_dro),
                obs(POST) - cf_post)
    return (d[f'{v}_recovery'] / (cf_post / cf_dro), obs(POST) / cf_post)


def residuals(d, T, base, tag):
    R = {c.replace('T_', f'R{tag}_'): rc.crossfit_residuals(
        d, c, base, 'block1000') for c in T}
    R = pd.DataFrame(R, index=d.index)
    y0 = [c for c in T if c.startswith('T_qcfc_')][0].rsplit('_', 1)[1]
    R[f'R{tag}_StructC_{y0}'] = zmean(
        R, [f'R{tag}_{x}_{y0}' for x in SCORE_OF])
    return R


def ladder_rows(d, t, fs, pairs, learner, n_boot, **tags):
    sub = d[d[t].notna() & np.isfinite(d[t])]
    if len(sub) < MIN_CELLS:
        return []
    r, _ = rc.ladder(sub, t, fs, 'block1000', n_boot=n_boot, pairs=pairs,
                     learner=learner)
    a = {x['features']: x['r2'] for x in r if not x['compare']}
    g = [x for x in r if x['compare']]
    click.echo(f'    {t:26s} n={len(sub):6d} {pairs[0][0]} '
               f'{a[pairs[0][0]]:.3f}  ' + '  '.join(
                   f'{x["features"].replace(x["compare"], "")}|'
                   f'{x["compare"]} {x["r2"]:+.3f} [{x["lo"]:+.3f},'
                   f'{x["hi"]:+.3f}]' for x in g))
    return [dict(x, learner=learner, **tags) for x in r]


def rho_rows(d, cols, targets, n_boot, mask=None, **tags):
    strata = strata_of(d)
    rows = []
    for t in targets:
        for c in cols:
            ok = d[c].notna() & d[t].notna()
            if mask is not None:
                ok &= mask
            u = rc.within_strata_rho(d[ok], [c], t, strata[ok])
            if not u:
                continue
            dr = rho_within_draws(d[ok], c, t, strata[ok],
                                  d.block1000[ok], n_boot)
            lo, hi = (np.nan, np.nan) if dr is None else \
                np.percentile(dr, [2.5, 97.5])
            rows.append(dict(**tags, target=t, feature=c, n=u[0]['n'],
                             n_strata=u[0]['n_strata'],
                             rho_within=u[0]['rho_within'], lo=lo, hi=hi,
                             _draws=dr))
    return rows


def shap_wetness(d, cols, target, n=1000):
    """Mean |SHAP interaction| of residual-free N with each other feature
    (x2) in a hgb model, and its rank"""
    import shap
    sub = d[d[target].notna()].sample(min(20000, d[target].notna().sum()),
                                      random_state=0)
    m = rc.hgb().fit(sub[cols], sub[target])
    iv = shap.TreeExplainer(m).shap_interaction_values(sub[cols].iloc[:n])
    j = [c for c in cols if c.startswith('T_Nitrogen_')][0]
    s = pd.Series(np.abs(iv[:, cols.index(j), :]).mean(0) * 2, index=cols)
    s = s.drop(j).sort_values(ascending=False)
    return [dict(target=target, trait=j, partner=c, inter=v, rank=i + 1)
            for i, (c, v) in enumerate(s.items())]


def save(rows, path, drop=('_draws',)):
    if rows:
        pd.DataFrame(rows).drop(columns=list(drop), errors='ignore').to_csv(
            path, index=False)


def cycle2_censoring(aoi, k, n_boot, learner):
    """Does cycle-1 censoring (rectime 4) or recovery time add to
    Env+S+Leg for the pilots' cycle-2 responses?"""
    from proto_forward_pilot import build as build_c2, TARGETS as LEG
    from proto_response_transfer import build_cycle
    from proto_response_transfer import ENV as ENV2
    d, _ = build_c2(aoi, k, rank=False)
    c1 = build_cycle(aoi, k, 1, rc.undisturbed(rc.open_env(aoi), 2025))
    key = ['cell_row', 'cell_col']
    c1 = c1[key + ['ndmi_rectime', 'nirv_rectime']].rename(
        columns=lambda c: f'leg_{c}' if c not in key else c)
    d = d.merge(c1, on=key, how='left')
    for v in INDICES:
        d[f'leg_{v}_censored'] = (d[f'leg_{v}_rectime'] == 4).astype(float)
    es = ENV2 + S_WALL
    leg = [f'leg_{x}' for x in LEG]
    fs = {'Env+S+Leg': es + leg,
          'Env+S+Leg+cens': es + leg + [f'leg_{v}_censored'
                                         for v in INDICES],
          'Env+S+Leg+rectime': es + leg + [f'leg_{v}_rectime'
                                            for v in INDICES]}
    pairs = [('Env+S+Leg', 'Env+S+Leg+cens'),
             ('Env+S+Leg', 'Env+S+Leg+rectime')]
    share = dict(aoi=aoi, cycle=2, n_cells=len(d), **{
        f'{v}_censored_c1': float(d[f'leg_{v}_censored'].mean())
        for v in INDICES})
    rows = []
    for t in CYCLE2_TARGETS:
        sub = d[d[t].notna() & np.isfinite(d[t])]
        r, _ = rc.ladder_splits(sub, t, fs, 'block1000', n_boot=n_boot,
                                pairs=pairs, learner=learner)
        rows += [dict(x, aoi=aoi, learner=learner) for x in r]
        click.echo(f'    cycle 2 {t:18s} n={len(sub)}  ' + '  '.join(
            f'{x["features"].split("+")[-1]} {x["r2"]:+.4f} '
            f'[{x["lo"]:+.4f},{x["hi"]:+.4f}]' for x in r
            if x['compare'] and x['fold_seed'] == 'mean'))
    return rows, share


@click.command()
@click.argument('outputdir', type=click.Path(path_type=Path))
@click.option('-a', '--aoi', 'aois', multiple=True,
              default=list(DIRS), show_default=True)
@click.option('--scale', default=3, show_default=True)
@click.option('--n-boot', default=1000, show_default=True)
@click.option('--dir-boot', default=500, show_default=True)
@click.option('--learner', type=click.Choice(rc.LEARNERS),
              default='hgb_tuned', show_default=True)
@click.option('--cf-model', type=click.Choice(list(MODELS)), default='gbm',
              show_default=True,
              help='Counterfactual model behind the adjusted targets of '
                   'the ladders (both are written to the cell table)')
@click.option('--part', 'parts', multiple=True,
              type=click.Choice(['adjusted', 'wetness', 'censoring',
                                 'cycle2']),
              default=['adjusted', 'wetness', 'censoring', 'cycle2'],
              show_default=True)
@click.option('--check-hgb', is_flag=True,
              help='Rerun the unadjusted Env+S -> +T step with hgb first')
def main(outputdir, aois, scale, n_boot, dir_boot, learner, cf_model, parts,
         check_hgb):
    outputdir.mkdir(parents=True, exist_ok=True)
    k = scale
    skill, lad, dirs, wet, shp, cens, c2rows = [], [], [], [], [], [], []
    for aoi in aois:
        d = table(aoi, k)
        fs0, T, _ = feature_sets(d)
        es = ENV + S_WALL
        click.echo(f'[{aoi}] {len(d)} cells; forest types ' + ', '.join(
            f'{g} {n}' for g, n in d.ftype.value_counts().items()))
        if check_hgb:
            for t in ('ndmi_recovery', 'nirv_recovery'):
                lad += ladder_rows(d, t, {'Env+S': es, 'Env+S+T': es + T},
                                   [('Env+S', 'Env+S+T')], 'hgb', n_boot,
                                   aoi=aoi, check='reproduce', base='Env+S')

        # 1. counterfactual and adjusted targets
        for v in INDICES:
            for mdl in MODELS:
                cf, s = counterfactual(d, v, mdl)
                skill += [dict(x, aoi=aoi) for x in s]
                adj, dep = adjusted(d, v, cf)
                d[f'{v}_recovery_adj_{mdl}'] = adj
                d[f'{v}_post_dep_{mdl}'] = dep
        for x in skill:
            if x['aoi'] == aoi:
                click.echo(f'  cf {x["index"]} {x["model"]} {x["ftype"]:9s} '
                           f'cells {x["n_cells"]:6d} CV R2 {x["cv_r2"]:.3f} '
                           f'2012-13 R2 {x["r2_2012_13"]:.3f} r '
                           f'{x["r_2012_13"]:.2f} bias {x["bias_2012_13"]:+.4f}'
                           f'  cf post {x["cf_post_mean"]:+.4f} drought '
                           f'{x["cf_drought_mean"]:+.4f}  post outside '
                           f'{x["post_outside_base_range"]:.0%}')
        save(skill, outputdir / 'counterfactual_skill.csv')
        targets = {v: [f'{v}_recovery', f'{v}_recovery_adj_{cf_model}',
                       f'{v}_post_dep_{cf_model}'] for v in INDICES}
        all_t = targets['ndmi'] + targets['nirv'] + [
            f'{v}_{m}_{o}' for v in INDICES for m in ('recovery_adj',
                                                       'post_dep')
            for o in MODELS if o != cf_model]
        R = residuals(d, T, es, '')
        d = pd.concat([d, R], axis=1)
        y0 = T[0].rsplit('_', 1)[1]
        rcols = [f'R_{x}_{y0}' for x in FOCUS] + [f'R_StructC_{y0}']
        corr = d[all_t].corr(method='spearman')
        click.echo('  rank corr of recovery variants:\n' +
                   corr.round(2).to_string())
        corr.assign(aoi=aoi).to_csv(outputdir / f'target_corr_{aoi}.csv')

        if 'adjusted' in parts:
            click.echo(f'[{aoi}] ladders (Env+S)')
            fs = {'Env+S': es, 'Env+S+T': es + T,
                  'Env+S+Tres': es + list(R.columns)}
            pairs = [('Env+S', 'Env+S+T'), ('Env+S', 'Env+S+Tres')]
            for v in INDICES:
                for t in targets[v]:
                    lad += ladder_rows(d, t, fs, pairs, learner, n_boot,
                                       aoi=aoi, check='adjusted',
                                       base='Env+S')
                    save(lad, outputdir / 'ladder.csv')
            dirs += rho_rows(d, rcols, all_t, dir_boot, aoi=aoi,
                             residual_on='Env+S', cells='all')
            save(dirs, outputdir / 'directions.csv')
            if aoi == 'neon_soap_teak':
                L = STRUCTURES['neon2013']
                dl = structure_cells(d, aoi, k, 'neon2013').reset_index(
                    drop=True)
                click.echo(f'[{aoi}] ladders (Env+S+L, neon2013): '
                           f'{len(dl)} cells')
                RL = residuals(dl, T, es + L, 'L')
                dl = pd.concat([dl, RL], axis=1)
                fs = {'Env+S+L': es + L, 'Env+S+L+T': es + L + T,
                      'Env+S+L+Tres': es + L + list(RL.columns)}
                pairs = [('Env+S+L', 'Env+S+L+T'),
                         ('Env+S+L', 'Env+S+L+Tres')]
                for v in INDICES:
                    for t in targets[v]:
                        lad += ladder_rows(dl, t, fs, pairs, learner,
                                           n_boot, aoi=aoi, check='adjusted',
                                           base='Env+S+L')
                        save(lad, outputdir / 'ladder.csv')
                dirs += rho_rows(dl, [c.replace('R_', 'RL_') for c in rcols],
                                 all_t, dir_boot, aoi=aoi,
                                 residual_on='Env+S+L', cells='neon2013')
                save(dirs, outputdir / 'directions.csv')

        # 2. recovery-window wetness
        if 'wetness' in parts:
            click.echo(f'[{aoi}] recovery-window wetness: 2017-19 PPT '
                       f'{d.ppt_ratio_1719.median():.2f} of normal (5-95% '
                       f'{d.ppt_ratio_1719.quantile(.05):.2f}-'
                       f'{d.ppt_ratio_1719.quantile(.95):.2f})')
            RW = residuals(d, T, es + WR, 'W')
            d = pd.concat([d, RW], axis=1)
            fs = {'Env+S': es, 'Env+S+Tres': es + list(R.columns),
                  'Env+S+Wr': es + WR,
                  'Env+S+Wr+Tres': es + WR + list(RW.columns)}
            pairs = [('Env+S', 'Env+S+Tres'), ('Env+S', 'Env+S+Wr'),
                     ('Env+S+Wr', 'Env+S+Wr+Tres')]
            for v in INDICES:
                lad += ladder_rows(d, f'{v}_recovery', fs, pairs, learner,
                                   n_boot, aoi=aoi, check='wetness',
                                   base='Env+S')
                save(lad, outputdir / 'ladder.csv')
            # terciles of the 2017-19 PPT ratio, and of the 2017-19 CWD
            # anomaly (low anomaly = wet)
            for split, score in (('ppt_ratio_1719', d.ppt_ratio_1719),
                                 ('cwd_anom_1719', -d.cwd_anom_1719)):
                ter = pd.qcut(score, 3, labels=['dry', 'mid', 'wet'])
                for res, col in (('Env+S', f'R_Nitrogen_{y0}'),
                                 ('Env+S+Wr', f'RW_Nitrogen_{y0}')):
                    per = {}
                    for g in ('dry', 'mid', 'wet'):
                        m = (ter == g).values
                        rr = rho_rows(
                            d, [col], [f'{v}_recovery' for v in INDICES],
                            dir_boot, mask=m, aoi=aoi, residual_on=res,
                            split=split, tercile=g,
                            split_median=float(d[split][m].median()))
                        wet += rr
                        per.update({(g, x['target']): x for x in rr})
                    for t in [f'{v}_recovery' for v in INDICES]:
                        a, b = per.get(('wet', t)), per.get(('dry', t))
                        if a is None or b is None or a['_draws'] is None \
                                or b['_draws'] is None:
                            continue
                        lo, hi = np.percentile(a['_draws'] - b['_draws'],
                                               [2.5, 97.5])
                        wet.append(dict(aoi=aoi, residual_on=res,
                                        split=split, tercile='wet-dry',
                                        target=t, feature=col,
                                        rho_within=a['rho_within'] -
                                        b['rho_within'], lo=lo, hi=hi))
                        click.echo(
                            f'    N x {split} {res:9s} {t:14s} dry '
                            f'{b["rho_within"]:+.3f} wet '
                            f'{a["rho_within"]:+.3f}  wet-dry '
                            f'{a["rho_within"] - b["rho_within"]:+.3f} '
                            f'[{lo:+.3f},{hi:+.3f}]')
            save(wet, outputdir / 'n_by_wetness.csv')
            for v in INDICES:
                shp += [dict(x, aoi=aoi) for x in shap_wetness(
                    d, es + WR + T, f'{v}_recovery')]
            save(shp, outputdir / 'shap_n_interactions.csv')

        # 3. censoring
        if 'censoring' in parts:
            for v in INDICES:
                rt = d[f'{v}_rectime']
                imp = rt > 0
                cens.append(dict(aoi=aoi, cycle=1, index=v, n_cells=len(d),
                                 unimpacted=float((rt == 0).mean()),
                                 recovered=float(rt.between(1, 3).mean()),
                                 censored=float((rt == 4).mean()),
                                 censored_of_impacted=float(
                                     (rt[imp] == 4).mean())))
                click.echo(f'  {v} rectime: unimpacted '
                           f'{(rt == 0).mean():.1%}, recovered '
                           f'{rt.between(1, 3).mean():.1%}, not back by '
                           f'2019 {(rt == 4).mean():.1%}')
            save(cens, outputdir / 'censoring.csv')
            fs = {'Env+S': es, 'Env+S+T': es + T,
                  'Env+S+Tres': es + list(R.columns)}
            pairs = [('Env+S', 'Env+S+T'), ('Env+S', 'Env+S+Tres')]
            groups = {'unimpacted': d.ndmi_rectime == 0,
                      'recovered': d.ndmi_rectime.between(1, 3),
                      'censored': d.ndmi_rectime == 4}
            for g, m in groups.items():
                click.echo(f'[{aoi}] NDMI {g}: {m.sum()} cells')
                lad += ladder_rows(d[m.values], 'ndmi_recovery', fs, pairs,
                                   learner, n_boot, aoi=aoi,
                                   check=f'rectime_{g}', base='Env+S')
                save(lad, outputdir / 'ladder.csv')
                dirs += rho_rows(d, rcols, ['ndmi_recovery'], dir_boot,
                                 mask=m.values, aoi=aoi,
                                 residual_on='Env+S', cells=f'rectime_{g}')
                save(dirs, outputdir / 'directions.csv')
        if 'cycle2' in parts:
            click.echo(f'[{aoi}] cycle 2: cycle-1 censoring as legacy')
            r, s = cycle2_censoring(aoi, k, n_boot, learner)
            c2rows += r
            cens.append(s)
            save(c2rows, outputdir / 'cycle2_censoring_ladder.csv')
            save(cens, outputdir / 'censoring.csv')
        keep = (['cell_row', 'cell_col', 'block1000', 'ftype', 'elevation',
                 'ndmi_rectime', 'nirv_rectime'] + WR + all_t + rcols)
        d[[c for c in keep if c in d]].to_csv(
            outputdir / f'cells_{aoi}_{rc.RES * k}m.csv.gz', index=False,
            float_format='%.6g')


if __name__ == '__main__':
    main()
