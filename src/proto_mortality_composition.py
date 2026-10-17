#!/usr/bin/env python
"""
Is the mortality trait gain, and its absorption by lidar structure, a
matter of forest composition rather than tree size? (NEON SOAP/TEAK, cycle
1, 90 m cells)

Taller stands die more in Sierra Nevada droughts largely because they hold
more fir and pine and less oak (Stephenson & Das 2020); bark beetles select
hosts by density and size (Koontz et al. 2021); fir and pine die under
different stresses and agents (Stephenson et al. 2019); and the cover of
trees taller than a given tree predicts its mortality (Ma et al. 2023). The
lidar ladder of proto_response_traits.lidar_check (Env+S -> +L, the NEON
2013 lidar trees -> +T / +Tres; weighted by tree count) is rerun:

1. On conifer cells only: >= 0.5 of the valid pixels in the conifer
   LANDFIRE 2014 EVT groups (the held-out test-cell definition of
   config/heldout_aois.yml; proto_heldout_strata).
2. Per dominant EVT host group: pine (pine-dominated mixed conifer and
   pine) and fir (mesic white fir mixed conifer and red fir), each >= 0.5
   of the cell, and mesic alone; each run only with >= 500 cells. There is no per-crown species, so the
   groups are stand types, not hosts of the dying trees.
   Ladders use the default 1 km block fold assignment; the conifer
   ladders also --fold-seed 1-3 (ladder_composition.csv).
3. The structural-carbon score (mean of z-scored residual 2013 lignin and
   cellulose, residualized on Env+S and on Env+S+L) against mort_frac
   within ADS damage-agent groups: the dominant agent of the cell's 2014-17
   mortality polygons (fir engraver, western pine beetle, mountain pine
   beetle, other; >= 0.25 of the cell mapped), and cells with no mapped
   mortality (carbon_agent.csv). Within-stratum ρ (aridity tercile x 200 m
   elevation; strata of >= 30 cells) with 1 km block-bootstrap CIs.
4. Density forms from the 2013 lidar trees (density_forms.csv), each added
   to Env+S+L- (L without its tree count) and to Env+S+L:
     stems_ha    live trees per ha (90 m cell)
     host_pine   stems_ha x the cell's EVT pine share
     host_fir    stems_ha x the cell's EVT mesic + red fir share
                 (host density proxies: stems are not identified to species)
     ccth        crown area of live trees taller than the cell's median
                 tree, per cell area (canopy cover taller than the median
                 tree; after Ma et al. 2023)
   with the R² gain (block-bootstrap CI) and the partial ρ of the form
   with the out-of-fold residual of mort_frac on the base (pooled and
   within strata).

Targets: the lidar-tree cohort of Hemming-Schroeder et al. (2023) on all
cells and on the common cells, and the NAIP-based cohort of Stovall et al.
(2019) on the common cells (rc.mortality_target).

    python proto_mortality_composition.py $E/hls_results/mortality_composition
"""
import click
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

import response_common as rc
from proto_response_metrics import ENV, S_WALL, S_LIDAR
from proto_response_traits import (ELEV_BAND, build, lidar_check,
                                   structure_cells)
from proto_heldout_strata import CONIFER, MIN_CONIFER, group_pixels
from proto_trait_directions import (ads_classes, dominant, rho_within_boot)
from proto_predisposition_neon import load_trees, pixel_index
from proto_forward_pilot import zmean

AOI = 'neon_soap_teak'
TARGETS_M = (('hs', 'all'), ('hs', 'common'), ('stovall', 'common'))
MIN_CELLS = 500
MIN_STRATUM = 30
EVT = {'pine': ('pine',), 'mesic': ('mesic',), 'red_fir': ('red_fir',)}
AGENTS = {'fir engraver': 'fir_engraver', 'western pine beetle': 'wpb',
          'mountain pine beetle': 'mpb'}
AGENT_NAMES = ['fir_engraver', 'mpb', 'other', 'wpb']
CARBON = ['Lignin', 'Cellulose']
FORMS = ['stems_ha', 'host_pine', 'host_fir', 'ccth']
L_NO_N = [c for c in S_LIDAR if c != 'lidar_n_trees']


def composition(k):
    """Per cell: EVT conifer and group shares, the dominant EVT group, the
    ADS agent shares (2014-17) and dominant agent"""
    env = rc.open_env(AOI)
    valid = rc.undisturbed(env, 2019)
    layers = {'conifer': group_pixels(AOI, CONIFER).astype(np.float32)}
    for g, groups in EVT.items():
        layers[f'evt_{g}'] = group_pixels(AOI, groups).astype(np.float32)
    polys = pd.read_csv(rc.E / 'hls_labels' / f'{AOI}_polygons.csv',
                        usecols=['DCA_COMMON_NAME'], low_memory=False)
    classes = {n: AGENTS.get(n, 'other')
               for n in polys.DCA_COMMON_NAME.dropna().unique()}
    for n, a in ads_classes(AOI, 'DCA_COMMON_NAME', classes).items():
        layers[f'agent_{n}'] = a.astype(np.float32)
    t = rc.cell_table(layers, valid, k)
    t['agent'] = dominant(t, AGENT_NAMES, 'agent')
    t['evt_fir'] = t.evt_mesic + t.evt_red_fir
    t['evt_group'] = np.select([t.evt_pine >= 0.5, t.evt_fir >= 0.5],
                               ['pine', 'fir'], 'mixed')
    return t.drop(columns=['n_px', 'block1000', 'block5000'])


def density(k):
    """Per 90 m cell, from the live 2013 lidar trees: stems per ha and the
    crown area of trees taller than the cell's median tree per cell area"""
    transform, shape, _ = rc.aoi_info(AOI)
    df = load_trees(rc.E / 'hemming_schroeder2023')
    df = df[df.live2013 == 1]
    row, col = pixel_index(df, transform, shape)
    df = df[row >= 0].assign(cell_row=row[row >= 0] // k,
                             cell_col=col[row >= 0] // k)
    area = (rc.RES * k) ** 2
    med = df.groupby(['cell_row', 'cell_col']).zmax2013.transform('median')
    df['tall_ca'] = np.where(df.zmax2013 > med, df.ca2013, 0.0)
    g = df.groupby(['cell_row', 'cell_col'])
    out = pd.DataFrame({'stems_ha': g.size() / (area / 1e4),
                        'ccth': g.tall_ca.sum() / area}).reset_index()
    return out


def cells(k, response_dir, dynamics_dir, source, which, comp, dens):
    d = build(AOI, k, response_dir, dynamics_dir, mortality_source=source,
              mortality_cells=which)
    d = d.merge(comp, on=['cell_row', 'cell_col'], how='left')
    d = d.merge(dens, on=['cell_row', 'cell_col'], how='left')
    d['host_pine'] = d.stems_ha * d.evt_pine
    d['host_fir'] = d.stems_ha * d.evt_fir
    d['strata'] = (d.arid.astype(str) + '_' +
                   (d.elevation // ELEV_BAND).astype(int).astype(str))
    sub = structure_cells(d, AOI, k, 'neon2013')
    return sub[sub.mort_frac.notna()].copy()


def subsets(d):
    yield 'all', d
    yield 'conifer', d[d.conifer >= MIN_CONIFER]
    for g in ('pine', 'fir'):
        yield f'evt_{g}', d[d.evt_group == g]
    yield 'evt_mesic', d[d.evt_mesic >= 0.5]  # white fir mixed conifer


def ladders(d, tags, n_boot, learner, fold_seeds, seed_subsets):
    rows = []
    for name, s in subsets(d):
        click.echo(f'[{tags["mortality"]}/{tags["cells"]}] {name}: '
                   f'{len(s)} cells')
        if len(s) < MIN_CELLS:
            rows.append(dict(subset=name, n=len(s), skipped=True, **tags))
            continue
        for fs in fold_seeds:
            if fs is not None and name not in seed_subsets:
                continue
            rc.FOLD_SEED = fs
            r = lidar_check(s, 'neon2013', ['mort_frac'], n_boot,
                            learner=learner)
            for x in r:
                x.update(subset=name, fold_seed=fs, **tags)
            rows += r
    rc.FOLD_SEED = None
    return rows


def carbon_agent(d, tags, n_boot):
    """Structural-carbon score vs mort_frac within ADS agent groups"""
    rows = []
    for bname, L in (('Env+S', []), ('Env+S+L', S_LIDAR)):
        dd = d.copy()
        cols = []
        for x in CARBON:
            dd[f'R_{x}'] = rc.crossfit_residuals(
                dd, f'T_{x}_2013', ENV + S_WALL + L, 'block1000')
            cols.append(f'R_{x}')
        dd['R_StructC'] = zmean(dd, cols)
        groups = [('all', dd)] + [(a, dd[dd.agent == a]) for a in
                                  AGENT_NAMES + ['none', 'low_or_mixed']]
        for g, s in groups:
            u = rc.within_strata_rho(s, ['R_StructC'], 'mort_frac',
                                     s.strata, MIN_STRATUM) if len(s) \
                >= 200 else []
            if not u:
                rows.append(dict(residual_on=bname, agent=g, n=len(s),
                                 **tags))
                continue
            u = u[0]
            lo, hi = rho_within_boot(s, 'R_StructC', 'mort_frac', s.strata,
                                     s.block1000, n_boot, min_n=MIN_STRATUM)
            rows.append(dict(residual_on=bname, agent=g, n=u['n'],
                             n_strata=u['n_strata'], rho=u['rho'],
                             rho_within=u['rho_within'], lo=lo, hi=hi,
                             mort_mean=np.average(s.mort_frac,
                                                  weights=s.mort_n),
                             **tags))
            click.echo(f'  StructC|{bname:7s} {g:13s} n={u["n"]:5d} '
                       f'within {u["rho_within"]:+.3f} [{lo:+.3f},{hi:+.3f}]')
    return rows


def density_forms(d, tags, n_boot, learner):
    es = ENV + S_WALL
    rows = []
    for name, s in list(subsets(d))[:2]:
        s = s.dropna(subset=FORMS)
        fs = {'Env+S+L-': es + L_NO_N, 'Env+S+L': es + S_LIDAR}
        pairs = []
        for f in FORMS:
            fs[f'Env+S+L-+{f}'] = es + L_NO_N + [f]
            pairs.append(('Env+S+L-', f'Env+S+L-+{f}'))
            if f != 'stems_ha':  # already in L as lidar_n_trees
                fs[f'Env+S+L+{f}'] = es + S_LIDAR + [f]
                pairs.append(('Env+S+L', f'Env+S+L+{f}'))
        r, p = rc.ladder(s, 'mort_frac', fs, 'block1000', weight='mort_n',
                         n_boot=n_boot, pairs=pairs, learner=learner)
        res = {b: s.mort_frac - p[b] for b in ('Env+S+L-', 'Env+S+L')}
        for x in r:
            x.update(subset=name, **tags)
            if x['compare']:
                f = x['features'].rsplit('+', 1)[1]
                tmp = s.assign(_res=res[x['compare']])
                u = rc.within_strata_rho(tmp, [f], '_res', tmp.strata)[0]
                x.update(form=f, partial_rho=spearmanr(s[f], tmp._res)[0],
                         partial_rho_within=u['rho_within'],
                         raw_rho_within=rc.within_strata_rho(
                             s, [f], 'mort_frac', s.strata)[0]['rho_within'])
                click.echo(f'  {name:8s} {x["features"]:22s} over '
                           f'{x["compare"]:9s} {x["r2"]:+.4f} '
                           f'[{x["lo"]:+.4f},{x["hi"]:+.4f}]  partial ρ '
                           f'{x["partial_rho"]:+.3f} within '
                           f'{x["partial_rho_within"]:+.3f}')
        rows += r
    return rows


@click.command()
@click.argument('outputdir', type=click.Path(path_type=Path))
@click.option('--scale', 'k', default=3, show_default=True)
@click.option('--response-dir', type=click.Path(path_type=Path),
              default=rc.E / 'hls_results/response')
@click.option('--dynamics-dir', type=click.Path(path_type=Path),
              default=rc.E / 'hls_results/trait_dynamics')
@click.option('--n-boot', default=1000, show_default=True)
@click.option('--dir-boot', default=500, show_default=True)
@click.option('--learner', type=click.Choice(rc.LEARNERS),
              default='hgb_tuned', show_default=True)
@click.option('--fold-seeds', default='none,1,2,3', show_default=True,
              help='Fold assignments of the composition ladders (none: the '
                   'default GroupKFold assignment)')
@click.option('--seed-subsets', default='conifer', show_default=True,
              help='Subsets that also run the non-default fold seeds')
@click.option('--part', 'parts', multiple=True,
              type=click.Choice(['ladder', 'carbon', 'density']),
              default=['ladder', 'carbon', 'density'], show_default=True)
@click.option('--target', 'targets', multiple=True,
              help='source/cells, e.g. hs/common (default: all three)')
@click.option('--tag', default='')
def main(outputdir, k, response_dir, dynamics_dir, n_boot, dir_boot, learner,
         fold_seeds, seed_subsets, parts, targets, tag):
    outputdir.mkdir(parents=True, exist_ok=True)
    seeds = [None if s == 'none' else int(s) for s in fold_seeds.split(',')]
    comp, dens = composition(k), density(k)
    tm = [tuple(t.split('/')) for t in targets] or TARGETS_M
    out = {p: [] for p in parts}
    for source, which in tm:
        d = cells(k, response_dir, dynamics_dir, source, which, comp, dens)
        tags = dict(mortality=source, cells=which, learner=learner,
                    scale_m=rc.RES * k)
        click.echo(f'[{source}/{which}] {len(d)} lidar cells; conifer '
                   f'{(d.conifer >= MIN_CONIFER).sum()}; EVT groups ' +
                   ' '.join(f'{g} {n}' for g, n in
                            d.evt_group.value_counts().items()) +
                   '; agents ' + ' '.join(f'{g} {n}' for g, n in
                                          d.agent.value_counts().items()))
        if source == 'hs' and which == 'all':
            d.drop(columns=[c for c in d if c.startswith(('ndmi_', 'nirv_',
                                                          'ndvi_', 'spei4_'))]
                   ).to_csv(outputdir / f'cells_{rc.RES * k}m{tag}.csv',
                            index=False)
        if 'ladder' in out:
            out['ladder'] += ladders(d, tags, n_boot, learner, seeds,
                                     seed_subsets.split(','))
            pd.DataFrame(out['ladder']).to_csv(
                outputdir / f'ladder_composition{tag}.csv', index=False)
        if 'carbon' in out:
            out['carbon'] += carbon_agent(d, tags, dir_boot)
            pd.DataFrame(out['carbon']).to_csv(
                outputdir / f'carbon_agent{tag}.csv', index=False)
        if 'density' in out:
            out['density'] += density_forms(d, tags, n_boot, learner)
            pd.DataFrame(out['density']).to_csv(
                outputdir / f'density_forms{tag}.csv', index=False)


if __name__ == '__main__':
    main()
