#!/usr/bin/env python
"""
Does the direction of the structural-carbon traits depend on the flight
date? Lignin rises through the growing season (Chlus & Townsend 2022), so a
June mosaic and a spring or fall one may rank stands differently.

The AVIRIS-C trait mosaics (ORNL DAAC 2403) also exist for spring and fall
flights (fetch_wdts_traits.py --date ... --suffix spring|fall):
- Yosemite box (neon_soap_teak, sierra_nf): spring 2013-05-03, 2014-04-07,
  2015-05-05; fall 2014-10-06, 2015-10-20 (neither fall 2013 flight,
  2013-09-13 or 2013-11-17, covers these AOIs);
- Tahoe box (stanislaus, cycle 1 only): spring 2013-05-02, 2014-04-10,
  2015-04-29; fall 2014-09-19, 2015-10-13.
For each AOI, year and season:
- the within-stratum Spearman rho (aridity tercile x 200 m elevation, as
  proto_trait_directions.py) of the structural-carbon score (mean z of
  residual lignin and cellulose) and of residual N, LMA and chlorophyll
  with 2017-19 NDMI recovery, the traits residualized on Env+S and on
  Env+S+ASO (cross-fitted, 1 km blocks), with 1 km block-bootstrap CIs;
- the same on the cells every season of that year covers;
- the score's level against June: the mean of each raw trait, in units of
  the June SD, on those common cells.

    python proto_trait_date.py $E/hls_results/trait_date
"""
import click
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

import response_common as rc
from proto_response_metrics import ENV, S_WALL
from proto_response_traits import STRUCTURES, build, structure_cells, \
    trait_paths
from proto_trait_directions import rho_within_boot, strata_of

AOIS = ('neon_soap_teak', 'sierra_nf', 'stanislaus')
SEASONS = {'june': '', 'spring': 'spring', 'fall': 'fall'}
YEARS = (2013, 2014, 2015)
TRAITS = ['Lignin', 'Cellulose', 'Nitrogen', 'LMA', 'Chlorophylls']
SCORE_OF = ('Lignin', 'Cellulose')
TARGET = 'ndmi_recovery'
RESPONSE = {'neon_soap_teak': 'response', 'sierra_nf': 'response_sierra',
            'stanislaus': 'response_stanislaus'}
DYNAMICS = {'neon_soap_teak': 'trait_dynamics',
            'sierra_nf': 'trait_dynamics_sierra',
            'stanislaus': 'trait_dynamics_stanislaus'}
MIN_CELLS = 2000


def season_file(aoi, s):
    return rc.E / 'wdts' / (f'{aoi}_traits_{s}.nc' if s else
                            f'{aoi}_traits.nc')


def cells(aoi, k, season, year):
    f = season_file(aoi, SEASONS[season])
    if not f.exists() or year not in xr.open_dataset(f).year.values:
        return None
    d = build(aoi, k, rc.E / 'hls_results' / RESPONSE[aoi],
              rc.E / 'hls_results' / DYNAMICS[aoi], trait_paths(aoi, f), year)
    cols = [f'T_{t}_{year}' for t in TRAITS]
    d = d.dropna(subset=cols + [TARGET])
    d = d.rename(columns={f'T_{t}_{year}': f'T_{t}' for t in TRAITS})
    return d if len(d) >= MIN_CELLS else None


def zmean(d, cols):
    return pd.concat([(d[c] - d[c].mean()) / d[c].std() for c in cols],
                     axis=1).mean(1)


def direction_rows(d, n_boot, base, **tags):
    cols = ENV + S_WALL + (STRUCTURES['aso'] if base == 'Env+S+ASO' else [])
    R = {f'R_{t}': rc.crossfit_residuals(d, f'T_{t}', cols, 'block1000')
         for t in TRAITS}
    dd = pd.concat([d, pd.DataFrame(R, index=d.index)], axis=1)
    dd['R_StructC'] = zmean(dd, [f'R_{t}' for t in SCORE_OF])
    strata = strata_of(dd)
    rows = []
    for c in ['R_StructC'] + [f'R_{t}' for t in TRAITS]:
        u = rc.within_strata_rho(dd, [c], TARGET, strata)[0]
        lo, hi = rho_within_boot(dd, c, TARGET, strata, dd.block1000, n_boot)
        rows.append(dict(**tags, base=base, feature=c, n=u['n'],
                         n_strata=u['n_strata'], rho_within=u['rho_within'],
                         lo=lo, hi=hi))
    return rows


@click.command()
@click.argument('outputdir', type=click.Path(path_type=Path))
@click.option('-a', '--aoi', 'aois', multiple=True, default=AOIS,
              show_default=True)
@click.option('--scale', 'k', default=3, show_default=True)
@click.option('--n-boot', default=500, show_default=True)
def main(outputdir, aois, k, n_boot):
    outputdir.mkdir(parents=True, exist_ok=True)
    rows, levels, counts = [], [], []
    key = ['cell_row', 'cell_col']
    for aoi in aois:
        for y in YEARS:
            ds = {s: cells(aoi, k, s, y) for s in SEASONS}
            ds = {s: d for s, d in ds.items() if d is not None}
            click.echo(f'[{aoi} {y}] ' + ', '.join(
                f'{s} {len(d)}' for s, d in ds.items()))
            if 'june' not in ds or len(ds) < 2:
                continue
            common = None
            for d in ds.values():
                common = d[key] if common is None else common.merge(
                    d[key], on=key)
            for s, d in ds.items():
                counts.append(dict(aoi=aoi, year=y, season=s, n=len(d),
                                   n_common=len(common)))
                for cells_, dd in (('all', d), ('common', d.merge(
                        common, on=key))):
                    aso = structure_cells(dd, aoi, k, 'aso')
                    for base, x in (('Env+S', dd), ('Env+S+ASO', aso)):
                        if len(x) < MIN_CELLS:
                            continue
                        rows += direction_rows(
                            x.reset_index(drop=True), n_boot, base, aoi=aoi,
                            year=y, season=s, cells=cells_)
                        r = rows[-len(TRAITS) - 1]
                        click.echo(f'  {s:6s} {cells_:6s} {base:9s} '
                                   f'n={r["n"]:6d} StructC '
                                   f'{r["rho_within"]:+.3f} '
                                   f'[{r["lo"]:+.3f},{r["hi"]:+.3f}]')
                pd.DataFrame(rows).to_csv(outputdir / 'trait_date.csv',
                                          index=False)
            tcols = [f'T_{t}' for t in TRAITS]
            june = ds['june'].merge(common, on=key)[key + tcols]
            for s, d in ds.items():
                dc = d[key + tcols].merge(june, on=key, suffixes=('', '_jun'))
                for t in tcols:
                    levels.append(dict(
                        aoi=aoi, year=y, season=s, trait=t[2:], n=len(dc),
                        mean=dc[t].mean(), june_mean=dc[f'{t}_jun'].mean(),
                        shift_june_sd=(dc[t].mean() - dc[f'{t}_jun'].mean())
                        / dc[f'{t}_jun'].std(),
                        rho_with_june=dc[t].corr(dc[f'{t}_jun'],
                                                 method='spearman')))
            pd.DataFrame(levels).to_csv(outputdir / 'trait_date_levels.csv',
                                        index=False)
            pd.DataFrame(counts).to_csv(outputdir / 'trait_date_cells.csv',
                                        index=False)


if __name__ == '__main__':
    main()
