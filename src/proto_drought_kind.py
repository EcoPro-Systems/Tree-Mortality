#!/usr/bin/env python
"""
How did the 2020-22 drought differ from 2012-16? Predictors only: no
Landsat or response of any AOI is read.

Per 90 m cell (the cells of proto_heldout_strata.elevation_cells: the pilots'
undisturbed forest cells, and the held-out AOIs' conifer test cells), from
the nearest BCMv8 270 m cell (water years) and the nearest ERA5-Land 0.1 deg
cell (calendar months):
- cwd: climatic water deficit (mm);
- pmet: P - AET (mm);
- ppt_pct: precipitation, % of the 1981-2010 normal;
- tmx: BCMv8 annual Tmax (the warmest month's mean daily maximum, deg C);
- swe_apr1: BCMv8 end-of-March snowpack (mm), as April-1 SWE;
- tmax_ws, vpd_ws: ERA5-Land May-Sep mean daily maximum temperature
  (deg C) and afternoon VPD (kPa; es(daily Tmax) - ea(daily mean dewpoint),
  fetch_era5_land_vpd_ee.py).

Anomalies are against 1981-2010 (ppt_pct and swe_apr1 as % of normal) and
averaged over each drought: 2012-16 and its 2014-16 core, and 2020-22. The
cumulative CWD anomaly sums the drought years (as cycle_forcing's
cwd_anom_cum).

Reported:
- drought_kind_summary.csv: median and 5-95% of each anomaly by AOI and
  elevation stratum (the frozen cutpoints of config/heldout_strata.yml for
  held-out AOIs, quartiles of their own cells for the pilots);
- drought_kind_pattern.csv: the per-cell Spearman rho between the two
  droughts' anomalies (is the spatial pattern of forcing similar?);
- drought_kind_elevation.csv: the 2020-22 minus 2012-16 difference by 200 m
  elevation band;
- drought_kind_perunit.csv: at the same annual CWD anomaly, how much hotter
  or more evaporative a 2020-22 year was than a 2012-16 year (OLS of the
  annual anomaly on the CWD anomaly and a drought indicator, per AOI, 5 km
  block bootstrap CI).

    python proto_drought_kind.py $E/hls_results/drought_kind
"""
import click
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pathlib import Path
from pyproj import Transformer
from scipy.stats import spearmanr

import response_common as rc
from proto_aoa import guard
from proto_heldout_strata import (elevation_cells, elevation_stratum,
                                  load_cutpoints)

AOIS = ('neon_soap_teak', 'sierra_nf', 'stanislaus', 'yosemite_rest')
STRATA = Path(__file__).resolve().parents[1] / 'config/heldout_strata.yml'
BCM = rc.E / 'BCMv8'
PCK_ZIP = BCM / 'BCMv8_zip/pck'
PCK_CACHE = BCM / 'BCMv8_pck_mar.nc'
ERA5 = rc.E / 'era5/era5_land_monthly_vpd.nc'
CLIM = (1981, 2010)
DROUGHTS = {'2012-16': (2012, 2016), '2014-16': (2014, 2016),
            '2020-22': (2020, 2022)}
PAIR = ('2012-16', '2020-22')
WARM = (5, 9)  # May-Sep
VARS = ['cwd', 'pmet', 'ppt_pct', 'tmx', 'swe_apr1', 'tmax_ws', 'vpd_ws']
N_BOOT = 500


def pck_zip(year):
    """The zip holding the water year's monthly snowpack grids"""
    for z in sorted(PCK_ZIP.glob('pck_WY*.zip')):
        span = z.stem.split('WY')[1].split('_')
        y0 = int(span[0])
        y1 = (y0 // 100 * 100 + int(span[1])) if len(span) > 1 else y0
        if y0 <= year <= y1:
            return z


def march_pck(years):
    """End-of-March BCMv8 snowpack grids (year, northing, easting), cached
    from the monthly ASCII grids"""
    if PCK_CACHE.exists():
        ds = xr.open_dataset(PCK_CACHE)
        if all(y in ds.year.values for y in years):
            return ds.pck_mar
    ann = xr.open_dataset(BCM / 'BCMv8_annual.nc4')
    out = np.zeros((len(years), ann.sizes['northing'], ann.sizes['easting']),
                   np.int16)
    for i, y in enumerate(years):
        path = f'/vsizip/{pck_zip(y)}/pck{y}mar.asc'
        with rasterio.open(path) as src:
            a = src.read(1)
        out[i] = np.clip(np.where(a < 0, 0, np.rint(a)), 0, 32767)
        click.echo(f'  pck {y}', err=True)
    ds = xr.Dataset({'pck_mar': (('year', 'northing', 'easting'), out)},
                    coords={'year': years, 'northing': ann.northing.values,
                            'easting': ann.easting.values},
                    attrs={'source': 'BCMv8 monthly pck, end of March (mm)'})
    ds.to_netcdf(PCK_CACHE, encoding={'pck_mar': {'zlib': True}})
    return ds.pck_mar


def cell_xy(aoi, d, k):
    transform, _, epsg = rc.aoi_info(aoi)
    x = transform.c + transform.a * (d.cell_col.values * k + k / 2)
    y = transform.f + transform.e * (d.cell_row.values * k + k / 2)
    return x, y, epsg


def bcm_series(d, x, y, epsg, years):
    """Annual BCMv8 values (year x cell) at each cell's nearest BCM cell"""
    ann = xr.open_dataset(BCM / 'BCMv8_annual.nc4')
    bx, by = Transformer.from_crs(f'EPSG:{epsg}', 'EPSG:3310',
                                  always_xy=True).transform(x, y)
    e, n = ann.easting.values, ann.northing.values
    ci = np.rint((bx - e[0]) / (e[1] - e[0])).astype(int)
    ri = np.rint((by - n[0]) / (n[1] - n[0])).astype(int)
    win = dict(easting=slice(ci.min(), ci.max() + 1),
               northing=slice(ri.min(), ri.max() + 1))
    ci, ri = ci - ci.min(), ri - ri.min()
    out = {}
    for v in ('cwd', 'aet', 'ppt', 'tmx'):
        a = ann[v].isel(**win).sel(year=years).values
        out[v] = a[:, ri, ci]
    pck = march_pck(list(range(1981, 2025))).isel(**win).sel(
        year=years).values
    out['pck'] = pck[:, ri, ci].astype(np.float32)
    out['pmet'] = out['ppt'] - out['aet']
    return out


def era5_series(x, y, epsg, years):
    """May-Sep ERA5-Land Tmax and afternoon VPD (year x cell)"""
    ds = xr.open_dataset(ERA5)
    lon, lat = Transformer.from_crs(f'EPSG:{epsg}', 'EPSG:4326',
                                    always_xy=True).transform(x, y)
    la, lo = ds.lat.values, ds.lon.values
    ri = np.rint((lat - la[0]) / (la[1] - la[0])).astype(int)
    ci = np.rint((lon - lo[0]) / (lo[1] - lo[0])).astype(int)
    ws = ds.sel(time=ds.time.dt.month.isin(range(WARM[0], WARM[1] + 1)))
    ws = ws.groupby('time.year').mean().sel(year=years)
    return {'tmax_ws': ws.t2m_max.values[:, ri, ci],
            'vpd_ws': ws.vpd_max.values[:, ri, ci]}


def anomalies(series, years):
    """Annual anomalies against 1981-2010 (year x cell)"""
    yi = np.asarray(years)
    ref = (yi >= CLIM[0]) & (yi <= CLIM[1])
    clim = {v: np.nanmean(a[ref], 0) for v, a in series.items()}
    an = {}
    for v in ('cwd', 'pmet', 'tmx', 'tmax_ws', 'vpd_ws'):
        an[v] = series[v] - clim[v]
    an['ppt_pct'] = 100 * series['ppt'] / clim['ppt']
    with np.errstate(invalid='ignore', divide='ignore'):
        an['swe_apr1'] = np.where(clim['pck'] > 10,
                                  100 * series['pck'] / clim['pck'], np.nan)
    return an, clim


def drought_table(d, an, years):
    yi = np.asarray(years)
    for name, (y0, y1) in DROUGHTS.items():
        m = (yi >= y0) & (yi <= y1)
        for v in VARS:
            d[f'{v}@{name}'] = np.nanmean(an[v][m], 0)
        d[f'cwd_cum@{name}'] = np.nansum(an['cwd'][m], 0)
    return d


def strata_of(aoi, d):
    if aoi in rc.HELD_OUT:
        cuts = load_cutpoints(STRATA, aoi)
        label = 'frozen'
    else:
        cuts = [float(np.quantile(d.elevation, q)) for q in (.25, .5, .75)]
        label = 'own quartiles'
    return elevation_stratum(d.elevation.values, cuts), label


def summary_rows(aoi, d, strata, label):
    rows = []
    cols = [c for c in d if '@' in c]
    groups = [('all', np.ones(len(d), bool))] + [
        (f'q{g + 1}', strata == g) for g in range(4)]
    for g, m in groups:
        for c in cols:
            v, dr = c.split('@')
            a = d.loc[m, c].dropna()
            if not len(a):
                continue
            rows.append(dict(aoi=aoi, stratum=g, strata=label, variable=v,
                             drought=dr, n=len(a), median=a.median(),
                             p05=a.quantile(.05), p95=a.quantile(.95)))
    return rows


def pattern_rows(aoi, d):
    rows = []
    for v in VARS + ['cwd_cum']:
        a, b = d[f'{v}@{PAIR[0]}'], d[f'{v}@{PAIR[1]}']
        ok = a.notna() & b.notna()
        if ok.sum() < 30:
            continue
        rows.append(dict(aoi=aoi, variable=v, n=int(ok.sum()),
                         rho=spearmanr(a[ok], b[ok])[0],
                         rho_core=spearmanr(d.loc[ok, f'{v}@2014-16'],
                                            b[ok])[0]
                         if v != 'cwd_cum' else np.nan,
                         rho_diff_elev=spearmanr(b[ok] - a[ok],
                                                 d.elevation[ok])[0]))
    return rows


def elevation_rows(aoi, d):
    band = (d.elevation // 200 * 200).astype(int)
    rows = []
    for v in VARS + ['cwd_cum']:
        diff = d[f'{v}@{PAIR[1]}'] - d[f'{v}@{PAIR[0]}']
        for b, g in diff.groupby(band):
            g = g.dropna()
            if len(g) >= 30:
                rows.append(dict(aoi=aoi, variable=v, band_m=b, n=len(g),
                                 diff_median=g.median(),
                                 first=d.loc[g.index, f'{v}@{PAIR[0]}']
                                 .median(),
                                 second=d.loc[g.index, f'{v}@{PAIR[1]}']
                                 .median()))
    return rows


def perunit_rows(aoi, d, an, years, seed=0):
    """OLS of annual Tmax/VPD anomalies on the annual CWD anomaly plus a
    2020-22 indicator, pooled over cells and drought years"""
    yi = np.asarray(years)
    m1 = (yi >= 2012) & (yi <= 2016)
    m2 = (yi >= 2020) & (yi <= 2022)
    rows = []
    blocks = d.block5000.values
    ub = np.unique(blocks)
    rng = np.random.default_rng(seed)
    for v in ('tmx', 'tmax_ws', 'vpd_ws'):
        def fit(idx):
            x = np.concatenate([an['cwd'][m1][:, idx].ravel(),
                                an['cwd'][m2][:, idx].ravel()])
            z = np.concatenate([np.zeros(m1.sum() * len(idx)),
                                np.ones(m2.sum() * len(idx))])
            y = np.concatenate([an[v][m1][:, idx].ravel(),
                                an[v][m2][:, idx].ravel()])
            ok = np.isfinite(x) & np.isfinite(y)
            X = np.column_stack([np.ones(ok.sum()), x[ok] / 100, z[ok]])
            return np.linalg.lstsq(X, y[ok], rcond=None)[0]
        b = fit(np.arange(len(d)))
        boot = []
        pos = {u: np.flatnonzero(blocks == u) for u in ub}
        for _ in range(N_BOOT):
            pick = rng.choice(ub, len(ub))
            boot.append(fit(np.concatenate([pos[u] for u in pick]))[2])
        lo, hi = np.quantile(boot, [.025, .975])
        rows.append(dict(aoi=aoi, variable=v, n_cells=len(d),
                         per_100mm_cwd=b[1], second_drought=b[2],
                         ci_lo=lo, ci_hi=hi))
    return rows


@click.command()
@click.argument('outputdir', type=click.Path(path_type=Path))
@click.option('-a', '--aoi', 'aois', multiple=True, default=AOIS,
              show_default=True)
@click.option('-k', default=3, show_default=True)
def main(outputdir, aois, k):
    outputdir.mkdir(parents=True, exist_ok=True)
    years = list(range(CLIM[0], 2023))
    opened = set()
    summ, patt, elev, unit, cells = [], [], [], [], []
    with guard(opened):
        for aoi in aois:
            d = elevation_cells(aoi, k, conifer=aoi in rc.HELD_OUT)
            x, y, epsg = cell_xy(aoi, d, k)
            series = bcm_series(d, x, y, epsg, years)
            series.update(era5_series(x, y, epsg, years))
            an, _ = anomalies(series, years)
            d = drought_table(d, an, years)
            strata, label = strata_of(aoi, d)
            click.echo(f'[{aoi}] {len(d)} cells')
            summ += summary_rows(aoi, d, strata, label)
            patt += pattern_rows(aoi, d)
            elev += elevation_rows(aoi, d)
            unit += perunit_rows(aoi, d, an, years)
            cells.append(d.assign(aoi=aoi, stratum=strata + 1,
                                  northing=y, easting=x))
    pd.DataFrame(summ).to_csv(outputdir / 'drought_kind_summary.csv',
                              index=False)
    pd.DataFrame(patt).to_csv(outputdir / 'drought_kind_pattern.csv',
                              index=False)
    pd.DataFrame(elev).to_csv(outputdir / 'drought_kind_elevation.csv',
                              index=False)
    pd.DataFrame(unit).to_csv(outputdir / 'drought_kind_perunit.csv',
                              index=False)
    pooled = pd.concat(cells, ignore_index=True)
    keep = ['aoi', 'cell_row', 'cell_col', 'elevation', 'stratum'] + [
        c for c in pooled if '@' in c]
    pooled[keep].to_csv(outputdir / 'drought_kind_cells.csv.gz', index=False)
    patt_all = pattern_rows('pooled', pooled)
    pd.DataFrame(patt + patt_all).to_csv(
        outputdir / 'drought_kind_pattern.csv', index=False)
    (outputdir / 'drought_kind_inputs.txt').write_text(
        '\n'.join(sorted(opened)) + '\n')
    click.echo(pd.DataFrame(patt + patt_all).round(3).to_string())
    click.echo(pd.DataFrame(unit).round(3).to_string())


if __name__ == '__main__':
    main()
