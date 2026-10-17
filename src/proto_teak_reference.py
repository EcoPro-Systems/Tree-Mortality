#!/usr/bin/env python
"""
How much did the trees at NEON TEAK die in 2014-17? The two tree-mortality
products (Hemming-Schroeder et al. 2023, "HS"; Stovall, Shugart & Yang
2019) agree at SOAP and not at TEAK, where Stovall's cohort mortality by
2016 is more than double HS's by 2017 (docs/drought_response.md §41). HS
themselves report 33% vs 40% (HS vs Stovall) in the overlap of the two
studies (HS p.12). This script asks whether the definitions explain the
difference, and adds two independent references.

1. Definition check (tree-weighted fractions, by site and pooled):
   a. HS's own comparison (their Table S3 layout): Stovall `dead` (any year
      2009-16, all trees) inside the HS study region vs the HS 2017 label of
      the matched trees (dead in 2017, including trees already dead in
      2013);
   b. the same two labels on matched trees only;
   c. matched trees, cohort definitions: Stovall alive through 2012 and dead
      in 2014/2016; HS live in 2013 and dead in 2017 (HS-17), and the cohort
      used everywhere else (live 2013, same status 2017 and 2018: HS-A);
   d. each product's own cohort trees over the overlap domain (30 m pixels
      with trees in both products), without matching; and outside the
      NAIP 2016 flight-line mask (stovall_check/flightline_mask.tif);
   e. the 90 m cells of §41 (stovall_check/stovall_neon_soap_teak_90m.csv):
      the mean of cell fractions and the pooled Σdied / Σn.
   Matching follows §41 (tree_matches.parquet: nearest HS 2017 treetop,
   inside its 2013 crown).

2. AVIRIS-C reference (pixel level; 30 m canopy water from ORNL DAAC 2391,
   wdts/neon_soap_teak_cwc.nc). Paz-Kagan et al. (2017) mapped dead or
   highly stressed crowns as low canopy water together with low greenness.
   AVIRIS-C pixels (15 m, aggregated to 30 m) do not resolve crowns, so each
   30 m pixel is classed as dead/grey in year y (2016 for Stovall, 2017 for
   HS) when it lost canopy water and greenness since June 2013:
       ewt980_2013 - ewt980_y >= a  and  ndvi_2013 - ndvi_y >= b
   or, absolute form, ewt980_y <= c and ndvi_y <= d. The thresholds are
   chosen on SOAP alone, where the two products agree, to maximize the
   Spearman ρ of the cell dead-pixel fraction with the mean of the two
   cohort fractions (90 m cells outside the mask with both). They are then
   applied unchanged at TEAK. A threshold-free form is the cell mean of
   the canopy-water drop. Level: a linear map from the dead-pixel fraction
   to each product's fraction, fitted on SOAP, predicts TEAK's mean.

3. Cheng et al. (2024) NAIP dead crowns (hls_results/cheng_naip_neon/,
   proto_cheng_naip_inference.py on NAIP 2016 and 2018 chips): dead crowns
   per HS 2013 live tree in each 90 m cell, chips deduplicated by keeping
   each crown only in the chip whose centre is nearest. NAIP 2016 against
   Stovall and 2018 against HS, outside the flight-line mask.

ρ and level differences carry 1 km block-bootstrap 95% CIs (§41).

Each reference is compared with each product on that product's own cells
and on the cells with both products (outside the flight-line mask).

Outputs (OUTPUTDIR): definition.csv, aviris_calibration.csv,
reference_agreement.csv, reference_level.csv, cells_90m.csv.

    python proto_teak_reference.py $E/hls_results/teak_reference
"""
import glob
import time
import click
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pathlib import Path
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import response_common as rc
from proto_predisposition_neon import load_trees, pixel_index
from proto_stovall_check import (AOI, SITE_X, load_stovall, counts,
                                 boot_stats)
from proto_trait_dynamics import MIN_TREES

SC = rc.E / 'hls_results/stovall_check'
CHENG = rc.E / 'hls_results/cheng_naip_neon'
SITES = ('SOAP', 'TEAK')
K = 3
MIN_AV_PX = 5  # AVIRIS-valid 30 m pixels per 90 m cell
# pixel rule grids (chosen on SOAP)
DROP_EWT = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12)  # cm
DROP_NDVI = (0.0, 0.03, 0.06, 0.10, 0.15)
ABS_EWT = (0.04, 0.06, 0.08, 0.10, 0.12)  # cm
ABS_NDVI = (0.45, 0.50, 0.55, 0.60, 0.65)
PRODUCT_YEAR = {'stov_frac': 2016, 'mort_frac': 2017}


def site_of(x):
    return np.where(np.asarray(x) < SITE_X, 'SOAP', 'TEAK')


def frac_rows(label, s, died, extra=None):
    """Tree-weighted died fraction per site and pooled"""
    rows = []
    for site in SITES + ('both',):
        m = np.ones(len(s), bool) if site == 'both' else s == site
        rows.append(dict(definition=label, site=site, n=int(m.sum()),
                         frac=float(np.mean(died[m])) if m.any() else np.nan,
                         **(extra or {})))
    return rows


def definition_check(transform, shape):
    m = pd.read_parquet(SC / 'tree_matches.parquet')
    hs = load_trees(rc.E / 'hemming_schroeder2023')
    hs = hs[hs.x.notna()]
    hs['site_x'] = site_of(hs.x)
    j = hs.reindex(m.hs_treeID.values)
    m['hs_live2013'] = j.live2013.values
    rows = []
    # a. HS Table S3 layout: all Stovall trees in the HS region vs the HS
    # 2017 label of matched trees
    r = m[m.in_hs_region]
    mt = r.contain & r.hs_live2017.notna()
    for prod, s, died in (
            ('Stovall', r.site.values, r.dead.values == 1),
            ('HS', r.site.values[mt], r.hs_live2017.values[mt] == 0)):
        rows += frac_rows('a. HS comparison: Stovall all trees, HS 2017 '
                          'label of matched trees', s, died,
                          dict(product=prod))
    # b. the same labels, matched trees only
    for prod, died in (('Stovall', r.dead.values[mt] == 1),
                       ('HS', r.hs_live2017.values[mt] == 0)):
        rows += frac_rows('b. matched trees, as published', r.site.values[mt],
                          died, dict(product=prod))
    # c. matched trees, cohort definitions
    c = m[m.contain & m.st_cohort & (m.hs_live2013 == 1)
          & m.hs_live2017.notna()]
    for mask in ('none', 'flightline'):
        cc = c if mask == 'none' else c[~c.oblique]
        rows += frac_rows('c. matched cohort trees', cc.site.values,
                          cc.st_died.values, dict(product='Stovall',
                                                  mask=mask))
        rows += frac_rows('c. matched cohort trees', cc.site.values,
                          cc.hs_live2017.values == 0,
                          dict(product='HS-17', mask=mask))
        ca = cc[cc.hs_cohort]
        rows += frac_rows('c. matched cohort trees (HS-A subset)',
                          ca.site.values, ca.st_died.values,
                          dict(product='Stovall', mask=mask))
        rows += frac_rows('c. matched cohort trees (HS-A subset)',
                          ca.site.values, ca.hs_died.values,
                          dict(product='HS-A', mask=mask))
    # d. own cohorts over the overlap domain (pixels with trees in both)
    st = load_stovall()
    st_all = counts(st, transform, shape)
    hs_all = counts(hs, transform, shape)
    both = (st_all > 0) & (hs_all > 0)
    with rasterio.open(SC / 'flightline_mask.tif') as f:
        oblique = f.read(1).astype(bool)

    def in_domain(df, mask):
        row, col = pixel_index(df, transform, shape)
        ok = row >= 0
        keep = np.zeros(len(df), bool)
        keep[ok] = both[row[ok], col[ok]]
        if mask == 'flightline':
            keep[ok] &= ~oblique[row[ok], col[ok]]
        return keep

    stc = st[st.cohort]
    h17 = hs[(hs.live2013 == 1) & hs.live2017.notna()]
    ha = hs[(hs.live2013 == 1) & (hs.live2017 == hs.live2018)
            & hs.live2017.notna()]
    for mask in ('none', 'flightline'):
        k = in_domain(stc, mask)
        rows += frac_rows('d. own cohort trees, overlap domain',
                          stc.site.values[k], stc.died.values[k],
                          dict(product='Stovall', mask=mask))
        k = in_domain(h17, mask)
        rows += frac_rows('d. own cohort trees, overlap domain',
                          h17.site_x.values[k], h17.live2017.values[k] == 0,
                          dict(product='HS-17', mask=mask))
        k = in_domain(ha, mask)
        rows += frac_rows('d. own cohort trees, overlap domain',
                          ha.site_x.values[k], ha.live2017.values[k] == 0,
                          dict(product='HS-A', mask=mask))
    # e. 90 m cells of §41 (HS-A cohort, undisturbed forest, >= 5 trees)
    d = pd.read_csv(SC / f'stovall_{AOI}_90m.csv')
    for mask in ('none', 'flightline'):
        dd = d if mask == 'none' else d[(d.oblique_frac == 0)
                                        & (d.q_frac == 1)]
        dd = dd[dd.stov_frac.notna() & dd.mort_frac.notna()]
        for site in SITES + ('both',):
            g = dd if site == 'both' else dd[dd.site == site]
            for prod, f, n in (('Stovall', 'stov_frac', 'stov_n'),
                               ('HS-A', 'mort_frac', 'mort_n')):
                rows.append(dict(
                    definition='e. 90 m cells, mean of cell fractions',
                    site=site, n=len(g), frac=g[f].mean(), product=prod,
                    mask=mask))
                rows.append(dict(
                    definition='e. 90 m cells, Σdied / Σn', site=site,
                    n=int(g[n].sum()),
                    frac=(g[f] * g[n]).sum() / g[n].sum(), product=prod,
                    mask=mask))
    out = pd.DataFrame(rows)
    out['mask'] = out['mask'].fillna('none')
    return out


def aviris_layers():
    cwc = xr.open_dataset(rc.E / 'wdts' / f'{AOI}_cwc.nc')
    e13 = cwc.ewt980.sel(year=2013).values
    n13 = cwc.ndvi.sel(year=2013).values
    lay = {}
    for y in (2016, 2017):
        e = cwc.ewt980.sel(year=y).values
        n = cwc.ndvi.sel(year=y).values
        lay[y] = dict(ewt=e, ndvi=n, dewt=e13 - e, dndvi=n13 - n,
                      ok=np.isfinite(e) & np.isfinite(n) & np.isfinite(e13)
                      & np.isfinite(n13))
    return lay


def rules():
    for a in DROP_EWT:
        for b in DROP_NDVI:
            yield f'drop ewt>={a:.2f} & ndvi>={b:.2f}', \
                lambda L, a=a, b=b: (L['dewt'] >= a) & (L['dndvi'] >= b)
    for c in ABS_EWT:
        for dd in ABS_NDVI:
            yield f'ewt<={c:.2f} & ndvi<={dd:.2f}', \
                lambda L, c=c, dd=dd: (L['ewt'] <= c) & (L['ndvi'] <= dd)


def cell_frac(L, cls, valid):
    """90 m cell fraction of AVIRIS-valid pixels in the class, and the
    count of AVIRIS-valid pixels"""
    ok = valid & L['ok']
    a = np.where(ok, cls.astype(np.float32), np.nan)
    d = rc.cell_table({'f': a, 'n': ok.astype(np.float32)}, valid, K)
    d['n'] = d.n * d.n_px
    d.loc[d.n < MIN_AV_PX, 'f'] = np.nan
    return d[['cell_row', 'cell_col', 'f']]


def chip_bounds(path, tries=5):
    """A chip's bounds, retrying transient read errors on the data drive"""
    for i in range(tries):
        try:
            with rasterio.open(path) as r:
                return tuple(r.bounds)
        except rasterio.errors.RasterioIOError:
            if i == tries - 1:
                raise
            time.sleep(1 + i)


def cheng_cells(transform, shape, valid, hs):
    """Dead crowns per HS 2013 live tree, per 90 m cell, NAIP 2016 and
    2018"""
    tf = Transformer.from_crs('EPSG:26911', 'EPSG:32611', always_xy=True)
    live = hs[hs.live2013 == 1]
    trees = counts(live, transform, shape)
    out = None
    for year in (2016, 2018):
        files = sorted(glob.glob(str(CHENG / str(year) / '*_energy.tif')))
        bounds = [chip_bounds(f) for f in files]
        b = np.array(bounds)
        ctr = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]
        tree = cKDTree(ctr)
        frames = []
        for i, f in enumerate(files):
            c = pd.read_csv(f.replace('_energy.tif', '_crowns.csv'))
            if not len(c):
                continue
            own = tree.query(np.c_[c.x, c.y])[1] == i
            frames.append(c[own])
        cr = pd.concat(frames, ignore_index=True)
        cr['x'], cr['y'] = tf.transform(cr.x.values, cr.y.values)
        # coverage: 30 m pixel centres inside any chip
        xs = transform.c + transform.a * (np.arange(shape[1]) + 0.5)
        ys = transform.f + transform.e * (np.arange(shape[0]) + 0.5)
        cov = np.zeros(shape, bool)
        bx0, by0 = tf.transform(b[:, 0], b[:, 1])
        bx1, by1 = tf.transform(b[:, 2], b[:, 3])
        for x0, y0, x1, y1 in zip(bx0, by0, bx1, by1):
            ci = (xs >= x0) & (xs < x1)
            ri = (ys >= y0) & (ys < y1)
            cov[np.ix_(ri, ci)] = True
        dead = counts(cr, transform, shape)
        area = counts(cr, transform, shape, cr.area_m2)
        d = rc.cell_table({f'cheng_dead{year}': dead, f'trees{year}': trees,
                           f'cheng_area{year}': area / 900.0},
                          valid & cov, K)
        d[f'cheng_frac{year}'] = d[f'cheng_dead{year}'] / d[f'trees{year}']
        n = d[f'trees{year}'] * d.n_px
        d.loc[~(n >= MIN_TREES), f'cheng_frac{year}'] = np.nan
        click.echo(f'Cheng {year}: {len(files)} chips, {len(cr)} crowns '
                   f'after deduplication, {d[f"cheng_frac{year}"].notna().sum()}'
                   f' cells')
        d = d[['cell_row', 'cell_col', f'cheng_frac{year}',
               f'cheng_area{year}']]
        out = d if out is None else out.merge(d, on=['cell_row', 'cell_col'],
                                              how='outer')
    return out


def agree_rows(d, a, b, label, n_boot, **tags):
    rows = []
    for site in SITES:
        g = d[(d.site == site) & d[a].notna() & d[b].notna()]
        if len(g) < 50:
            continue
        est, lo, hi = boot_stats(g[a].values, g[b].values,
                                 g.block1000.values, n_boot)
        rows.append(dict(reference=label, product=b, site=site, n=len(g),
                         mean_ref=g[a].mean(), mean_product=g[b].mean(),
                         rho=est[0], rho_lo=lo[0], rho_hi=hi[0], **tags))
        click.echo(f'  {label:42s} vs {b:9s} {site} {tags.get("cells", "")}'
                   f' n={len(g):5d} '
                   f'ρ={est[0]:+.2f} [{lo[0]:+.2f},{hi[0]:+.2f}]')
    return rows


@click.command()
@click.argument('outputdir', type=click.Path(path_type=Path))
@click.option('--n-boot', default=1000, show_default=True)
@click.option('--skip-cheng', is_flag=True)
def main(outputdir, n_boot, skip_cheng):
    outputdir.mkdir(parents=True, exist_ok=True)
    transform, shape, _ = rc.aoi_info(AOI)

    click.echo('1. definition check')
    df = definition_check(transform, shape)
    df.to_csv(outputdir / 'definition.csv', index=False)
    with pd.option_context('display.width', 200, 'display.max_rows', 500):
        click.echo(df.pivot_table(index=['definition', 'mask', 'product'],
                                  columns='site', values='frac')
                   .round(3).to_string())

    click.echo('2. AVIRIS-C reference')
    valid = rc.undisturbed(rc.open_env(AOI), 2019)
    d = pd.read_csv(SC / f'stovall_{AOI}_90m.csv')
    d['outside'] = (d.oblique_frac == 0) & (d.q_frac == 1)
    d['agreed'] = d[['stov_frac', 'mort_frac']].mean(axis=1, skipna=False)
    key = ['cell_row', 'cell_col']
    L = aviris_layers()
    cal = []
    best = {}
    for y in (2016, 2017):
        for name, fn in rules():
            c = cell_frac(L[y], fn(L[y]), valid).merge(d, on=key)
            g = c[(c.site == 'SOAP') & c.outside & c.f.notna()
                  & c.agreed.notna()]
            rho = spearmanr(g.f, g.agreed)[0]
            t = c[(c.site == 'TEAK') & c.outside & c.f.notna()]
            cal.append(dict(year=y, rule=name, n_soap=len(g), rho_soap=rho,
                            soap_dead_px=g.f.mean(), teak_dead_px=t.f.mean()))
        cy = pd.DataFrame([r for r in cal if r['year'] == y])
        best[y] = cy.loc[cy.rho_soap.idxmax(), 'rule']
        click.echo(f'  {y}: best SOAP rule {best[y]} '
                   f'(ρ {cy.rho_soap.max():.3f} on {cy.n_soap.iloc[0]} cells)')
    pd.DataFrame(cal).to_csv(outputdir / 'aviris_calibration.csv',
                             index=False)
    fns = dict(rules())
    for y in (2016, 2017):
        c = cell_frac(L[y], fns[best[y]](L[y]), valid).rename(
            columns={'f': f'av_dead{y}'})
        d = d.merge(c, on=key, how='left')
        ok = valid & L[y]['ok']
        drop = rc.cell_table({f'av_dewt{y}': np.where(ok, L[y]['dewt'],
                                                      np.nan),
                              'n': ok.astype(np.float32)}, valid, K)
        drop.loc[drop.n * drop.n_px < MIN_AV_PX, f'av_dewt{y}'] = np.nan
        d = d.merge(drop[key + [f'av_dewt{y}']], on=key, how='left')
    if not skip_cheng:
        click.echo('3. Cheng NAIP dead crowns')
        hs = load_trees(rc.E / 'hemming_schroeder2023')
        hs = hs[hs.x.notna()]
        d = d.merge(cheng_cells(transform, shape, valid, hs), on=key,
                    how='left')
    d.to_csv(outputdir / 'cells_90m.csv', index=False)

    # each product on its own cells, and both on the cells with both
    o = d[d.outside]
    cellsets = {'own': o, 'common': o[o.stov_frac.notna()
                                      & o.mort_frac.notna()]}
    rows = []
    for cs, oc in cellsets.items():
        for prod, y in PRODUCT_YEAR.items():
            for yy in (y, 2016 if y == 2017 else 2017):
                tag = 'matched year' if yy == y else 'other year'
                rows += agree_rows(oc, f'av_dead{yy}', prod,
                                   f'AVIRIS dead/grey px {yy} ({best[yy]})',
                                   n_boot, year=yy, form='rule', timing=tag,
                                   cells=cs)
                rows += agree_rows(oc, f'av_dewt{yy}', prod,
                                   f'AVIRIS canopy-water drop 2013-{yy}',
                                   n_boot, year=yy, form='drop', timing=tag,
                                   cells=cs)
        if not skip_cheng:
            for prod, y in (('stov_frac', 2016), ('mort_frac', 2018)):
                for yy in (2016, 2018):
                    rows += agree_rows(
                        oc, f'cheng_frac{yy}', prod,
                        f'Cheng NAIP {yy} dead crowns per tree', n_boot,
                        year=yy, form='cheng', cells=cs,
                        timing='matched year' if yy == y else 'other year')
    ag = pd.DataFrame(rows)
    ag.to_csv(outputdir / 'reference_agreement.csv', index=False)

    # level: linear map from the reference to each product, fitted on SOAP
    # and applied at TEAK; and the TEAK/SOAP ratio of the reference itself
    refs = {'stov_frac': ['av_dead2016', 'av_dewt2016'],
            'mort_frac': ['av_dead2017', 'av_dewt2017', 'av_dead2016',
                          'av_dewt2016']}
    if not skip_cheng:
        refs['stov_frac'].append('cheng_frac2016')
        refs['mort_frac'].append('cheng_frac2018')
    lv = []
    for cs, oc in cellsets.items():
        for prod, xs in refs.items():
            for x in xs:
                g = oc[oc[x].notna() & oc[prod].notna()]
                sp, t = g[g.site == 'SOAP'], g[g.site == 'TEAK']
                if len(sp) < 50 or len(t) < 50:
                    continue
                b, a = np.polyfit(sp[x], sp[prod], 1)
                lv.append(dict(
                    cells=cs, product=prod, reference=x, n_soap=len(sp),
                    n_teak=len(t), soap_obs=sp[prod].mean(),
                    teak_obs=t[prod].mean(),
                    teak_pred=float(np.clip(a + b * t[x], 0, 1).mean()),
                    soap_ref=sp[x].mean(), teak_ref=t[x].mean(),
                    ref_ratio_teak_soap=t[x].mean() / sp[x].mean(),
                    product_ratio_teak_soap=t[prod].mean() / sp[prod].mean()))
    lv = pd.DataFrame(lv)
    lv.to_csv(outputdir / 'reference_level.csv', index=False)
    with pd.option_context('display.width', 250):
        click.echo(lv.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
