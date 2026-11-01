#!/usr/bin/env python
"""
Maps of the cycle-1 drought response metrics (Landsat 7; baseline 2008-11,
drought 2014-16, post 2017-19): resistance, recovery and resilience of
Jul-Sep NDMI and NIRv, per cell, from the metrics tables written by
proto_response_metrics.py.

Cells are placed on the AOI's env grid (k x k blocks of 30 m pixels, edges
trimmed, as in response_common.cell_table). Cells without a metric are
non-forest, burned or harvested (response_common.undisturbed), or lack
Landsat data in some year.

Outputs:
- maps_<index>_<scale>m.png: AOIs x metrics. Diverging colours centred on
  no change: 0 for NDMI (differences), 1 for NIRv (ratios); symmetric
  limits per metric from the 98th percentile of |value - centre| pooled
  over the AOIs, so the AOIs share a colour scale.
- <aoi>_<scale>m_cycle1.tif: one band per index x metric, in the AOI's UTM
  CRS.

    python proto_response_maps.py $E/hls_results/response_maps \
        -a neon_soap_teak -a sierra_nf -a stanislaus
"""
import click
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

import response_common as rc

INDICES = ['ndmi', 'nirv']
METRICS = ['resistance', 'recovery', 'resilience']
CENTRE = {'ndmi': 0.0, 'nirv': 1.0}
RESULTS = {'neon_soap_teak': 'response', 'sierra_nf': 'response_sierra',
           'stanislaus': 'response_stanislaus'}
LABEL = {'resistance': 'resistance (2014-16 vs 2008-11)',
         'recovery': 'recovery (2017-19 vs 2014-16)',
         'resilience': 'resilience (2017-19 vs 2008-11)'}


def cell_grid(aoi, k):
    """Shape, transform and CRS of the k x k cell grid of an AOI"""
    env = rc.open_env(aoi)
    ny, nx = env.sizes['y'] // k, env.sizes['x'] // k
    t = Affine(*env.attrs['transform'][:6])
    return (ny, nx), t * Affine.scale(k), env.attrs['crs']


def rasterize(d, shape, col):
    img = np.full(shape, np.nan, np.float32)
    img[d.cell_row.values, d.cell_col.values] = d[col].values
    return img


def write_tif(path, layers, transform, crs):
    names = list(layers)
    shape = layers[names[0]].shape
    with rasterio.open(path, 'w', driver='GTiff', height=shape[0],
                       width=shape[1], count=len(names), dtype='float32',
                       crs=crs, transform=transform, nodata=np.nan,
                       compress='deflate') as dst:
        for i, n in enumerate(names, 1):
            dst.write(layers[n], i)
            dst.set_band_description(i, n)


def fig_maps(maps, index, scale_m, path):
    """maps: {aoi: (layers, transform, crs)}"""
    aois = list(maps)
    lim = {}
    for m in METRICS:
        v = np.concatenate([maps[a][0][f'{index}_{m}'].ravel()
                            for a in aois])
        lim[m] = np.nanpercentile(np.abs(v - CENTRE[index]), 98)
    widths = [maps[a][0][f'{index}_{METRICS[0]}'].shape[1] for a in aois]
    heights = [maps[a][0][f'{index}_{METRICS[0]}'].shape[0] for a in aois]
    fig, axes = plt.subplots(len(aois), len(METRICS), squeeze=False,
                             figsize=(4.2 * len(METRICS),
                                      4.2 * sum(h / w for h, w in
                                                zip(heights, widths)) + 1.2),
                             height_ratios=[h / w for h, w in
                                            zip(heights, widths)],
                             layout='constrained')
    cmap = plt.get_cmap('RdBu').copy()
    cmap.set_bad('0.85')
    kind = 'ratio' if index == 'nirv' else 'difference'
    for i, a in enumerate(aois):
        layers, t, crs = maps[a]
        for j, m in enumerate(METRICS):
            img = layers[f'{index}_{m}']
            ny, nx = img.shape
            ext = np.array([t.c, t.c + nx * t.a, t.f + ny * t.e, t.f]) / 1000
            ax = axes[i, j]
            im = ax.imshow(img, cmap=cmap, extent=ext,
                           vmin=CENTRE[index] - lim[m],
                           vmax=CENTRE[index] + lim[m],
                           interpolation='nearest')
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(f'{index.upper()} {LABEL[m]}', fontsize=9)
            if j == 0:
                ax.set_ylabel(f'{a}\n{crs} northing (km)', fontsize=8)
            if i == len(aois) - 1:
                ax.set_xlabel('easting (km)', fontsize=8)
            if i == len(aois) - 1:
                fig.colorbar(im, ax=axes[:, j], orientation='horizontal',
                             shrink=0.8, label=f'{m} ({kind}; no change = '
                                   f'{CENTRE[index]:g})')
    fig.suptitle(f'Cycle-1 drought response, Landsat 7 Jul-Sep {index.upper()}'
                 f', {scale_m} m cells (grey: non-forest, disturbed or '
                 f'no data)', fontsize=10)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


@click.command()
@click.argument('outputdir', type=click.Path(path_type=Path))
@click.option('-a', '--aoi', 'aois', multiple=True, required=True)
@click.option('--scale', default=3, show_default=True,
              help='Cell size in 30 m pixels')
@click.option('--results-dir', 'results', multiple=True,
              help='aoi=dir under hls_results holding metrics_<aoi>_*.csv '
                   '(default: the proto_response_metrics.py runs)')
def main(outputdir, aois, scale, results):
    outputdir.mkdir(parents=True, exist_ok=True)
    dirs = dict(RESULTS, **dict(r.split('=', 1) for r in results))
    scale_m = rc.RES * scale
    cols = [f'{v}_{m}' for v in INDICES for m in METRICS]
    maps = {}
    for a in aois:
        d = pd.read_csv(rc.E / 'hls_results' / dirs[a] /
                        f'metrics_{a}_{scale_m}m.csv',
                        usecols=['cell_row', 'cell_col'] + cols)
        shape, t, crs = cell_grid(a, scale)
        layers = {c: rasterize(d, shape, c) for c in cols}
        write_tif(outputdir / f'{a}_{scale_m}m_cycle1.tif', layers, t, crs)
        maps[a] = (layers, t, crs)
        click.echo(f'[{a} {scale_m} m] {len(d)} cells; ' + ', '.join(
            f'{c} median {np.nanmedian(layers[c]):.3f}' for c in cols))
    for v in INDICES:
        fig_maps(maps, v, scale_m, outputdir / f'maps_{v}_{scale_m}m.png')


if __name__ == '__main__':
    main()
