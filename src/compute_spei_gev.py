#!/usr/bin/env python
"""
SPEI1-6 of the BCMv8 water-year water balance (PPT - PET) from a
generalized extreme value distribution fitted by L-moments to each cell's
1980-2005 reference (append_climate_indexes.gev_si; docs/drought_response.md
§54). The reference is fixed, so later or forecast years are standardized
with the stored parameters (gev_xi, gev_alpha, gev_k per span) and
append_climate_indexes.gev_z, without refitting.

Output: <outputfile> with SPEI<span>(year, northing, easting) for the focal
years and gev_{xi,alpha,k}<span>(northing, easting).

    python compute_spei_gev.py $E/BCMv8/BCMv8_annual.nc4 \\
        $E/BCMv8/BCMv8_spei_gev.nc4
"""
import click
import numpy as np
import xarray as xr
from pathlib import Path

from append_climate_indexes import P_CLIP, gev_lmoments, gev_z

ROWS = 256


@click.command()
@click.argument('inputfile', type=click.Path(path_type=Path, exists=True))
@click.argument('outputfile', type=click.Path(path_type=Path))
@click.option('--reference', nargs=2, type=int, default=(1980, 2005),
              show_default=True)
@click.option('--focal', nargs=2, type=int, default=(2006, 2024),
              show_default=True)
@click.option('--spans', default='1,2,3,4,5,6', show_default=True)
def main(inputfile, outputfile, reference, focal, spans):
    spans = [int(s) for s in spans.split(',')]
    ds = xr.open_dataset(inputfile)
    years = ds.year.values
    ref = (years >= reference[0]) & (years <= reference[1])
    foc = (years >= focal[0]) & (years <= focal[1])
    ny, nx = ds.sizes['northing'], ds.sizes['easting']
    out = {f'SPEI{s}': np.full((foc.sum(), ny, nx), np.nan, np.float32)
           for s in spans}
    par = {f'gev_{p}{s}': np.full((ny, nx), np.nan, np.float32)
           for s in spans for p in ('xi', 'alpha', 'k')}
    clipped = {s: 0 for s in spans}
    for r0 in range(0, ny, ROWS):
        sub = ds[['ppt', 'pet']].isel(northing=slice(r0, r0 + ROWS)).load()
        wb = (sub.ppt - sub.pet).transpose('northing', 'easting', 'year')
        for s in spans:
            w = wb.rolling(year=s).sum().values  # first s - 1 years NaN
            xi, a, k = gev_lmoments(w[..., ref])
            z = gev_z(w[..., foc], xi, a, k)
            clipped[s] += int((np.abs(z) >= 6.36).sum())
            out[f'SPEI{s}'][:, r0:r0 + ROWS] = np.moveaxis(z, -1, 0)
            for p, v in zip(('xi', 'alpha', 'k'), (xi, a, k)):
                par[f'gev_{p}{s}'][r0:r0 + ROWS] = v[..., 0]
        click.echo(f'rows {r0}-{min(r0 + ROWS, ny)} of {ny}', err=True)
    res = xr.Dataset(
        {**{v: (('year', 'northing', 'easting'), a) for v, a in out.items()},
         **{v: (('northing', 'easting'), a) for v, a in par.items()}},
        coords={'year': years[foc], 'northing': ds.northing.values,
                'easting': ds.easting.values},
        attrs={'source': str(inputfile.name),
               'index': 'SPEI of water-year PPT - PET summed over <span> '
                        'years',
               'distribution': 'GEV fitted by L-moments (Hosking & Wallis '
                               '1997; Stagge et al. 2015)',
               'reference_years': list(reference),
               'gev_parameters': "Hosking's k (scipy genextreme c); "
                                 'F = exp(-(1 - k (x - xi) / alpha)^(1/k))',
               'probability_clip': P_CLIP,
               'clipped_values': str(clipped)})
    for s in spans:
        res[f'SPEI{s}'].attrs.update(units='standard deviations',
                                     long_name=f'{s}-year SPEI (GEV)')
    res.to_netcdf(outputfile, encoding={v: {'zlib': True}
                                        for v in res.data_vars})
    click.echo(f'wrote {outputfile}; values at the probability clip: '
               f'{clipped}')


if __name__ == '__main__':
    main()
