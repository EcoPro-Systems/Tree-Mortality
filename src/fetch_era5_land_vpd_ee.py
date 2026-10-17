#!/usr/bin/env python
"""
Monthly ERA5-Land (0.1 deg) temperature, dewpoint and vapour pressure
deficit over California from Earth Engine (ECMWF/ERA5_LAND/DAILY_AGGR),
for comparing the heat and dryness of droughts.

Per month:
- t2m, t2m_max: monthly means of the daily mean and daily maximum 2 m
  temperature (deg C);
- d2m: monthly mean of the daily mean 2 m dewpoint (deg C);
- vpd_max: monthly mean of the daily afternoon VPD (kPa), es(daily Tmax) -
  ea(daily mean dewpoint), Tetens (Murray 1967) saturation vapour pressure;
- vpd: es(t2m) - ea(d2m) from the daily means (kPa).

Output: <outputdir>/era5_land_monthly_vpd.nc with (time, lat, lon).

    python fetch_era5_land_vpd_ee.py $E/era5 --years 1981 2022
"""
import time
import click
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import ee

DAILY = 'ECMWF/ERA5_LAND/DAILY_AGGR'
AREA = (-125.0, 32.0, -114.0, 43.0)  # lon0, lat0, lon1, lat1
RES = 0.1
BANDS = ['t2m', 't2m_max', 'd2m', 'vpd_max', 'vpd']


def es(t):
    """Saturation vapour pressure (kPa) of an image in deg C"""
    return t.multiply(17.27).divide(t.add(237.3)).exp().multiply(0.6108)


def month_image(y, m):
    d0 = ee.Date.fromYMD(y, m, 1)
    days = ee.ImageCollection(DAILY).filterDate(d0, d0.advance(1, 'month'))

    def per_day(img):
        t = img.select('temperature_2m').subtract(273.15)
        tx = img.select('temperature_2m_max').subtract(273.15)
        td = img.select('dewpoint_temperature_2m').subtract(273.15)
        ea = es(td)
        return ee.Image.cat([t, tx, td, es(tx).subtract(ea).max(0),
                             es(t).subtract(ea).max(0)]).rename(BANDS)

    return days.map(per_day).mean().rename(
        [f'{b}_{y}{m:02d}' for b in BANDS])


def fetch_year(y, shape):
    img = ee.Image.cat([month_image(y, m) for m in range(1, 13)])
    req = {'expression': img, 'fileFormat': 'NUMPY_NDARRAY',
           'grid': {'dimensions': {'width': shape[1], 'height': shape[0]},
                    'affineTransform': {'scaleX': RES, 'shearX': 0,
                                        'translateX': AREA[0], 'shearY': 0,
                                        'scaleY': -RES,
                                        'translateY': AREA[3]},
                    'crsCode': 'EPSG:4326'}}
    for attempt in range(5):
        try:
            arr = ee.data.computePixels(req)
            break
        except ee.EEException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    return {b: np.stack([arr[f'{b}_{y}{m:02d}'] for m in range(1, 13)])
            for b in BANDS}


@click.command()
@click.argument('outputdir', type=click.Path(path_type=Path))
@click.option('--years', nargs=2, type=int, default=(1981, 2022),
              show_default=True)
@click.option('--project', default='ecopro-509818', show_default=True)
@click.option('-j', '--jobs', default=4, show_default=True)
def main(outputdir, years, project, jobs):
    ee.Initialize(project=project,
                  opt_url='https://earthengine-highvolume.googleapis.com')
    outputdir.mkdir(parents=True, exist_ok=True)
    shape = (round((AREA[3] - AREA[1]) / RES), round((AREA[2] - AREA[0]) / RES))
    yrs = list(range(years[0], years[1] + 1))
    t0 = time.time()
    with ThreadPoolExecutor(jobs) as pool:
        res = list(pool.map(lambda y: fetch_year(y, shape), yrs))
    lat = AREA[3] - RES * (np.arange(shape[0]) + 0.5)
    lon = AREA[0] + RES * (np.arange(shape[1]) + 0.5)
    t = pd.date_range(f'{yrs[0]}-01-01', periods=12 * len(yrs), freq='MS')
    ds = xr.Dataset(
        {b: (('time', 'lat', 'lon'),
             np.concatenate([r[b] for r in res]).astype(np.float32))
         for b in BANDS},
        coords={'time': t, 'lat': lat, 'lon': lon},
        attrs={'source': DAILY, 'units': 'deg C (t2m, t2m_max, d2m); kPa '
               '(vpd, vpd_max)',
               'vpd_max': 'monthly mean of es(daily Tmax) - '
                          'ea(daily mean dewpoint)'})
    out = outputdir / 'era5_land_monthly_vpd.nc'
    ds.to_netcdf(out, encoding={b: {'zlib': True} for b in BANDS})
    click.echo(f'wrote {out} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
