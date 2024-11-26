# Converts field measurements to images using
# - Aeris MIRA Strato TDLS closed path gas analyser
# - DJI M300 quadcopter

import xarray as xr
import os
from plot_tools import plot_scatter
from xarray.groupers import BinGrouper
# Define file path
fpath = os.path.join(os.getcwd(), "svalbard_merged.nc")

# Open nc file
ds = xr.open_dataset(fpath, engine="netcdf4")

# Case study
ds_case = ds.isel(flight=9)
ch4 = ds_case["CH4 (ppm)"]
x = ds_case["UTM.easting"]
xref = x.min().astype(float)
y = ds_case["UTM.northing"]
yref = y.min().astype(float)
ds_case["x"] = x - xref
ds_case["y"] = y - yref

if __name__ == "__main__":
  fig = plot_scatter(
    x     = x,
    y     = y,
    var   = ch4,
    xref  = xref,
    yref  = yref,
    fn_bg = "NDVI-lagoon.zarr",
  )
  fig.savefig(os.getcwd() + "/test.png")
 
  # TODO Conversion from point data to grayscale (single channel) images
  # 1. Define domain and georeference the pixels
  xlim = [-10, ds_case["x"].max() + 10]
  ylim = [-10, ds_case["y"].max() + 10]
  # divide domain into 100x100 pixels
  xbins = np.arange(xlim[0], xlim[1], 100)
  ybins = np.arange(ylim[0], ylim[1], 100)
  gbins = ds_case.groupby(x=BinGrouper(bins=xbins), y=BinGrouper(bins=ybins) )
  breakpoint()
  # 2. Define segments that should be considered as sources.
  
  # TODO Test prior based on Gaussian plume model based on source location
  # TODO Play with different source strenghts (e.g. 30 ppm as measured by Geert) 
  
  breakpoint()
