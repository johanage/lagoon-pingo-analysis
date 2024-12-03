# Converts field measurements to images using
# - Aeris MIRA Strato TDLS closed path gas analyser
# - DJI M300 quadcopter

import xarray as xr
import os
from plot_tools import plot_scatter
from xarray.groupers import BinGrouper
import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm
import torch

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
ds_case["ix"] = xr.zeros_like(x) + np.arange(x.size)
ds_case["iy"] = xr.zeros_like(y) + np.arange(y.size)

if __name__ == "__main__":
  #"""
  fig = plot_scatter(
    x     = x,
    y     = y,
    var   = ch4,
    xref  = xref,
    yref  = yref,
    fn_bg = "NDVI-lagoon.zarr",
  )
  fig.savefig(os.getcwd() + "/test.png")
  #""" 
  # TODO Conversion from point data to grayscale (single channel) images
  # 1. Define domain and georeference the pixels
  xlim = [-10, float(ds_case["x"].max()) + 10]
  ylim = [-10, float(ds_case["y"].max()) + 10]
  # divide domain into NxN pixels
  N = 256
  xbins = np.linspace(xlim[0], xlim[1], N + 1)
  ybins = np.linspace(ylim[0], ylim[1], N + 1)
  # NOTE the order of grouping determines the orientation of the image
  #      from taking the mean of the bins
  gbins = ds_case.groupby(y=BinGrouper(bins=ybins), x=BinGrouper(bins=xbins))
  ds_binsmean = gbins.mean()
  ix = (N * ds_binsmean["ix"]/x.size).astype(int)
  ix = xr.where(ix >= 0, ix, None )
  iy = (N * ds_binsmean["iy"]/y.size).astype(int)
  iy = xr.where(iy >= 0, iy, None )
  # 2. Define segments that should be considered as sources.
  # NOTE use NVDI below some threshold to define wet areas
  # NOTE use wet areas as proxy for sources and give a constant source strength
  ndvi = xr.open_dataset(
    os.path.join(os.getcwd(), "NDVI-lagoon.zarr"), 
    engine="zarr"
  )
  ndvi["X"] = ndvi["X"] - xref 
  ndvi["Y"] = ndvi["Y"] - yref
  # get midpoints from the bin intervals
  xmids = np.array([x.mid for x in ds_binsmean["x_bins"].values])
  ymids = np.array([y.mid for y in ds_binsmean["y_bins"].values])
  ndvi_interp = ndvi.interp(X=xmids, Y=ymids)
  ndvi_thr = -0.2
  
  # Get the digital surface model
  dsm = xr.open_dataset(
    os.path.join(os.getcwd(), "DSM-lagoon.zarr"), 
    engine="zarr"
  )
  dsm["X"] = dsm["X"] - xref 
  dsm["Y"] = dsm["Y"] - yref
  # get midpoints from the bin intervals
  dsm_interp = dsm.interp(X=xmids, Y=ymids)
  # Test Vergassola model
  from forward_models import ADE_3D_homowind3D_homodiff3D_finite_lifetime_multipleDiracSources as vergassola
  # NOTE the function name includes all assumptions for clarity
  """
  dummypos       = np.einsum("ij,j->ij", np.ones((3,10)), np.logspace(0,1,10))
  dummysourceloc = np.zeros((3,5))
  dummyrates     = np.ones((5,))*1000
  dummywind      = np.ones((3,))*1
  """
  # Detmermine initial source rates by setting
  # - initial rate
  sourcerates = xr.where(
    ndvi_interp < ndvi_thr, 
    xr.ones_like(ndvi_interp), 
    np.nan,
  )["NDVI-lagoon"].values
  # - locations associated with NDVI below threshold as sources (wet areas)
  mg_xmids, mg_ymids = np.meshgrid(xmids, ymids)
  slocx = xr.where(
    ndvi_interp < ndvi_thr,
    mg_xmids,
    np.nan
  )["NDVI-lagoon"].values
  slocy = xr.where(
    ndvi_interp < ndvi_thr, 
    mg_ymids,
    np.nan
  )["NDVI-lagoon"].values
  slocz = xr.where(
    ndvi_interp < ndvi_thr, 
    dsm_interp["DSM-lagoon"],
    np.nan
  )["NDVI-lagoon"].values
  assert (slocx.shape == slocy.shape) & (slocy.shape == slocz.shape)
  # make source position vector
  sourcemask = ~np.isnan(slocx)
  sourcepos = np.ones( (3,sourcemask.sum())) * np.nan 
  sourcepos[0] = slocx[sourcemask]
  sourcepos[1] = slocy[sourcemask]
  sourcepos[2] = slocz[sourcemask] 
  
  # Complete surface data
  surface = np.nan * np.ones( (3, N**2) )
  surface[0] = mg_xmids.ravel()
  surface[1] = mg_ymids.ravel()
  surface[2] = dsm_interp["DSM-lagoon"].values.ravel()


  # get measurement positions
  # TODO restructure code for more efficiency and remove redundant variables
  posx = xr.where(
    ds_binsmean["CH4 (ppm)"].notnull(),
    mg_xmids,
    np.nan,
  ).values
  posy = xr.where(
    ds_binsmean["CH4 (ppm)"].notnull(),
    mg_ymids,
    np.nan,
  ).values
  posz = xr.where(
    ds_binsmean["CH4 (ppm)"].notnull(),
    # TODO improve by adding the DSM height at initial position of the drone
    ds_binsmean["OSD.height [m]"] + 32, 
    np.nan,
  ).values
  
  # Fully sampled domain
  #posmask = np.ones((N,N)).astype(bool)
  posmask = ~np.isnan(posx)
  pos = np.ones( (3, N**2)) * np.nan
  pos[0][posmask.ravel()] = mg_xmids[posmask].ravel()
  pos[1][posmask.ravel()] = mg_ymids[posmask].ravel()
  # 12 flight height above surface and 32m is the alt according to the DSM
  pos[2][posmask.ravel()] = posz[posmask]#np.ones(mg_xmids.shape)[posmask].ravel()*44 
  # Sampling trajectory of 19th flight
  """
  posmask = ~np.isnan(posx)
  pos = np.ones( (3,posmask.sum()))*np.nan
  pos[0] = posx[posmask]
  pos[1] = posy[posmask]
  pos[2] = posz[posmask]
  """
  # predict using the vergassola analytical solution to stationary ADE
  init_rate = 5e5
  sourcesel = np.arange(len(sourcerates[sourcemask]))#[-1:]
  init_sourcerates = init_rate * sourcerates[sourcemask][sourcesel]
  
  # TODO compare the extended vergassola with original single source + Vy
  pred_ch4 = vergassola(
    pos               = pos,
    rates             = init_sourcerates,
    particle_lifetime = 1e0,
    coeff_diffusion   = 5,
    windspeed         = np.array([4,-4,0]),
    source_loc        = sourcepos[:,sourcesel],
  )
  # make index grid NOTE mgrid outputs indices increasing along vertical axis first
  iy, ix = np.mgrid[0:N,0:N]

  # Put the prediction data into geoloc and image format
  ds_binsmean["pred_vergassola_ch4"] = xr.full_like(ds_binsmean["CH4 (ppm)"], np.nan)
  pred_img = ix*np.nan 
  pred_img[posmask] = pred_ch4[posmask.ravel()]
  ds_binsmean["pred_vergassola_ch4"] = (("y_bins", "x_bins"), pred_img )
  
  # plot to check difference
  fig, ax = plt.subplots(1,2, figsize=(10,5))
  
  # make axes for colorbars
  divider0 = make_axes_locatable(ax[0])
  divider1 = make_axes_locatable(ax[1])
  cax0 = divider0.append_axes("right", size="5%", pad=0.05)
  cax1 = divider1.append_axes("right", size="5%", pad=0.05)
  
  # plot the image format data
  impred = ax[0].imshow(
    pred_img, 
    norm=LogNorm(vmin=1e-4,vmax=1e3), 
    origin="lower",
    interpolation="none",
  )
  
  # plot source locations
  ax[0].scatter(
    ix[sourcemask][sourcesel], 
    iy[sourcemask][sourcesel], 
    s=3, color="red", marker="X", label = "Source(s)"
  )
  ax[0].set_axis_off()

  # plot the geolocalised data
  geopred = ds_binsmean["pred_vergassola_ch4"].plot(
    ax=ax[1], 
    norm=LogNorm(vmin=1e-4,vmax=1e3),
  )
  ax[1].collections[0].colorbar.remove()
  # plot source locations
  ax[1].scatter(
    sourcepos[0,sourcesel],
    sourcepos[1,sourcesel], 
    s=3, color="red", marker="X", label = "Source(s)"
  )
  ax[1].set_xlabel("x [m]")
  ax[1].set_ylabel("y [m]")
  # set titles
  ax[0].set_title("Prediction image format")
  ax[1].set_title("Prediction geoloc format")
  
  # make colorbars and finishing touches
  plt.colorbar(impred,  cax = cax0 )
  plt.colorbar(geopred, cax = cax1 )
  [a.legend() for a in ax]
  fig.tight_layout()
  fig.show()
  breakpoint()
  
  # Make 3D plot of situation
  f3d, a = plt.subplots(subplot_kw = {"projection" : "3d"})
  # plot the sampling trajectory of the drone
  meas = a.scatter(pos[0], pos[1], pos[2], c = pred_ch4, cmap="hot", norm=LogNorm(vmin=1e-4,vmax=1e3))
  plt.colorbar(meas)
  # plot the surface
  a.plot_surface(surface[0].reshape(N,N),surface[1].reshape(N,N),surface[2].reshape(N,N), cmap="grey",alpha=0.5, rstride=20)
  # plot the source locations
  #a.scatter(slocx,slocy,slocz,cmap="Blues")
  a.plot_surface(slocx,slocy,slocz,rstride=5,color="blue")
  a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.set_zlabel("z [m]");
  plt.show()

  # TODO Test prior based on Gaussian plume model based on source location
  # TODO Play with different source strenghts (e.g. 30 ppm as measured by Geert) 
  # NOTE GP model is unpractical considering multiple sources as it requires rotation of the coordsys 
