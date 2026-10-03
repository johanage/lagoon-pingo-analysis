# Converts field measurements to images using
# - Aeris MIRA Strato TDLS closed path gas analyser
# - DJI M300 quadcopter

import xarray as xr
import os
from xarray.groupers import BinGrouper
import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm
import torch

# own imports
from forward_models import ADE_3D_homowind3D_homodiff3D_finite_lifetime_multipleDiracSources as vergassola
import config as config
from plot_tools import plot_scatter

# Define file path
fpath = os.path.join(config.DATAPATH, "svalbard_merged.nc")

# Open nc file
ds = xr.open_dataset(fpath, engine="netcdf4", decode_times=False)

# Case study
iflight = 11
ds_case = ds.isel(flight=iflight)
ch4 = ds_case["CH4 (ppm)"]
x = ds_case["UTM.easting"]
y = ds_case["UTM.northing"]
# reference positions
xref = x.min().astype(float) - 50
yref = y.min().astype(float) - 50
print(xref, yref)

ds_case["x"] = x - xref
ds_case["y"] = y - yref
ds_case["ix"] = xr.zeros_like(x) + np.arange(x.size)
ds_case["iy"] = xr.zeros_like(y) + np.arange(y.size)

# comute sourcepos from which image
compute_sourcepos_from = "thermal+ndvi" # "ndvi"
# thresholds

# Coldspot
#thr_ndvi = 0.    # thermal coldspot
#thr_thermal = 2. # thermal coldspot
#prefix_save = "coldspot"

# Hotspot
thr_ndvi = -0.36 # thermal hotspot
thr_thermal = 5  # thermal hotspot
prefix_save = "hotspot" # "hotspot"


if __name__ == "__main__":
  #"""
  fig = plt.figure()
  ax = fig.add_subplot(1,2,1) 
  ax = plot_scatter(
    x     = x,
    y     = y,
    var   = ch4,
    xref  = xref,
    yref  = yref,
    fn_bg = "NDVI-lagoon.zarr",
    ax    = ax,
  )
  # Wind speed arrow
  ax[0].arrow(2, 240, 15, -15, width = 3, color="black")
  ax[0].annotate("Wind speed", xy=(2,240), xytext=(4,240), fontsize="large")
  # North arrow
  ax[0].arrow(240, 220, 0, 15, width = 3, color="black")
  ax[0].annotate("N", xy=(240,220), xytext=(240,215), fontsize="xx-large")
  plt.show()
  fig.savefig( os.path.join(config.PLOTPATH, "test.png") )

  #""" 
  # TODO Conversion from point data to grayscale (single channel) images
  # 1. Define domain and georeference the pixels
  xlim = [-10, float(ds_case["x"].max()) + 50]
  ylim = [-10, float(ds_case["y"].max()) + 50]
  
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
 
  # get midpoints from the bin intervals
  xmids = np.array([x.mid for x in ds_binsmean["x_bins"].values])
  ymids = np.array([y.mid for y in ds_binsmean["y_bins"].values])
  
  # 2. Define segments that should be considered as sources.
  # NOTE use NVDI below some threshold to define wet areas
  # NOTE use thermal to define hot/cold sources (associated with different source mechanisms)
  #      -> cold associated with groundwater transport of methane during summer 
  #      -> hot associated with biogenic methane?
  # NOTE use wet areas as proxy for sources and give a constant source strength

  # get ndvi ds
  ndvi = xr.open_dataset(
    os.path.join(config.DATAPATH, config.fn_ndvi), 
    engine="zarr"
  )
  # compute x,y wrt ref. pos.
  ndvi["X"] = ndvi["X"] - xref 
  ndvi["Y"] = ndvi["Y"] - yref
  # get the interpolated values of ndvi according to the midpoints of each tile
  ndvi_interp = ndvi.interp(X=xmids, Y=ymids)
  
  # get thermal ds
  thermal = xr.open_dataset(
    os.path.join(config.DATAPATH, config.fn_thermal), 
    engine="zarr"
  )
  # compute x,y wrt ref. pos.
  thermal["X"] = thermal["X"] - xref 
  thermal["Y"] = thermal["Y"] - yref
  # get the interpolated values of ndvi according to the midpoints of each tile
  thermal_interp = thermal.interp(X=xmids, Y=ymids)

  # Get the digital surface model
  dsm = xr.open_dataset(
    os.path.join(config.DATAPATH, "DSM-lagoon.zarr"), 
    engine="zarr"
  )
  dsm["X"] = dsm["X"] - xref 
  dsm["Y"] = dsm["Y"] - yref
  # get midpoints from the bin intervals
  dsm_interp = dsm.interp(X=xmids, Y=ymids)
  # locations associated with NDVI below threshold as source locations (wet areas)
  mg_xmids, mg_ymids = np.meshgrid(xmids, ymids)

  # compute the source pos. from NDVI (wet areas)
  if compute_sourcepos_from == "ndvi":
    # determines sourcemask based on threshold condition 
    sourcemask = xr.where(
      ndvi_interp < thr_ndvi, 
      xr.ones_like(ndvi_interp), 
      np.nan,
    )["NDVI-lagoon"].values
    # determine the positions
    slocx = xr.where(
      ndvi_interp < thr_ndvi,
   
   mg_xmids,
      np.nan
    )["NDVI-lagoon"].values
    slocy = xr.where(
      ndvi_interp < thr_ndvi, 
      mg_ymids,
      np.nan
    )["NDVI-lagoon"].values
    slocz = xr.where(
      ndvi_interp < thr_ndvi, 
      dsm_interp["DSM-lagoon"],
      np.nan
    )["NDVI-lagoon"].values

  # compute the source pos. from thermal image
  if compute_sourcepos_from == "thermal+ndvi": 
    mask_ndvi = ndvi_interp["NDVI-lagoon"].values < thr_ndvi
    plt.title("NDVI mask"); plt.imshow(mask_ndvi, interpolation="none", origin="lower"); plt.show()
    # conditional based on generating mask for cold or hot source locations
    if prefix_save == "coldspot":
      mask_thermal = thermal_interp["thermal_zarr_test"].values < thr_thermal
    elif prefix_save == "hotspot":
      mask_thermal = thermal_interp["thermal_zarr_test"].values > thr_thermal
    else: 
      raise ValueError("Typo in prefix_save variable")
    plt.title("Thermal mask"); plt.imshow(mask_thermal, interpolation="none", origin="lower"); plt.show()
    sourcemask = mask_ndvi & mask_thermal 
    plt.title("Source mask"); plt.imshow(sourcemask, interpolation="none", origin="lower"); plt.show()
    # get source locations as midpoint of tiles from 2D hist binning 
    slocx = xr.where(
      sourcemask,
      mg_xmids,
      np.nan
    )
    slocy = xr.where(
      sourcemask, 
      mg_ymids,
      np.nan
    )
    slocz = xr.where(
      sourcemask, 
      dsm_interp["DSM-lagoon"],
      np.nan
    ).values

  assert (slocx.shape == slocy.shape) & (slocy.shape == slocz.shape)

  # plot the sourcemask with the thermal image to check where the sourcemask ended up 
  fig, ax=plt.subplots(1,1)
  ims = [ax.imshow(arr, interpolation="none", origin="lower", cmap=cmap) for cmap,arr in zip(["coolwarm", "Greys"], [ thermal_interp["thermal_zarr_test"].values, sourcemask ]) ]
  [plt.colorbar(im, ax=ax) for im in ims]
  plt.show()

  # store sourcemask as tensor
  sm_tensor = torch.tensor(sourcemask, dtype=torch.bool)
  fn_sm = prefix_save + "_sourcemask_N%i_f%i_xref_%i_yref_%i.pt"%(N,iflight, xref, yref)
  torch.save(sm_tensor, os.path.join(config.DATAPATH, "tensordata", fn_sm))

  # make source position vector
  sourcepos = np.ones( (3,sourcemask.sum())) * np.nan 
  sourcepos[0] = slocx[sourcemask]
  sourcepos[1] = slocy[sourcemask]
  sourcepos[2] = slocz[sourcemask] 
  # store source pos vector as tensor
  sourcepos_tensor = torch.tensor(sourcepos, dtype=torch.float)
  fn_sp = prefix_save + "sourcepos_f%i_xref_%i_yref_%i.pt"%(iflight, xref, yref)
  torch.save(sourcepos_tensor, os.path.join(config.DATAPATH, "tensordata", fn_sp))

  # Complete surface data
  surface = np.nan * np.ones( (3, N**2) )
  surface[0] = mg_xmids.ravel()
  surface[1] = mg_ymids.ravel()
  surface[2] = dsm_interp["DSM-lagoon"].values.ravel()
  surface_tensor = torch.tensor(surface, dtype=torch.float)
  fn_surf = "surface_N%i_xref_%i_yref_%i.pt"%(N, xref, yref)
  torch.save(surface_tensor, os.path.join(config.DATAPATH, "tensordata", fn_surf))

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
  sourcesel = np.arange(len(sourcemask[sourcemask]))#[-1:]
  init_sourcerates = init_rate * sourcemask[sourcemask][sourcesel]
  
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
 
  # Make 3D plot of situation
  #f3d, a = plt.subplots(subplot_kw = {"projection" : "3d"})
  a = fig.add_subplot(1,2,2,projection="3d")
  # plot the sampling trajectory of the drone
  meas = a.scatter(pos[0], pos[1], pos[2], c = pred_ch4, cmap="hot", norm=LogNorm(vmin=1e-4,vmax=1e3))
  plt.colorbar(meas, label="# particles / $\\mathrm{m}^3$")
  # plot the surface
  a.plot_surface(surface[0].reshape(N,N),surface[1].reshape(N,N),surface[2].reshape(N,N), cmap="grey",alpha=0.5, rstride=20)
  # plot the source locations
  a.plot_surface(slocx,slocy,slocz,rstride=5,color="blue")
  a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.set_zlabel("z [m]");
  plt.show()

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
  plt.show()
  
  # plot discretisation
  fig, ax = plt.subplots(1,2,figsize=(10,5))
  divider = make_axes_locatable(ax[0])
  cax_right = divider.append_axes("right", size="5%", pad=0.05)
  cax_bot = divider.append_axes("bottom", size="5%", pad=0.05)
  # From image dataset
  im_ndvi = ax[0].imshow(
    ndvi_interp["NDVI-lagoon"].values,
    interpolation="none",
    origin="lower", cmap="gray", alpha=0.4,
  )
  im_wet = ax[0].imshow(
    xr.where(ndvi_interp["NDVI-lagoon"]<thr_ndvi, ndvi_interp["NDVI-lagoon"], np.nan).values,
    interpolation="none",
    origin="lower", cmap="Blues", alpha=0.8,
  )
  im_ch4 = ax[0].imshow(
    ds_binsmean["CH4 (ppm)"].values,
    interpolation="none",
    origin="lower", cmap="hot"
  )

  # From binned dataset
  ndvi["NDVI-lagoon"][::10,::10].plot(ax=ax[1],cmap="gray")
  ax[1].collections[0].colorbar.remove()
  ax[1].scatter(ds_case["x"].values, ds_case["y"].values, c=ch4.values, s=5, cmap="hot")
  ax[1].set_xlim(-10,ds_binsmean["x"].max())
  ax[1].set_ylim(-10,ds_binsmean["y"].max())

  # Finishing touches image plot
  ax[0].set_axis_off()
  ax[0].set_title("Images converted from binned dataset")
  plt.colorbar(im_ch4, cax=cax_right, label="CH4 $[\\mathrm{ppm}]$")
  plt.colorbar(im_ndvi, cax=cax_bot, label="NDVI", orientation="horizontal")

  # Finnishing touches binplot
  ax[1].set_xlabel("x [m]"); ax[1].set_ylabel("y [m]");
  ax[1].set_title("Original dataset")
  fig.tight_layout()
  plt.show()
  fig.savefig(os.path.join(config.PLOTPATH, "concentration_image_flight%i.png"%iflight))
