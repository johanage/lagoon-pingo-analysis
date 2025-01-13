# Plot tools to check data quality / correctness
from matplotlib import pyplot as plt
import os
import xarray as xr
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

def plot_scatter(
  x     : xr.DataArray,
  y     : xr.DataArray,
  var   : xr.DataArray,
  xref  : float,
  yref  : float,
  fn_bg : str = "NDVI-lagoon.zarr",
  nvdi_threshold : float = -0.2,
  ax    : plt.axis = None,
):
  if ax is None:
    fig, ax = plt.subplots(1,1, figsize=(10,10))
  divider = make_axes_locatable(ax)
  cax_right = divider.append_axes("right", size="5%", pad=0.05)
  cax_bot = divider.append_axes("bottom", size="5%", pad=0.05)
  # plot the altumPT photos in the background
  zarr = xr.open_dataset(os.path.join(os.getcwd(), fn_bg), engine="zarr")
  zarr["X"] = zarr["X"] - xref
  zarr["Y"] = zarr["Y"] - yref
  nvdi = zarr["NDVI-lagoon"][::10,::10]
  nvdiplot = nvdi.plot(
    ax=ax, cmap="gray",
    vmin = nvdi.min(),
    vmax = nvdi.max(),
  )
  ax.collections[0].colorbar.remove()

  # Color wet areas below NVDI threshold
  nvdi_wet = xr.where(
    zarr["NDVI-lagoon"][::10,::10] < nvdi_threshold,
    zarr["NDVI-lagoon"][::10,::10],
    xr.full_like(zarr["NDVI-lagoon"][::10,::10], np.nan),
  )
  nvdi_wet.plot(
    ax=ax, cmap="Blues", alpha=0.3,
  )
  ax.collections[1].colorbar.remove()

  # Scatter plot of var at hor coord x,y
  scatplot = ax.scatter(x-xref, y-yref, c=var, alpha=0.5, s=2*var/var.max(), cmap="hot", label="CH4 [ppm]")
  plt.colorbar(scatplot, cax=cax_right, label="CH4 $[\\mathrm{ppm}]$")
  plt.colorbar(nvdiplot, cax=cax_bot, label="NDVI", orientation="horizontal")
  
  # adjust the appearance of the plot
  ax.xaxis.set_label_position("top")
  ax.xaxis.set_ticks_position("top")
  ax.set_xlim((x-xref).min()-10, (x-xref).max()+10)
  ax.set_ylim((y-yref).min()-10, (y-yref).max()+10)
  ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]");
  if ax is None: out = (fig, ax)
  else: out = (ax,)
  return out

#TODO fix this
"""
# plot to check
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
    xr.where(ndvi_interp["NDVI-lagoon"]<ndvi_thr, ndvi_interp["NDVI-lagoon"], np.nan).values,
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
  ds_binsmean["CH4 (ppm)"].plot(ax=ax[1], cmap="hot")

  # Finishing touches image plot
  ax[0].set_axis_off()
  ax[0].set_title("Images converted from binned dataset")
  plt.colorbar(im_ch4, cax=cax_right, label="CH4 $[\\mathrm{ppm}]$")
  plt.colorbar(im_ndvi, cax=cax_bot, label="NDVI", orientation="horizontal")

  # Finnishing touches binplot
  ax[1].set_xlabel("x [m]"); ax[1].set_ylabel("y [m]");
  ax[1].set_title("From the binned dataset")
  fig.tight_layout()
  fig.savefig(os.getcwd() + "/concentration_image_flight19.png")
"""
