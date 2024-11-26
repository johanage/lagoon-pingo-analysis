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
  nvdi_threshold : float = 0.,
):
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
  plt.colorbar(scatplot, cax=cax_right, label="CH4 $[\mathrm{ppm}]$")
  plt.colorbar(nvdiplot, cax=cax_bot, label="NDVI", orientation="horizontal")
  
  # adjust the appearance of the plot
  ax.xaxis.set_label_position("top")
  ax.xaxis.set_ticks_position("top")
  ax.set_xlim((x-xref).min()-10, (x-xref).max()+10)
  ax.set_ylim((y-yref).min()-10, (y-yref).max()+10)
  return fig
