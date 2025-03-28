import xarray as xr
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from typing import List
import config_plot
import os

# ------------- Inspection before synchronizing trisonica to drone ------------
# plot the common variables drone: pitch and roll of the drone, wind speed
"""
fprev, axes_prev = plt.subplots(1,3)
# NOTE: flight 0 for the drone was with the AltumPT camera
[axes_prev[i].plot(
  #ds_flightrecords.isel(flight_frec=1)["tfs"], 
  ds_flightrecords.isel(flight_frec=1)["datetime"], 
  ds_flightrecords.isel(flight_frec=1)[key], 
) for i, key in enumerate(["OSD.pitch", "OSD.roll", "WEATHER.windSpeed [m_s]"]) ]
# plot common variables trisonica
[axes_prev[i].plot(
  #ds_trisonica.isel(flight_tris=0)["tfs"], 
  ds_trisonica.isel(flight_tris=0)["Time"], 
  ds_trisonica.isel(flight_tris=0)[key],
  alpha=0.5,
) for i,key in enumerate(["PI", "R0", "S"]) ]
fprev.show()
#"""



# NOTE: flight 0 for the drone was with the AltumPT camera
"""
f, axes = plt.subplots(1,3)
palette1 = ["#ff5733", "#33dbff", "#75ff33"]
palette2 = ["#ff1733", "#331bff", "#499f20"]
# plot common variables trisonica
[axes[i].plot(
  #ds_trisonica.isel(flight_tris=0)["tfs"],
  ds_trisonica.isel(flight_tris=0)["Time"],
  ds_trisonica.isel(flight_tris=0)[key], 
  label = key,
  color = palette2[i],
  alpha = 0.5,
) for i, key in enumerate(["PI", "R0", "S"]) ]
# plot the drone variables
[axes[i].plot(
  #ds_flightrecords.isel(flight_frec=1)["tfs"],
  ds_flightrecords.isel(flight_frec=1)["datetime"],
  ds_flightrecords.isel(flight_frec=1)[key],
  label = key,
  color = palette1[i],
) for i, key in enumerate(["OSD.pitch", "OSD.roll", "WEATHER.windSpeed [m_s]"]) ]
f.legend()
f.show()
"""



"""fig, ax = plt.subplots(1,1)
window_size = 20
for itris, ifr in zip(itris_flights, idrone_trisflights):
  ax.plot(
    ds_flightrecords.isel(flight_frec=ifr)["datetime"],
    #ds_flightrecords.isel(flight_frec=ifr)["WEATHER.windSpeed [m_s]"],
    #ds_flightrecords.isel(flight_frec=ifr)["OSD.ySpeed [m_s]"],
    #ds_flightrecords.isel(flight_frec=ifr)["OSD.directionOfTravel"],
    ds_flightrecords.isel(flight_frec=ifr)["OSD.pitch"].rolling(tfs=window_size).mean(),
    color = "blue",
  )
  ax.plot(
    ds_trisonica.isel(flight_tris=itris)["Time"],
    #ds_trisonica.isel(flight_tris=itris)["S"].rolling(tfs=40).mean(),
    #ds_trisonica.isel(flight_tris=itris)["V"].rolling(tfs=40).mean(),
    #ds_trisonica.isel(flight_tris=itris)["D"].rolling(tfs=40).mean(),
    ds_trisonica.isel(flight_tris=itris)["PI"].rolling(tfs=2*window_size).mean(),
    color = "red",
    alpha = 0.5,
  )
ax.vlines(trisonica_split_datetimes, ymin = -15, ymax = 10, color="black", ls="dashed")
fig.show()"""



# --------------------------------------------------------------------------------------------------
# -----------------  Drone plotting ----------------------------------------------------------------
# --------------------------------------------------------------------------------------------------
def compare_gradvel_dronevel(
  ds_flightrecords : xr.Dataset,
  ifr              : int,
  keys             : List = ["OSD.xSpeed [m_s]", "OSD.ySpeed [m_s]", "vx_computed", "vy_computed"], 
  labels           : List = ["vd_x", "vd_y", "vc_x", "vc_y"],
) -> None:

  [ds_flightrecords[key].isel(flight_frec=ifr).plot(label=l) for key,l in zip(keys,labels) ]
  plt.legend()
  plt.show()

# --------------------------------------------------------------------------------------------------
# -----------------  Trisonica plotting ------------------------------------------------------------
# --------------------------------------------------------------------------------------------------


def plot_trisonica_checksynch(
  ds_flightrecords  : xr.Dataset,
  ds_trisonica      : xr.Dataset,
  ifr               : int,
  itr               : int,
):
  """
  Plots the variables we use to synchronize the data from the 
  Trisonica and the drone records.
  """
  fig, axs = plt.subplots(2,2, figsize=(15,15))
  ax = axs.flatten()
  # ------ Horisontal wind speeds and drone velocity -------------------------
  ds_trisonica.isel(flight_tris=itr)["S"].plot(ax=ax[0], label="TS S $[m/s]$")
  ds_trisonica.isel(flight_tris=itr)["U"].plot(ax=ax[0], label="TS U $[m/s]$")
  ds_trisonica.isel(flight_tris=itr)["V"].plot(ax=ax[0], label="TS V $[m/s]$")
  ds_flightrecords.isel(flight_frec=ifr)["WEATHER.windSpeed [m_s]"].plot(ax=ax[0], label="D est. S $[m/s]$")
  ds_flightrecords.isel(flight_frec=ifr)["OSD.xSpeed [m_s]"].plot(ax=ax[0], label="D.xSpeed $[m/s]$")
  ds_flightrecords.isel(flight_frec=ifr)["OSD.ySpeed [m_s]"].plot(ax=ax[0], label="D.ySpeed $[m/s]$")
  ((ds_flightrecords.isel(flight_frec=ifr)["OSD.xSpeed [m_s]"]**2 \
   + \
   ds_flightrecords.isel(flight_frec=ifr)["OSD.xSpeed [m_s]"]**2 \
  )**0.5).plot(ax=ax[0], label="Drone hor. speed $[m/s]$")
  # ---- Vertical wind speed and drone velocity --------------
  ds_trisonica.isel(flight_tris=itr)["W"].plot(ax=ax[1], label="TS W $[m/s]$")
  ds_flightrecords.isel(flight_frec=ifr)["OSD.zSpeed [m_s]"].plot(
    ax=ax[1], label="D.zSpeed $[m/s]$"
  )

  # ---- Trisonica pressure and drone altitude ----------------
  ds_trisonica.isel(flight_tris=itr)["P"].plot(ax=ax[2], label="TS P $[mBar]$")
  vert_offset = 980
  (vert_offset+ds_flightrecords.isel(flight_frec=ifr)["OSD.altitude [m]"]).plot(
    ax=ax[2], label="%im + Drone alt. $[m]$"%vert_offset,
  )
  # ---- Trisonica pressure and drone altitude ----------------
  ds_trisonica.isel(flight_tris=itr)["PI"].rolling(tfs=20).mean().plot(ax=ax[3], label="Pitch 20-roll [deg]")
  ds_flightrecords.isel(flight_frec=ifr)["OSD.pitch"].plot(
    ax=ax[3], label="Drone pitch [deg]$"
  )
  fig.legend()

  return fig

def plot_windvector_at_pos(xpos, ypos, Ucorr, Vcorr, wdrad_corr, index_flight, scale=150):
  easting  = xpos.isel(flight_frec=index_flight)
  northing = ypos.isel(flight_frec=index_flight)
  u  = Ucorr.isel(flight_frec=index_flight)
  v  = Vcorr.isel(flight_frec=index_flight)
  wd = wdrad_corr.isel(flight_frec=index_flight)
  # plot the figure
  fig, ax = plt.subplots(1,1)
  ax.quiver(
    easting,
    northing,
    u, v,
    u.tfs.astype(float),
    angles=wd,
    scale=scale,
  )
  return fig


# NOTE for some reason the logger has duplicates at HH:16:39.7***, maybe this is a time where it resets or does something particular
# NOTE all domain duplicates were NaNs
"""
# check duplicates before concatinating
fig, ax = plt.subplots(1,1)
[ax.scatter(
  ds["Time"][ds.indexes["tfs"].duplicated()], 
  ds["S"][ds.indexes["tfs"].duplicated()], 
  marker="o", label=i
) for i, ds in enumerate(trisonica_splits) if ds.indexes["tfs"].duplicated().sum() != 0]
[ax.text(
  ds["Time"][ds.indexes["tfs"].duplicated()], 
  ds["S"][ds.indexes["tfs"].duplicated()],
  "%s"%ds["Time"][ds.indexes["tfs"].duplicated()].values.astype(str)
) for i, ds in enumerate(trisonica_splits) if ds.indexes["tfs"].duplicated().sum() != 0]
fig.legend(); fig.show()
"""

"""
# --------------- Split the Trisonica dataset -------------------------
# -> start with plotting all : in total 11 flights from raw log
# --> one flight each time the trisonica was turned on and off
itris_flights      = [0, 2, 2, 3, 3,  6,  6,  7,  7,  8,  8,  9,  9]
idrone_trisflights = [1, 4, 5, 6, 7, 11, 12, 13, 14, 19, 20, 21, 22]

# plotting timeseries to check overlap
for ifr, itr in zip(idrone_trisflights, range(13)):
  fig = plot_trisonica_checksynch(ds_flightrecords, ds_trisonica, ifr, itr)
  fig.savefig(os.path.join(
    "/home/johanfag/Pictures/svalbard_plots/temp",
    "droneflight_%i_trisonicaflight_%i_checksynch.png"%( ifr, itr ),
  ))
  fig.show()

"""

# --------------------------------------------------------------------------------------------------
# -----------------  Aeris plotting ----------------------------------------------------------------
# --------------------------------------------------------------------------------------------------

def plot_aeris_drone_pos(ds_aeris, ds_flightrecords, ifr, ia):
  # Flight 2 (starting from 1)
  fig, ax = plt.subplots(1,1)
  ax.plot(
    ds_aeris.isel(flight_aeris=ia)["Time Stamp"],
    ds_aeris.isel(flight_aeris=ia)["Latitude"],
  )
  [ax.plot(
    ds_flightrecords.isel(flight_frec=i)["datetime"],
    ds_flightrecords.isel(flight_frec=i)["OSD.latitude"],
  ) for i in ifr]
  fig.show()

# Plot the grouped methane concentration
def plot_var_grouped(
  ds         : xr.Dataset,
  group_bins : List,
  group_var  : str = "Alt. (m)",
  plot_var   : str = "CH4 (ppm)",
) -> None:

  fig, ax = plt.subplots(1,1)
  gbins = ds.groupby_bins(group_var, [0, 5, 10, 20, 40, 80, 120])
  ax.fill_between(
    gbins.mean()[group_var],
    gbins.mean()[plot_var] - gbins.std()[plot_var],
    gbins.mean()[plot_var] + gbins.std()[plot_var],
    alpha=0.5
  )
  gbins.mean()[plot_var].plot(ax=ax, color="red")
  fig.show()

# --------------------------------------------------------------------------------------------------
# -----------------  Gasfinder plotting ------------------------------------------------------------
# --------------------------------------------------------------------------------------------------

# Gasfinder plot distance between laser and retor against concentration measurements
def plot_gasfinder_dist_retro_tripod(
  ds_gasfinder     : xr.Dataset,
  ds_flightrecords : xr.Dataset,
  idx_fr_gasfinder : List,
  idx_gasfinder    : List,
  light_lower : int = 2000,
  light_upper : int = 12000,
) -> None: 
  fig, ax = plt.subplots(3,3)
  for i, (ifr, igf) in enumerate(zip(idx_fr_gasfinder[:-4], idx_gasfinder[:-4])):
    ax.flatten()[i].plot(
      ds_flightrecords.isel(flight_frec=ifr)["datetime"],
      ds_flightrecords.isel(flight_frec=ifr)["dist_GF2tripod_retro"],
    )
    # make ch4 mask and var at resp. flight
    mask_lightlevel = (ds_gasfinder.isel(flight_gasf=igf)["light_level"] > light_lower) \
    & (ds_gasfinder.isel(flight_gasf=igf)["light_level"] < light_upper)
    c_CH4_masked = ds_gasfinder.isel(flight_gasf=igf)["gas_concentration"][mask_lightlevel].dropna(dim="tfs").to_dataframe()
    timestamp_masked = ds_gasfinder.isel(flight_gasf=igf)["date_time"][mask_lightlevel].dropna(dim="tfs").to_dataframe()
    
    # plot the gas concentration vs. the distance between the drone and the retro for all flights
    ax.flatten()[i].plot(
      #c_CH4_masked.to_xarray().tfs.values,#-np.array([4.3e11]).astype("<m8[ns]"), 
      timestamp_masked,
      c_CH4_masked.to_xarray().rolling(tfs=20).mean()["gas_concentration"],
      ls = "",
      marker = ".",
    )
    #c_CH4_masked.to_xarray().coarsen(tfs=20, boundary="pad").mean()["gas_concentration"].plot(ax=ax.flatten()[i])
    ax.flatten()[i].set_title(" GF2 flight %i"%igf, fontsize="large")

  legend_elements = [
    Line2D([0], [0], color='b', lw=4, label='Dist. retro-tripod'),
    Line2D([0], [0], color="w", marker='o', markerfacecolor="orange", ms=5, label='20 roll. avg. int_CH4 [ppm * m]'),
    Line2D([0], [0], color='g', label='20 block avg. int_CH4 [ppm * m]'),
  ]
  fig.legend(handles=legend_elements, loc="upper right")
  fig.show()


# Sanity check plot
# -> use flight_gasf = 1 <--> flight_frec=3 because it is already quite aligned
def plot_gasfinder_conc_drone_alt(
  ds_gasfinder     : xr.Dataset,
  ds_flightrecords : xr.Dataset,
  light_lower      : int = 2000,
  light_upper      : int = 12000,
  igf              : int = 1,
  ifr              : int = 3,
) -> None:
  fig, ax = plt.subplots(1,2)
  # Tripod location
  ax[0].scatter(
    ds_gasfinder.isel(flight_gasf=igf)["UTM.easting_tripod"],
    ds_gasfinder.isel(flight_gasf=igf)["UTM.northing_tripod"],
    marker = "X",
    color  = "red",
  )
  gf = ds_gasfinder.isel(flight_gasf=igf)
  # Mask based on recommended values from Gasfinder2.0 manual
  mask_lightlevel = (gf["light_level"] > light_lower) \
    & (gf["light_level"] < light_upper)
  fr_interp = ds_flightrecords.isel(flight_frec=ifr).interp_like(gf.tfs[mask_lightlevel])
  # Integrated gas concentration at retro location
  ax[0].scatter(
    fr_interp["UTM.easting"],
    fr_interp["UTM.northing"],
    c=gf["gas_concentration"][mask_lightlevel],
    cmap="coolwarm",
    marker="^",
  )
  fig.colorbar(mappable=ax[0].collections[1])
  # Altitude at retro location
  ax[1].scatter(
    ds_flightrecords.isel(flight_frec=ifr)["UTM.easting"],
    ds_flightrecords.isel(flight_frec=ifr)["UTM.northing"],
    c=ds_flightrecords.isel(flight_frec=ifr)["OSD.altitude [m]"],
    cmap="cividis",
    marker="*",
  )
  fig.colorbar(mappable=ax[1].collections[0])
  legend_elements = [
    Line2D([0], [0], color="w", marker='X', markerfacecolor="red", ms=5, label='Pos. UTM tripod'),
    Line2D([0], [0], color="w", marker='^', markerfacecolor="grey", ms=5, label='Pos. measured CH4 [ppm*m]'),
  ]
  fig.legend(handles=legend_elements, loc="upper right")
  fig.show()


# --- Plot gasfinder flight 9 where all sensors were usedd
# -> check if can be used for synch by comparing aeris with gasfinder
def compare_gasfinder_aeris(
  ds_gasfinder     : xr.Dataset,
  ds_aeris         : xr.Dataset,
  ds_flightrecords : xr.Dataset,
  ds_trisonica     : xr.Dataset,
  igf              : int,
  ifr              : int,
  ia               : int,
  light_lower      : int = 2000,
  light_upper      : int = 12000,
) -> None:
  fig, ax = plt.subplots(1,3)
  # plot the altumPT photos in the background
  zarr = xr.open_dataset(os.path.join(config_plot.PATH_altumpt, config_plot.fn_thermal))
  [zarr["thermal_zarr_test"][::10,::10].plot(
    ax=a, cmap="hot", 
    vmin = zarr["thermal_zarr_test"].min(),
    vmax = zarr["thermal_zarr_test"].max(),
  ) for a in ax]
  # Tripod location
  ax[0].scatter(
    ds_gasfinder.isel(flight_gasf=igf)["UTM.easting_tripod"],
    ds_gasfinder.isel(flight_gasf=igf)["UTM.northing_tripod"],
    marker = "X",
    color  = "red",
  )
  gf = ds_gasfinder.isel(flight_gasf=igf)
  # Mask based on recommended values from Gasfinder2.0 manual
  mask_lightlevel = (gf["light_level"] > light_lower) \
    & (gf["light_level"] < light_upper)
  fr_interp = ds_flightrecords.isel(flight_frec=ifr).interp_like(gf.tfs[mask_lightlevel])
  # scatterplot of pos and gasfinder line integrated concentration
  ax[0].scatter(
    fr_interp["UTM.easting"],
    fr_interp["UTM.northing"],
    c = gf["gas_concentration"][mask_lightlevel],
    cmap="copper",
    marker="^",
  )
  # scatterplot of drone pos and altitude 
  ax[1].scatter(
    ds_flightrecords.isel(flight_frec=ifr)["UTM.easting"],
    ds_flightrecords.isel(flight_frec=ifr)["UTM.northing"],
    c=ds_flightrecords.isel(flight_frec=ifr)["OSD.altitude [m]"],
    cmap="cividis",
    marker="*",
  )
  # quiverplot of winddirection 
  domain_drone   = ds_flightrecords.isel(flight_frec=ifr).tfs
  easting_drone  = ds_flightrecords.isel(flight_frec=ifr)["UTM.easting"]
  northing_drone = ds_flightrecords.isel(flight_frec=ifr)["UTM.northing"]
  wd_tris  = ds_trisonica.isel(flight_tris=ia)["D"].interp_like(domain_drone)
  wd_drone = ds_flightrecords.isel(flight_frec=ifr)["OSD.directionOfTravel"]
  wd_corr  = (wd_tris + wd_drone)%360
  u_drone  = ds_trisonica.isel(flight_tris=ia)["U"].interp_like(domain_drone)
  v_drone  = ds_trisonica.isel(flight_tris=ia)["V"].interp_like(domain_drone)
  ax[1].quiver(
    easting_drone, 
    northing_drone, 
    u_drone, 
    v_drone, 
    domain_drone.values.astype(float),
    #angles="xy",
    angles=wd_corr,
    scale=150,
  )

  # Second corresponding aeris gas concentration timeseries
  dsa = ds_aeris.isel(flight_aeris = ia)
  drone_interp = ds_flightrecords.isel(flight_frec = ifr).interp_like(dsa.tfs)
  ax[2].scatter(
    drone_interp["UTM.easting"],
    drone_interp["UTM.northing"],
    c = dsa["CH4 (ppm)"],
    cmap="pink",
    marker="^",
  )
  # colorbar for the first row
  fig.colorbar(mappable=ax[0].collections[2], label="CH4 $[\\mathrm{ppm}\\cdot\\mathrm{m}]$")
  fig.colorbar(mappable=ax[1].collections[1], label="Alt. $[\\mathrm{m}]$")
  fig.colorbar(mappable=ax[2].collections[1], label="CH4 $[\\mathrm{ppm}]$")
  
  # Define legends
  legend_elements = [
    # First row
    Line2D([0], [0], color="w", marker='X', markerfacecolor="red", ms=5, label='Pos. UTM tripod'),
    Line2D([0], [0], color="w", marker='^', markerfacecolor="grey", ms=5, label='Pos. measured CH4 [ppm*m]'),
  ]
  fig.legend(handles=legend_elements, loc="upper right")
  fig.show()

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

