import xarray as xr
import os
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd, numpy as np
import utm
from config import PATH, DATAPATH
import config
import matplotlib

from timeseries_tools import overlay_timeseries


matplotlib.use("qt5agg")
# open the flight record dataset
fn_flightrecords = "flight_records/svalbard_flightrecords.nc"
ds_flightrecords = xr.open_dataset(os.path.join(PATH, fn_flightrecords) )
# NOTE from CEST to UTC
ds_flightrecords["datetime"] = ds_flightrecords["datetime"] - np.array([2]).astype("<m8[h]")
ds_flightrecords = ds_flightrecords.rename({
  "flight" : "flight_frec",
})

# ----- Remove short flights ----
# NOTE should have 23 in total
keepflight_idx = [int(x.values) for x in ds_flightrecords.flight_frec if x not in [15,16,21,26]]
ds_flightrecords = ds_flightrecords.isel(flight_frec = keepflight_idx)

# ---- Convert the lat-long to UTM ------
#nanDA = xr.full_like(ds_flightrecords["OSD.latitude"], np.nan)
nanDA = xr.full_like(ds_flightrecords["RTK.aircraftLatitude"], np.nan)
#posmask = ~ds_flightrecords["OSD.latitude"].isnull()
posmask = ~ds_flightrecords["RTK.aircraftLatitude"].isnull()
ds_flightrecords["UTM.easting"]     = nanDA.copy()
ds_flightrecords["UTM.northing"]    = nanDA.copy()

for i in range(ds_flightrecords.sizes["flight_frec"]):
  # compute the utm for flight i
  out_utm = utm.from_latlon(
    #ds_flightrecords["OSD.latitude"].isel(flight_frec=i).dropna(dim="tfs").values,
    ds_flightrecords["RTK.aircraftLatitude"].isel(flight_frec=i).dropna(dim="tfs").values,
    #ds_flightrecords["OSD.longitude"].isel(flight_frec=i).dropna(dim="tfs").values,
    ds_flightrecords["RTK.aircraftLongitude"].isel(flight_frec=i).dropna(dim="tfs").values,
  )
  # compute last index that is not nan-valued
  nonanidx = posmask.isel(flight_frec=i).sum(dim="tfs").values
  # assign the coordinates to the nonan coordinates
  (
    ds_flightrecords["UTM.easting"][i,:nonanidx], 
    ds_flightrecords["UTM.northing"][i,:nonanidx],  
    ds_flightrecords.attrs["UTM.zone_number"],  
    ds_flightrecords.attrs["UTM.zone_letter"],  
  ) = (
    out_utm[0],
    out_utm[1],
    out_utm[2],
    out_utm[3],
  )

# compute x and y speed from UTM coordinates and dt
ds_flightrecords["vx_computed"] = xr.full_like(ds_flightrecords["OSD.xSpeed [m_s]"], np.nan)
ds_flightrecords["vy_computed"] = xr.full_like(ds_flightrecords["OSD.xSpeed [m_s]"], np.nan)
def fvelocity(
  r : xr.DataArray, 
  t : xr.DataArray,
) -> xr.DataArray:
  dr = r[:,1:] - r[:,:-1]
  #dt = (t[1:] - t[:-1]).astype(np.float64)*1e-9 # get dt in ns
  dt = (t[:,1:] - t[:,:-1]).astype(np.float64)*1e-9 # get dt in ns
  return dr / dt # return vel. in m/s

# include in the dataset
ds_flightrecords["vx_computed"][:,:-1] = fvelocity(
  ds_flightrecords["UTM.easting"].to_numpy(),
  #ds_flightrecords["tfs"].to_numpy(),
  ds_flightrecords["datetime"].to_numpy(),
)
ds_flightrecords["vy_computed"][:, :-1] = fvelocity(
  ds_flightrecords["UTM.northing"].to_numpy(),
  #ds_flightrecords["tfs"].to_numpy(),
  ds_flightrecords["datetime"].to_numpy(),
)

# add infrastructure for masks in the merged dataset
list_sensorsetup_classes = list(config.dict_sensorsetup.values())
ds_flightrecords["sensorsetup"] = ("flight_frec", list_sensorsetup_classes)
list_flightpattern_classes = list(config.dict_flightpatterns.values())
ds_flightrecords["flightpattern"] = ("flight_frec", list_flightpattern_classes)

from plot_tools import compare_gradvel_dronevel
compare_gradvel_dronevel(ds_flightrecords, 1)
i
# open gasfinder dataset
fn_gasfinder = "gasfinder/svalbard_gasfinder_all_flights.nc"
ds_gasfinder = xr.open_dataset(os.path.join(PATH, fn_gasfinder) )
ds_gasfinder = ds_gasfinder.rename({
  "flight" : "flight_gasf",
})

# make empty utm tripod positions
ds_gasfinder["UTM.easting_tripod"]  = xr.full_like(ds_gasfinder["lat_tripod"], np.nan)
ds_gasfinder["UTM.northing_tripod"] = xr.full_like(ds_gasfinder["lat_tripod"], np.nan)
# fill in tripod utm pos
for i in range(ds_gasfinder.sizes["flight_gasf"]):
  # compute the utm for flight i
  out_utm = utm.from_latlon(
    ds_gasfinder["lat_tripod"].isel(flight_gasf=i).values,
    ds_gasfinder["lon_tripod"].isel(flight_gasf=i).values,
  )
  # assign the coordinates to the nonan coordinates
  (
    ds_gasfinder["UTM.easting_tripod"][i], 
    ds_gasfinder["UTM.northing_tripod"][i],  
    ds_gasfinder.attrs["UTM.zone_number"],  
    ds_gasfinder.attrs["UTM.zone_letter"],  
  ) = (
    out_utm[0],
    out_utm[1],
    out_utm[2],
    out_utm[3],
  )
# ----- Hardcoded the median sampling rates into the dataset attributes -----
ds_flightrecords.attrs["median_sampling_rate"] = 0.1
ds_gasfinder.attrs["median_sampling_rate"]     = 1

# -----------------------------------------------------------------------------------------------
# ------------  Computing the gasfinder offset   ------------------------------------------------
# -----------------------------------------------------------------------------------------------

# TODO ---------- Computing offset for the gasfinder dataset ------------------------------------
# Computing offset for longitude
lilevel       = ds_gasfinder["light_level"].isel(flight_gasf=0)
lilevel.attrs = ds_gasfinder.attrs
pos_retro_lastflight = (78.24094, 15.75392) # (lat, lon)
# Compute last flight retro UTM positions from latlon
utm_retro_lastflight = utm.from_latlon(pos_retro_lastflight[0], pos_retro_lastflight[1])

# TODO compute the UTM dist in the flight records between tripod and retro (drone pos)
ds_flightrecords["dist_GF2tripod_retro"] = xr.full_like(ds_flightrecords["OSD.yaw"], np.nan)

# Establish distance function
def dist3d(xs,ys,zs):
  return ( (xs[0]-xs[1])**2 + (ys[0]-ys[1])**2 + (zs[0]-zs[1])**2 )**.5

# --- Fill in distance in the respective flights where this is relevant ---
from plot_tools import plot_gasfinder_dist_retro_tripod
idx_fr_gasfinder = [2, 3, 8, 9, 10, 15, 16, 17, 18, 19, 20, 21, 22]
idx_gasfinder    = [0, 1, 2, 3, 4,   5,  6,  7,  8,  9,  9,  9,  9] 
for j,i in zip(idx_gasfinder, idx_fr_gasfinder):
  ds_flightrecords["dist_GF2tripod_retro"][i] = dist3d(
   (ds_flightrecords["UTM.easting"][i], ds_gasfinder["UTM.easting_tripod"][j]),
   (ds_flightrecords["UTM.northing"][i], ds_gasfinder["UTM.northing_tripod"][j]),
   # NOTE assuming that the tripod height was at 1.5 m
   #(ds_flightrecords["OSD.height [m]"][i], 1.5)
   ( (ds_flightrecords["RTK.aircraftEllipsoidalHeight [m]"] - ds_flightrecords["RTK.aircraftGeoidHeight [m]"])[i], 1.5)
  )

# Check for correllation between measured int. ch4 conc. with distance between retro and laser
plot_gasfinder_dist_retro_tripod(
  ds_gasfinder,
  ds_flightrecords,
  idx_fr_gasfinder,
  idx_gasfinder,
)

# Sanity check plot
# -> use flight_gasf = 1 <--> flight_frec=3 because it is already quite aligned
from plot_tools import plot_gasfinder_conc_drone_alt
plot_gasfinder_conc_drone_alt(
  ds_gasfinder,
  ds_flightrecords,
  igf = 1, # index gasfinder
  ifr = 3, # index flightrecords
)

# --- Plot gasfinder flight 9 where all sensors were used
# -> check if can be used for synch by comparing aeris with gasfinder
"""
from plot_tools import compare_gasfinder_aeris
for igf, ifr, ia in zip([9,9,9,9], [19,20,21,22], [9,10,11,12]): 
  compare_gasfinder_aeris(
    ds_gasfinder,
    ds_aeris,
    ds_flightrecords,
    ds_trisonica,
    igf,
    ifr,
    ia,
  )
"""

# Interpolating usen tfs as domain between gasfinder and drone records
#ds_gasfinder["lat_retro"].loc[{"flight_gasf" : 0}] = ds_flightrecords["OSD.latitude"].isel(flight_frec=3).interp_like(ds_gasfinder.isel(flight_gasf=0).tfs)

# TODO use correlation between distance between drone and gasfinder to find to compute the offset

# ----- Compute offset between gasfinder and drone based one
# -> correlation between light level and distance between the drone and gasfinder
# -> -- || --            
dist_drone       = ds_flightrecords["OSD.longitude"].isel(flight_frec=1)
dist_drone.attrs = ds_flightrecords.attrs
out_gasfinder    = overlay_timeseries(
  da1 = lilevel,
  da2 = dist_drone, # aeris sr = 1/10 drone sr
  offset_coarse = np.array(0).astype("<m8[ns]"),
)
# ---- Merge datasets ------ #

# Rename dims before merge
iflights_aeris_trisonica = [1, 4, 5, 6, 7, 11, 12, 13, 14, 19, 20, 21, 22]
iflights_gasfinder       = [int(x) for x in ds_flightrecords.flight_frec if x not in iflights_aeris_trisonica]
ds_drone_at = ds_flightrecords.loc[{"flight_frec" : iflights_gasfinder}].rename({"flight_frec" : "flight"})
# create merged datset
ds_merged = xr.merge([ds_gasfinder, ds_drone_at])
breakpoint()

# rename illegal variable names, e.g. not allowed to use /
ds_merged = ds_merged.rename_vars({key : key.replace("/", "_") for key in ds_merged.keys() if "/" in key})

# add new data arays to the merged dataset
ds_merged["ucorr"] = Ucorr
ds_merged["vcorr"] = Vcorr
ds_merged["wcorr"] = Wcorr


for iflight in ds_merged.flight.values:
  fig, axs = plt.subplots(1,2)
  scat = axs[0].scatter(
    ds_merged.isel(flight = iflight)["UTM.easting"], 
    ds_merged.isel(flight = iflight)["UTM.northing"], 
    c=ds_merged["CH4 (ppm)"].isel(flight = iflight)
  )
  plt.colorbar(scat, ax=axs[0])
  #ds_merged["OSD.height [m]"].isel(flight = iflight).plot(marker = "o", ax=axs[1]); plt.show()
  (ds_merged["RTK.aircraftEllipsoidalHeight [m]"] - ds_merged["RTK.aircraftGeoidHeight [m]"]).isel(flight = iflight).plot(marker = "o", ax=axs[1]); plt.show()
  fig.tight_layout()

# save merged dataset
ds_merged.to_netcdf(
    #os.path.join(PATH, "svalbard_merged.nc"),
  os.path.join(DATAPATH, "svalbard_merged.nc"),
  format = "NETCDF4",
  engine = "netcdf4",
)
