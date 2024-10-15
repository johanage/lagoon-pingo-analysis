import xarray as xr
import os
from matplotlib import pyplot as plt
import pandas as pd, numpy as np
# define the root and relevant local directories
ROOT = "/home/johanfag/"
local = "Projects/lagoon-pingo-analysis"
PATH = os.path.join(ROOT, local)

# open the flight record dataset
fn_flightrecords = "flight_records/svalbard_flightrecords.nc"
ds_flightrecords = xr.open_dataset(os.path.join(PATH, fn_flightrecords) )
# NOTE from CEST to UTC
ds_flightrecords["datetime"] = ds_flightrecords["datetime"] - np.array([2]).astype("<m8[h]")
ds_flightrecords = ds_flightrecords.rename({
  "flight" : "flight_frec",
  #"index"  : "index_frec"
})
# open aeris dataset
fn_aeris = "aeris/svalbard_aeris_all_flights.nc"
ds_aeris = xr.open_dataset(os.path.join(PATH, fn_aeris) )
ds_aeris = ds_aeris.rename({
  "flight" : "flight_aeris",
  #  "index"  : "index_aeris"
})
# open trisonica dataset
fn_trisonica = "trisonica/svalbard_trisonica_all_flights.nc"
ds_trisonica = xr.open_dataset(os.path.join(PATH, fn_trisonica) )
ds_trisonica = ds_trisonica.rename({
  "flight" : "flight_tris",
  #  "index"  : "index_tris"
})


# open gasfinder dataset
fn_gasfinder = "gasfinder/svalbard_gasfinder_all_flights.nc"
ds_gasfinder = xr.open_dataset(os.path.join(PATH, fn_gasfinder) )
ds_gasfinder = ds_gasfinder.rename({
  "flight" : "flight_gasf",
  #  "index"  : "index_gasf"
})

# ---- Comput the delta T
# plot the time stamps as a sanity check
"""fig, axs = plt.subplots(3,4)
[axs[0,i].set_title(t) for i,t in enumerate(["Flight records", "Aeris", "Trisonica", "Gasfinder"]) ]
[axs[1,i].set_title(t) for i,t in enumerate(["TFS"]*4) ]
[axs[2,i].set_title(t) for i,t in enumerate(["$\Delta t [ns]$"]*4) ]
"""
# iterate through all flights and do
#  - compute dt
#  - correct for jumps in the time stamp
#  - plot the time stamps vs. index
#  - plot the time step lenghts as a histogram (in ns)
"""for i, (ds, timekey, fkey, ikey) in enumerate(zip(
  [ds_flightrecords, ds_aeris, ds_trisonica, ds_gasfinder],
  ["datetime", "Time Stamp", "Time", "date_time"],
  ["flight_frec", "flight_aeris", "flight_tris", "flight_gasf"],
  #["index_frec", "index_aeris", "index_tris", "index_gasf"],
  ["tfs"]*4,
)):
  # check the logging freq of the drone
  ds["dt"] = xr.full_like(ds[timekey].astype(float), np.nan)
  for j in range(ds.sizes[fkey]):
    # store time stamp in temp variable
    time = ds.isel({fkey : j})[timekey]
    # make mask for NaN-values
    masknan = ~time.isnull()
    # compute the time step length in ns
    dt = time[masknan][1:].values - time[masknan][:-1].values
    # store the time step length in each dataset
    index_key_dt = ds[ikey].isel({ikey : masknan.cumsum()[masknan][:-1]-1 })
    ds["dt"].loc[{fkey:j, ikey : index_key_dt}] = dt
    
    # ----- TODO --------
    # -> histogram can be outside the loop (just dropna)
    # -> lines can be plotted by a oneliner
    # plot the time vs. index
    axs[0,i].plot(ds[timekey].isel({fkey : j}))
    # plot hist over delta t
    ds["dt"].isel({fkey : j}).plot.hist(ax=axs[2,i])
    # print flight duration in minutes
    if timekey == "Time Stamp":
      breakpoint()
    d_max_min = time[masknan].max().astype(float).values - time[masknan].min().astype(float).values
    print("Flight ", j, "Timekey : ", timekey, ", max - min", d_max_min*1e-9/60)
    
"""

""" --------- Hardcoded solution ----------------------------------
      -> now fixed in the original read scripts
  # ---------- Establish equidistant global coordinates ------------
  # -> based on the sampling rate of the sensors
  # -> global time coordinate is time from start (tfs)
  # -> facilitate interpolation between datasets
  # -> every flight has shared time coordinates
  
  # NOTE mean was just a quick choice - check if other statistics like median is better
  sr = ds["dt"].median()#.mean()
  # want sampling rate rounded to 2 decimals in seconds (not nanosec.)
  sr = np.round(sr.astype(float)*1e-9, decimals=2)
  # ---- Round to 1s sampling time for Aeris
  if timekey == "Time Stamp":
    sr = np.round(sr.astype(float)*1e-9, decimals=1)
  else:
    sr = np.round(sr.astype(float)*1e-9, decimals=2)
  ds.attrs["median_sampling_rate"] = sr.values
  # equidist times
  key_index  = [k for k in ds.dims if "index" in k][0]
  time_equidist = xr.date_range(
    start   = time.values[0], 
    periods = ds.sizes[key_index],
    freq    = "%.2fs"%sr,
  )
  tfs = time_equidist - time_equidist[0]
  ds["tfs"] = (key_index, tfs)
  axs[1,i].plot(ds["tfs"])
  """

#fig.show()

# ----- Hardcode the median sampling rates into the dataset attributes -----
ds_flightrecords.attrs["median_sampling_rate"] = 0.1
ds_aeris.attrs["median_sampling_rate"]         = 1
ds_trisonica.attrs["median_sampling_rate"]     = 0.05
ds_gasfinder.attrs["median_sampling_rate"]     = 1

# ------------- Inspection before synchronizing trisonica to drone ------------
# plot the common variables drone: pitch and roll of the drone, wind speed
fprev, axes_prev = plt.subplots(2,3)
# NOTE: flight 0 for the drone was with the AltumPT camera
[axes_prev[0,i].plot(
  ds_flightrecords.isel(flight_frec=1)["datetime"], 
  ds_flightrecords.isel(flight_frec=1)[key], 
) for i, key in enumerate(["OSD.pitch", "OSD.roll", "WEATHER.windSpeed [m_s]"]) ]
# plot common variables trisonica
[axes_prev[1, i].plot(
  ds_trisonica.isel(flight_tris=0)["Time"], 
  ds_trisonica.isel(flight_tris=0)[key], 
) for i,key in enumerate(["PI", "R0", "S"]) ]
fprev.show()
# ------------ Synchronozing trisonica to drone ---------------------------
# Plan:
# 1. Use robust peak detection to determine the response when the drone is armed. i
#    NOTE: The hypothesis is that the first peak in the data is when the drone is armed, i.e. when the drone flight record start.
# 2. Determine trisonica roughly time stamp offset by comparison of the time at the spike detection (arguably left side of spike as this is the time when the drone starts its propellers and records/log).
# 3. Resample / interpolate the data with the highest frequency (e.g. trisonica with 20Hz sr vs. 10Hz sr for the drone)
# 4. Estimate and apply offset by maximising the correlation between the time series now that they have the same distance between "sampled" points.
# 5. Do for as many variables as possible to check for consistent offset.
# ---------------- Plan stop -----------------------------------------------------
# ----- Solve using the general function implemented in time series tools ------
from timeseries_tools import overlay_timeseries
#ds_flightrecords = ds_flightrecords.swap_dims({"index_frec" : "tfs"})
#ds_trisonica = ds_trisonica.swap_dims({"index_tris" : "tfs"})

# dummy example with trigonometric functions to test offset computation
"""
dummy1 = xr.DataArray( 
  np.sin(np.linspace(0,2*np.pi,1000)),
  coords = {"tfs" : np.linspace(0,2*np.pi,1000)},
)
dummy2 = xr.DataArray(
  np.sin(np.linspace(0,2*np.pi,100)+ 0.7*np.pi), 
  coords = {"tfs" : np.linspace(0,2*np.pi,100)},  
)
breakpoint()
out_dummy = overlay_timeseries(
  da1 = dummy1,
  da2 = dummy2,
  offset_coarse = 0,
)
"""

# -------- Compute offset based on the wind speed --------------
Strisonica       = ds_trisonica["S"].isel(flight_tris=0); 
Strisonica.attrs = ds_trisonica.attrs
Sdrone           = ds_flightrecords["WEATHER.windSpeed [m_s]"].isel(flight_frec=1); 
Sdrone.attrs     = ds_flightrecords.attrs
out_windspeed    = overlay_timeseries(
  da1 = Strisonica,
  da2 = Sdrone,
  lag = 2000,      # |
  influence = 0.5, # | - Default values in the function
  threshold = 7,   # |
)

# ----------- Compute offsets for other variables ----------------

# Pitch
pitch_trisonica       = ds_trisonica["PI"].isel(flight_tris=0)
pitch_trisonica.attrs = ds_trisonica.attrs
pitch_drone           = ds_flightrecords["OSD.pitch"].isel(flight_frec=1)
pitch_drone.attrs     = ds_flightrecords.attrs
out_pitch             = overlay_timeseries(
  da1 = pitch_trisonica,
  da2 = pitch_drone,
  offset_coarse = out_windspeed[0].values,
)

# Roll
roll_trisonica       = ds_trisonica["R0"].isel(flight_tris=0)
roll_trisonica.attrs = ds_trisonica.attrs
roll_drone           = ds_flightrecords["OSD.roll"].isel(flight_frec=1)
roll_drone.attrs     = ds_flightrecords.attrs
out_roll             = overlay_timeseries(
  da1 = roll_trisonica,
  da2 = roll_drone,
  offset_coarse = out_windspeed[0].values,
)
# ------------- Inspection after synchronizing trisonica to drone ------------
# plot the common variables drone: pitch and roll of the drone, wind speed
f, axes = plt.subplots(1,3)
# plot all common variables to check if offset is plausible
offset_trisonica = out_windspeed[0]
offset_xcorrmax  = np.median(
  [x.astype(float).values*1e-9 for x in [
    out_pitch[1],
    out_roll[1],
    out_windspeed[1]
  ]]
) # out_windspeed[1]
offset_xcorrmax = (1e9*offset_xcorrmax).astype("<m8[ns]")
ds_trisonica["tfs"] = ds_trisonica["tfs"] + offset_trisonica - offset_xcorrmax
# NOTE: flight 0 for the drone was with the AltumPT camera
palette1 = ["#ff5733", "#33dbff", "#75ff33"]
palette2 = ["#ff1733", "#331bff", "#499f20"]
# plot common variables trisonica
[axes[i].plot(
  ds_trisonica.isel(flight_tris=0)["tfs"],
  ds_trisonica.isel(flight_tris=0)[key], 
  label = key,
  color = palette2[i],
  alpha = 0.5,
) for i, key in enumerate(["PI", "R0", "S"]) ]
# plot the drone variables
[axes[i].plot(
  ds_flightrecords.isel(flight_frec=1)["tfs"],
  ds_flightrecords.isel(flight_frec=1)[key],
  label = key,
  color = palette1[i],
) for i, key in enumerate(["OSD.pitch", "OSD.roll", "WEATHER.windSpeed [m_s]"]) ]

masknan = ~ds_flightrecords["OSD.pitch"].isel(flight_frec=1).isnull()
[ax.set_xlim(0,ds_flightrecords["tfs"][masknan][-1]) for ax in axes.flatten()]
f.legend()
f.show()

# ------ Synchronise Aeris MIRA Strato with the drone flight records ------------
# swapdims from index to time from start (tfs)
offset_aeris_coarse = (
    ds_aeris["Time Stamp"].isel(flight_aeris=0)[0] \
    - \
    ds_flightrecords["datetime"].isel(flight_frec=1)[0]
)
# the aeris sensor starts logging when the drone power is turned on
# NOTE i.e. befor the drone is armed and the flight record starts
ds_aeris["tfs"] = ds_aeris["tfs"] - abs(offset_aeris_coarse)

# Computing offset for latitude
lat_aeris       = ds_aeris["Latitude"].isel(flight_aeris=0)
lat_aeris.attrs = ds_aeris.attrs
lat_drone       = ds_flightrecords["OSD.latitude"].isel(flight_frec=1)
lat_drone.attrs = ds_flightrecords.attrs
out_lat         = overlay_timeseries(
  da1 = lat_drone,
  da2 = lat_aeris, # aeris sr = 1/10 drone sr
  offset_coarse = np.array(0).astype("<m8[ns]"),
)

# Computing offset for longitude
lon_aeris       = ds_aeris["Longitude"].isel(flight_aeris=0)
lon_aeris.attrs = ds_aeris.attrs
lon_drone       = ds_flightrecords["OSD.longitude"].isel(flight_frec=1)
lon_drone.attrs = ds_flightrecords.attrs
out_lon         = overlay_timeseries(
  da1 = lon_drone,
  da2 = lon_aeris, # aeris sr = 1/10 drone sr
  offset_coarse = np.array(0).astype("<m8[ns]"),
)

# --- Correcting offset in the Aeries domain ----
ds_aeris["tfs"] = ds_aeris["tfs"] - np.mean([out_lat[1].values, out_lon[1].values])

breakpoint()

# ---- Merge datasets ------ #
# create merged datset
ds_merged = xr.merge([
  ds_flightrecords,
  ds_aeris,
  ds_trisonica,
  ds_gasfinder
])

# ---------- Computing offset for the gasfinder dataset
# Computing offset for longitude
lilevel       = ds_gasfinder["light_level"].isel(flight_gasf=0)
livevel.attrs = ds_aeris.attrs

# TODO append the location of the tripod per flight to the dataset

# TODO compute the distance from the drone to the gasfinder per flight

# TODO use correlation between distance between drone and gasfinder to find to compute the offset

_drone     = ds_flightrecords["OSD.longitude"].isel(flight_frec=1)
lon_drone.attrs = ds_flightrecords.attrs
out_lon         = overlay_timeseries(
  da1 = lon_drone,
  da2 = lon_aeris, # aeris sr = 1/10 drone sr
  offset_coarse = np.array(0).astype("<m8[ns]"),
)

# rename illegal variable names, e.g. not allowed to use /
ds_merged = ds_merged.rename_vars({key : key.replace("/", "_") for key in ds_merged.keys() if "/" in key})


# save merged dataset
ds_merged.to_netcdf(
  os.path.join(PATH, "svalbard_merged.nc"),
  format = "NETCDF4",
  engine = "netcdf4",
)

