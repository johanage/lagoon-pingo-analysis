import xarray as xr
import os
from matplotlib import pyplot as plt
import pandas as pd, numpy as np
import utm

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
})

# ----- Remove short flights ----
# NOTE should have 22 in total
keepflight_idx = [int(x.values) for x in ds_flightrecords.flight_frec if x not in [15,16,21,26]]
ds_flightrecords = ds_flightrecords.isel(flight_frec = keepflight_idx)

# ---- Convert the lat-long to UTM ------
nanDA = xr.full_like(ds_flightrecords["OSD.latitude"], np.nan)
posmask = ~ds_flightrecords["OSD.latitude"].isnull()
ds_flightrecords["UTM.easting"]     = nanDA.copy()
ds_flightrecords["UTM.northing"]    = nanDA.copy()

for i in range(ds_flightrecords.sizes["flight_frec"]):
  # compute the utm for flight i
  out_utm = utm.from_latlon(
    ds_flightrecords["OSD.latitude"].isel(flight_frec=i).dropna(dim="tfs").values,
    ds_flightrecords["OSD.longitude"].isel(flight_frec=i).dropna(dim="tfs").values,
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

# 

# open aeris dataset
fn_aeris = "aeris/svalbard_aeris_all_flights.nc"
ds_aeris = xr.open_dataset(os.path.join(PATH, fn_aeris) )
ds_aeris = ds_aeris.rename({
  "flight" : "flight_aeris",
})
# open trisonica dataset
fn_trisonica = "trisonica/svalbard_trisonica_all_flights.nc"
ds_trisonica = xr.open_dataset(os.path.join(PATH, fn_trisonica) )
ds_trisonica = ds_trisonica.rename({
  "flight" : "flight_tris",
})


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
# ---------------------------------------------------------------------------

# ----- Solve using the general function implemented in time series tools ------
from timeseries_tools import overlay_timeseries

# ---- Dummy example with trigonometric functions to test offset computation
"""
dummy1 = xr.DataArray( 
  np.sin(np.linspace(0,2*np.pi,1000)),
  coords = {"tfs" : np.linspace(0,2*np.pi,1000)},
)
dummy2 = xr.DataArray(
  np.sin(np.linspace(0,2*np.pi,100)+ 0.7*np.pi), 
  coords = {"tfs" : np.linspace(0,2*np.pi,100)},  
)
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

# ---------- Computing offset for the gasfinder dataset ------------------------------------
# Computing offset for longitude
lilevel       = ds_gasfinder["light_level"].isel(flight_gasf=0)
lilevel.attrs = ds_gasfinder.attrs
pos_retro_lastflight = (78.24094, 15.75392) # (lat, lon)

# TODO compute the UTM dist in the flight records between tripod and retro (drone pos)
ds_flightrecords["dist_GF2tripod_retro"] = xr.full_like(ds_flightrecords["OSD.yaw"], np.nan)

# Establish distance function
def dist3d(xs,ys,zs):
  return ( (xs[0]-xs[1])**2 + (ys[0]-ys[1])**2 + (zs[0]-zs[1])**2 )**.5

# --- Fill in distance in the respective flights where this is relevant ---

"""
ds_fr_wgasfinder = [
  # 1 27.08.24
  ds_flightrecords.isel(flight_frec=2)
  # 2 27.08.24
  ds_flightrecords.isel(flight_frec=3)
  # 3 29.08.24
  ds_flightrecords.isel(flight_frec=8)
  # 4 29.08.24
  ds_flightrecords.isel(flight_frec=9)
  # 5 29.08.24
  ds_flightrecords.isel(flight_frec=10)
  # 6 31.08.24
  ds_flightrecords.isel(flight_frec=15)
  # 7 31.08.24
  ds_flightrecords.isel(flight_frec=16)
  # 8 31.08.24
  ds_flightrecords.isel(flight_frec=17)
  # 9 31.08.24
  ds_flightrecords.isel(flight_frec=18)
  # 10 01.09.24
  ds_flightrecords.isel(flight_frec=23)
  # 11 01.09.24
  ds_flightrecords.isel(flight_frec=24)
  # 12 01.09.24
  ds_flightrecords.isel(flight_frec=25)
  # 13 01.09.24
  ds_flightrecords.isel(flight_frec=26)
]
"""
idx_fr_gasfinder = [2, 3, 8, 9, 10, 15, 16, 17, 18, 19, 20, 21, 22]
idx_gasfinder    = [0, 1, 2, 3, 4,   5,  6,  7,  8,  9,  9,  9,  9] 
for j,i in zip(idx_gasfinder, idx_fr_gasfinder):
  ds_flightrecords["dist_GF2tripod_retro"][i] = dist3d(
   (ds_flightrecords["UTM.easting"][i], ds_gasfinder["UTM.easting_tripod"][j]),
   (ds_flightrecords["UTM.northing"][i], ds_gasfinder["UTM.northing_tripod"][j]),
   (ds_flightrecords["OSD.height [m]"][i], 1.5)
  )

# Fit an AR-model to get a "smoother" output
from statsmodels.tsa.ar_model import AutoReg
mask_lightlevel = (ds_gasfinder.isel(flight_gasf=2)["light_level"] > 2000) \
  & (ds_gasfinder.isel(flight_gasf=2)["light_level"] < 12000)
c_CH4_masked = ds_gasfinder.isel(flight_gasf=2)["gas_concentration"][mask_lightlevel].dropna(dim="tfs").to_dataframe()
# plotting rolling average of the methane concentration to inspect correlation
ds_flightrecords.isel(flight_frec=8)["dist_GF2tripod_retro"].plot()
plt.plot(c_CH4_masked.index.values-np.array([4.3e11]).astype("<m8[ns]"), c_CH4_masked.to_xarray().rolling(tfs=5).mean()["gas_concentration"])
plt.show()
"""
mod = AutoReg(
  c_CH4_masked, 
  lags  = 4, 
  #trend = "t"
)
# fit the model and plot
res = mod.fit()
fig = res.plot_predict(0,c_CH4_masked.size)
ax = fig.gca()
c_CH4_AR = ax.get_lines()[0].get_ydata()[1:]
ax.lines[0].remove()
ax.plot(c_CH4_masked.index, c_CH4_AR )
ax.plot(c_CH4_masked.index, c_CH4_masked.values )
fig.show()
"""
breakpoint()
# Sanity check plot
#fig, ax = plt.subplots(1,1)
#ds_flightrecords["dist_GF2tripod_retro"].isel(flight_frec=8).plot(ax=ax)
#(200*ds_gasfinder.isel(flight_gasf=2)["gas_concentration"].rolling(tfs=10).mean()/ds_gasfinder.isel(flight_gasf=2)["gas_concentration"].max().values ).plot(ax=ax, ms=5, ls="", marker=".")



# Compute last flight retro UTM positions from latlon
utm_retro_lastflight = utm.from_latlon(pos_retro_lastflight[0], pos_retro_lastflight[1])

# TODO compute the distance from the drone to the gasfinder per flight
# Make a DA filled with nan vals for the lat. of the retro (mostly interpolation of the drone lat.)
ds_gasfinder["lat_retro"] = xr.full_like(ds_gasfinder["gas_concentration"], np.nan)

breakpoint()
# Interpolating usen tfs as domain between gasfinder and drone records
ds_gasfinder["lat_retro"].loc[{"flight_gasf" : 0}] = ds_flightrecords["OSD.latitude"].isel(flight_frec=3).interp_like(ds_gasfinder.isel(flight_gasf=0).tfs)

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
# create merged datset
ds_merged = xr.merge([
  ds_flightrecords,
  ds_aeris,
  ds_trisonica,
  ds_gasfinder
])
# rename illegal variable names, e.g. not allowed to use /
ds_merged = ds_merged.rename_vars({key : key.replace("/", "_") for key in ds_merged.keys() if "/" in key})

# save merged dataset
ds_merged.to_netcdf(
  os.path.join(PATH, "svalbard_merged.nc"),
  format = "NETCDF4",
  engine = "netcdf4",
)

