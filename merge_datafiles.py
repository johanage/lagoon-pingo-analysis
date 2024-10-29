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
# NOTE should have 23 in total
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

# open aeris dataset
fn_aeris = "aeris/svalbard_aeris_all_flights.nc"
ds_aeris = xr.open_dataset(os.path.join(PATH, fn_aeris) )
ds_aeris = ds_aeris.rename({
  "flight" : "flight_aeris",
})

# make empty utm tripod positions
ds_aeris["UTM.easting"]  = xr.full_like(ds_aeris["Latitude"], np.nan)
ds_aeris["UTM.northing"] = xr.full_like(ds_aeris["Latitude"], np.nan)
posmask = ~ds_aeris["Latitude"].isnull()
# fill in tripod utm pos
for i in range(ds_aeris.sizes["flight_aeris"]):
  # compute the utm for flight i
  out_utm = utm.from_latlon(
    ds_aeris["Latitude"].isel(flight_aeris=i).dropna(dim="tfs").values,
    ds_aeris["Longitude"].isel(flight_aeris=i).dropna(dim="tfs").values,
  )
  # assign the coordinates to the nonan coordinates
  nonanidx = posmask.isel(flight_aeris=i).sum(dim="tfs").values
  (
    ds_aeris["UTM.easting"][i,:nonanidx], 
    ds_aeris["UTM.northing"][i,:nonanidx],  
    ds_aeris.attrs["UTM.zone_number"],  
    ds_aeris.attrs["UTM.zone_letter"],  
  ) = (
    out_utm[0],
    out_utm[1],
    out_utm[2],
    out_utm[3],
  )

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

# -------------------------------------------------------------------------
#                  Computing the trisonica offset
# -------------------------------------------------------------------------
# -> first a rought correction usign the start time difference for first flight as offset
ds_trisonica["Time"] = (\
  ds_trisonica["Time"] \
  - (ds_trisonica["Time"].dropna(dim="tfs")[0,0] - ds_flightrecords["datetime"].dropna(dim="tfs")[1,0]) \
)

# ------------- Inspection before synchronizing trisonica to drone ------------
# plot the common variables drone: pitch and roll of the drone, wind speed
#"""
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
f, axes = plt.subplots(1,3)
# plot the common variables drone: pitch and roll of the drone, wind speed
offset_trisonica = out_windspeed[0]
offset_xcorrmax  = out_pitch[1] 
# offset_xcorrmax = np.median(
#  [x.astype(float).values*1e-9 for x in [
#    out_pitch[1],
#    out_roll[1],
#    out_windspeed[1]
#  ]]
#) 

# ------------------ Correct Trisonica offset -----------------------------------
# TODO the correlation offset is based on the magnitude of the wind speed 
# TODO -> but the wind speed measured by Trisonica does not take the drone movement into account
# TODO -> therefore
# -> both tfs and timestamp
ds_trisonica["tfs"] = ds_trisonica["tfs"] + offset_trisonica - offset_xcorrmax
breakpoint()
ds_trisonica["Time"] = (\
  ds_trisonica["Time"] \
  #- (ds_trisonica["Time"].dropna(dim="tfs")[0,0] - ds_flightrecords["datetime"].dropna(dim="tfs")[1,0]) \
  + offset_trisonica - offset_xcorrmax # after setting algning first nonan times
)

# NOTE: flight 0 for the drone was with the AltumPT camera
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
breakpoint()

# --------------- Split the Trisonica dataset -------------------------
# -> start with plotting all : in total 11 flights from raw log
# --> one flight each time the trisonica was turned on and off
itris_flights      = [0, 2, 2, 3, 3,  6,  6,  7,  7,  8,  8,  9,  9]
idrone_trisflights = [1, 4, 5, 6, 7, 11, 12, 13, 14, 19, 20, 21, 22]
# Explanation:
# 0: 2x flights 26.08.24
# 2: 2x flights 28.08.24, 1st half, should be drone flights 4, 5
# 3: 2x flights 28.08.24, 2nd half, should be drone flights 6, 7
# 6: 2x flights 30.08.24, 1st half, should be drone flights 11,12
# 7: 2x flights 30.08.24, 2nd half, should be drone flights 13,14
# 8: 2x flights 01.09.24, 1st half, should be drone flights 19,20
# 9: 2x flights 01.09.24, 2nd half, should be drone flights 21,22
itirs_noflight = [1,4,5,10]
# -> logs between 2-10 min : might be useful for more temporal information

# ---- Plot the time series of trisonica and drone, e.g. a common variable
fig, ax = plt.subplots(1,1)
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
trisonica_split_datetimes = [pd.to_datetime(x, dayfirst=True) for x in (
  # give start and end times in datetime format for each split
  "28.08.24 15:53:30.00", "28.08.24 16:12:00.00", # 1
  "28.08.24 16:13:00.00", "28.08.24 16:32:10.00", # 2
  "28.08.24 16:38:30.00", "28.08.24 17:02:30.00", # 3
  "28.08.24 17:04:00.00", "28.08.24 17:22:50.00", # 4
  # 30.08.24
  "30.08.24 14:18:30.00", "30.08.24 14:39:10.00", # 5
  "30.08.24 14:41:05.00", "30.08.24 15:06:30.00", # 6
  "30.08.24 15:12:00.00", "30.08.24 15:38:00.00", # 7
  "30.08.24 15:40:00.00", "30.08.24 16:05:00.00", # 8
  # 01.09.24
  "01.09.24 12:35:00.00", "01.09.24 12:57:00.00", # 9
  "01.09.24 12:58:00.00", "01.09.24 13:22:10.00", # 10
  "01.09.24 13:23:00.00", "01.09.24 13:45:00.00", # 11
  "01.09.24 13:46:30.00", "01.09.24 14:16:00.00", # 12
)] 
ax.vlines(trisonica_split_datetimes, ymin = -15, ymax = 10, color="black", ls="dashed")
breakpoint()

# iterate through all splits
trisonica_splits = []
# add the first flight outside the loop
trisonica_splits.append(ds_trisonica.isel(
    flight_tris=0, tfs=ds_trisonica.isel(flight_tris=0).tfs>=0
))
gbins_trisonica = ds_trisonica.groupby_bins("Time", trisonica_split_datetimes)
# TODO save the intermediate time series as these (can) contain valuable temporal statistics
# define a leftover list for temporal statistics when drone i not armed but trisonica still logs
trisonica_leftovers = []
dtris = [v for v in ds_trisonica.sizes.values()]
def sel_gbins_window(ds, gbins, key, shape, flightkey="flight_tris", timekey="tfs"):
  """
  -> Assumes 2D shape (flight, time)
  -> Made for splitting data arrays for defined timestamp window
  """
  idx_flat   = gbins.groups[key]
  idx_flight = np.floor(np.array(gbins.groups[key]) / (shape[0]*shape[1]) * shape[0])
  idx_tfs    = idx_flat - idx_flight * shape[1]
  idx_flight = idx_flight.astype(int)
  idx_tfs    = idx_tfs.astype(int)
  # degenerate keys not allowed so stores last tfs index at correct flight index
  dict_end   = dict(zip(idx_flight, idx_tfs))
  # -> for start indices have to reverse the zipping
  dict_start = dict(zip(idx_flight[::-1], idx_tfs[::-1])) 
  windows = []
  tlast = np.array([0]).astype("<m8[ns]")
  for fidx in dict_end.keys():
    dsw = ds.isel({
      flightkey : fidx, 
      timekey   : slice(dict_start[fidx], dict_end[fidx]),
    })
    # TODO add tfs endpoint from prev ds to next tfs start point
    dsw[timekey] = dsw[timekey] - dsw[timekey][0] + tlast
    tlast = dsw[timekey][-1]
    windows.append(dsw)
  ds_window = xr.concat(windows, dim=timekey)
  return ds_window

# ----- Synchronize each trisonica flight -------------------------------------------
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

# ------------ Splitting and synching trisonica dataset ----------------------------
for i, key in enumerate([k for k in gbins_trisonica.groups.keys()]):
  # NOTE only even indices is flights and odd correspond to time between flights
  if not i%2:
    trisonica_window = sel_gbins_window(
      ds    = ds_trisonica, 
      gbins = gbins_trisonica, 
      key   = key, 
      shape = dtris
    )
    # removie duplicates in domain
    trisonica_window = trisonica_window.drop_duplicates(dim="tfs")
    # pitch trisonica
    pitch_trisonica = trisonica_window["PI"].rolling(tfs=20).mean()
    # associated pitch drone
    ifr = idrone_trisflights[i//2+1]
    print(ifr)
    pitch_drone = ds_flightrecords.isel(flight_frec=ifr)["OSD.pitch"] 
    offset_coarse, offset_fine, da_corrected = overlay_timeseries(
      da1 = pitch_trisonica,
      da2 = pitch_drone,
      offset_coarse = np.array(0).astype("<m8[ns]"),
    )
    plt.vlines(offset_fine, -10,10, ls="dashed", color="black")
    pitch_trisonica.plot(label="TriSonica")
    ds_flightrecords.isel(flight_frec=ifr)["OSD.pitch"].plot(label="Drone")
    pitch_trisonica["tfs"] = pitch_trisonica["tfs"] - offset_fine - np.array([500], "<m8[ms]")
    pitch_trisonica.plot(label="Corrected TriSonica"); plt.legend(); plt.show()
    breakpoint()
    
    # correct for the offset
    # NOTE offset always positive because splits were defined before drone was armed (rec. starts)
    # NOTE subtracting 1s additionally becuase we used 20 timeframes rolling avg. to compute offset
    trisonica_window["tfs"] = trisonica_window["tfs"] - offset_fine - np.array([1], "<m8[s]")
    trisonica_splits.append( trisonica_window )

# check duplicates before concatinating
fig, ax = plt.subplots(1,1)
[ax.scatter(ds["Time"][ds.indexes["tfs"].duplicated()], ds["S"][ds.indexes["tfs"].duplicated()], marker="o", label=i) for i, ds in enumerate(trisonica_splits) if ds.indexes["tfs"].duplicated().sum()
!= 0]
[ax.text(ds["Time"][ds.indexes["tfs"].duplicated()], ds["S"][ds.indexes["tfs"].duplicated()],"%s"%ds["Time"][ds.indexes["tfs"].duplicated()].values.astype(str)) for i, ds in enumerate(trisonica_splits) if ds.indexes["tfs"].duplicated().sum() !=0]
fig.legend(); fig.show()
# NOTE for some reason the logger has duplicates at HH:16:39.7***, maybe this is a time where it resets or does something particular
# NOTE all domain duplicates were NaNs

# ----- Merging the trisonica dataset --------
ds_trisonica = xr.concat([ds.drop_duplicates(dim="tfs") for ds in trisonica_splits], dim="flight_tris"); del trisonica_splits
for ifr, itr in zip(idrone_trisflights, range(13)):
  fig = plot_trisonica_checksynch(ds_flightrecords, ds_trisonica, ifr, itr)
  fig.savefig(os.path.join(
    "/home/johanfag/Pictures/svalbard_plots/temp", 
    "droneflight_%i_trisonicaflight_%i_checksynch.png"%( ifr, itr ),
  ))
  fig.show()
  breakpoint()


# ------ Sanity check: visualise the wind direction as a vector at drone positions -----
# NOTE this only works if the datasets are synched wrt. tfs as domain!!
domain1   = ds_flightrecords.isel(flight_frec=1).tfs
easting1  = ds_flightrecords.isel(flight_frec=1)["UTM.easting"]
northing1 = ds_flightrecords.isel(flight_frec=1)["UTM.northing"]
wd1 = ds_trisonica.isel(flight_tris=0)["D"].interp_like(domain1),
u1  = ds_trisonica.isel(flight_tris=0)["U"].interp_like(domain1)
v1  = ds_trisonica.isel(flight_tris=0)["V"].interp_like(domain1)
fig, ax = plt.subplots(1,1)
#ax.scatter(easting1, northing1, c=domain1)
ax.quiver(easting1, northing1, u1, v1, domain1.values.astype(float), 
          #angles="xy", 
          angles=wd1, 
          scale=150,
)
fig.show()
breakpoint()

# ----------------------------------------------------------------------------
# ------ Synchronise Aeris MIRA Strato with the drone flight records ---------
# ----------------------------------------------------------------------------
# -> the aeris sensor starts logging when the drone power is turned on
# swapdims from index to time from start (tfs)
offset_aeris_coarse = (
    ds_aeris["Time Stamp"].isel(flight_aeris=0)[0] \
    - \
    ds_flightrecords["datetime"].isel(flight_frec=1)[0]
)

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
# -> both tfs and the timestamp
ds_aeris["tfs"] = ds_aeris["tfs"] - np.mean([out_lat[1].values, out_lon[1].values])
ds_aeris["Time Stamp"] = ds_aeris["Time Stamp"] - np.mean([out_lat[1].values, out_lon[1].values])

# Plot the location of the aeris sensor against the location of the drone
def plot_aeris_drone_pos(ifr, ia):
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

plot_aeris_drone_pos(ifr=(1,), ia=0)
#plot_aeris_drone_pos(ifr=(4, 5, 6, 7), ia=1)
#plot_aeris_drone_pos(ifr=(11, 12, 13, 14), ia=2)
# Here the drone has landed
# -> determined by the closeness in time
# -> check if usable for temporal statistics
#plot_aeris_drone_pos(ifr=(14,), ia=3) 
#plot_aeris_drone_pos(ifr=(19,20,21,22), ia=4)

# Split aeris DSs and append to list
aeris_splits = []
def aeris_sel_timewindow(
  da      : xr.DataArray, 
  tda     : xr.DataArray,
  timekey : str  = "Time Stamp",
) -> xr.DataArray:
  # gen time bounds
  tleft = tda[0]
  tright = tda[-1]
  # Based on masking according to timewindow
  mask = (da[timekey] >= tleft) & (da[timekey] <= tright)
  # select the timewindow based on timestamps
  # NOTE this shifts the global tfs coordinate
  dasel = da.isel(tfs = mask.values)
  # --> shift the tfs coordinate back s.t. 0th coord is at 0 ns
  dasel["tfs"] = dasel["tfs"] - dasel["tfs"][0]
  return dasel

# iterate through all splits
for ifr, ia in zip(
  [1, 4, 5, 6, 7, 11, 12, 13, 14, 19, 20, 21, 22],
  [0, 1, 1, 1, 1,  2,  2,  2,  2,  4,  4,  4,  4]
):
  aeris_splits.append( aeris_sel_timewindow(
    da  = ds_aeris.isel(flight_aeris=ia),
    tda = ds_flightrecords.isel(flight_frec=ifr)["datetime"].dropna(dim="tfs"),
  ))
  # Sanity check split and align
  #aeris_splits[-1]["Latitude"].plot(); ds_flightrecords.isel(flight_frec=ifr)["OSD.latitude"].plot(); plt.show()

# Merge the newly split aeris dataset
breakpoint()
ds_aeris = xr.concat(aeris_splits, dim="flight_aeris"); del aeris_splits;

# Plot the grouped methane concentration
fig, ax = plt.subplots(1,1)
gbins = ds_aeris.groupby_bins("Alt. (m)", [0, 5, 10, 20, 40, 80, 120])
ax.fill_between(
  gbins.mean()["Alt. (m)"], 
  gbins.mean()["CH4 (ppm)"] - gbins.std()["CH4 (ppm)"], 
  gbins.mean()["CH4 (ppm)"] + gbins.std()["CH4 (ppm)"], 
  alpha=0.5
) 
gbins.mean()["CH4 (ppm)"].plot(ax=ax, color="red")
fig.show()
# ---------- Computing offset for the gasfinder dataset ------------------------------------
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
idx_fr_gasfinder = [2, 3, 8, 9, 10, 15, 16, 17, 18, 19, 20, 21, 22]
idx_gasfinder    = [0, 1, 2, 3, 4,   5,  6,  7,  8,  9,  9,  9,  9] 
for j,i in zip(idx_gasfinder, idx_fr_gasfinder):
  ds_flightrecords["dist_GF2tripod_retro"][i] = dist3d(
   (ds_flightrecords["UTM.easting"][i], ds_gasfinder["UTM.easting_tripod"][j]),
   (ds_flightrecords["UTM.northing"][i], ds_gasfinder["UTM.northing_tripod"][j]),
   # NOTE assuming that the tripod height was at 1.5 m
   (ds_flightrecords["OSD.height [m]"][i], 1.5)
  )

# --- Plotting rolling average of the methane concentration ---
# -> to inspect correlation
mask_lightlevel = (ds_gasfinder.isel(flight_gasf=2)["light_level"] > 2000) \
  & (ds_gasfinder.isel(flight_gasf=2)["light_level"] < 12000)
c_CH4_masked = ds_gasfinder.isel(flight_gasf=2)["gas_concentration"][mask_lightlevel].dropna(dim="tfs").to_dataframe()

# make plot
fig, ax = plt.subplots(
  3,3, 
  #sharex=True, sharey=True
)
for i, (ifr, igf) in enumerate(zip(idx_fr_gasfinder[:-4], idx_gasfinder[:-4])):
  ax.flatten()[i].plot(
    ds_flightrecords.isel(flight_frec=ifr)["datetime"],
    ds_flightrecords.isel(flight_frec=ifr)["dist_GF2tripod_retro"],
  )
  # make ch4 mask and var at resp. flight
  mask_lightlevel = (ds_gasfinder.isel(flight_gasf=igf)["light_level"] > 2000) \
  & (ds_gasfinder.isel(flight_gasf=igf)["light_level"] < 12000) 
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
from matplotlib.lines import Line2D

legend_elements = [
  Line2D([0], [0], color='b', lw=4, label='Dist. retro-tripod'),
  Line2D([0], [0], color="w", marker='o', markerfacecolor="orange", ms=5, label='20 roll. avg. int_CH4 [ppm * m]'),
  Line2D([0], [0], color='g', label='20 block avg. int_CH4 [ppm * m]'),
]
fig.legend(handles=legend_elements, loc="upper right")
fig.show()

# Sanity check plot
# -> use flight_gasf = 1 <--> flight_frec=3 because it is already quite aligned
fig, ax = plt.subplots(1,2)
ax[0].scatter(
  ds_gasfinder.isel(flight_gasf=1)["UTM.easting_tripod"],
  ds_gasfinder.isel(flight_gasf=1)["UTM.northing_tripod"],
  marker = "X",
  color  = "red",
)
gf1 = ds_gasfinder.isel(flight_gasf=1)
mask_lightlevel = (gf1["light_level"] > 2000) \
  & (gf1["light_level"] < 12000)
fr3_interp = ds_flightrecords.isel(flight_frec=3).interp_like(gf1.tfs[mask_lightlevel])
ax[1].scatter(
  ds_flightrecords.isel(flight_frec=3)["UTM.easting"],
  ds_flightrecords.isel(flight_frec=3)["UTM.northing"],
  c=ds_flightrecords.isel(flight_frec=3)["OSD.altitude [m]"],
  cmap="cividis",
  marker="*",
)
ax[0].scatter(
  fr3_interp["UTM.easting"],
  fr3_interp["UTM.northing"],
  c=gf1["gas_concentration"][mask_lightlevel],
  cmap="coolwarm",
  marker="^",
)
fig.colorbar(mappable=ax[0].collections[1])#, cmap="coolwarm")
fig.colorbar(mappable=ax[1].collections[0])
legend_elements = [
  Line2D([0], [0], color="w", marker='X', markerfacecolor="red", ms=5, label='Pos. UTM tripod'),
  Line2D([0], [0], color="w", marker='^', markerfacecolor="grey", ms=5, label='Pos. measured CH4 [ppm*m]'),
]
fig.legend(handles=legend_elements, loc="upper right")
fig.show()
breakpoint()

# --- Plot gasfinder flight 9 where all sensors were usedd
# -> check if can be used for synch by comparing aeris with gasfinder
for igf, ifr, ia in zip([9,], [21,], []): 
  fig, ax = plt.subplots(2,2)
  # First row spatial plotting with colorcoded
  # 1. gas concentration
  # 2. drone altitude
  ax[0,0].scatter(
    ds_gasfinder.isel(flight_gasf=igf)["UTM.easting_tripod"],
    ds_gasfinder.isel(flight_gasf=igf)["UTM.northing_tripod"],
    marker = "X",
    color  = "red",
  )
  gf = ds_gasfinder.isel(flight_gasf=igf)
  mask_lightlevel = (gf["light_level"] > 2000) \
    & (gf["light_level"] < 12000)
  fr_interp = ds_flightrecords.isel(flight_frec=ifr).interp_like(gf.tfs[mask_lightlevel])
  ax[0,1].scatter(
    ds_flightrecords.isel(flight_frec=ifr)["UTM.easting"],
    ds_flightrecords.isel(flight_frec=ifr)["UTM.northing"],
    c=ds_flightrecords.isel(flight_frec=ifr)["OSD.altitude [m]"],
    cmap="cividis",
    marker="*",
  )
  ax[0,0].scatter(
    fr_interp["UTM.easting"],
    fr_interp["UTM.northing"],
    c=gf["gas_concentration"][mask_lightlevel],
    cmap="coolwarm",
    marker="^",
  )
  # colorbar for the first row
  fig.colorbar(mappable=ax[0,0].collections[1])
  fig.colorbar(mappable=ax[0,1].collections[0])
  
  # Second corresponding timeseries
  #aeris_interp = ds_aeris.isel(flight=4)
  #ax[1,0].plot(
    

  # Define legends
  legend_elements = [
    # First row
    Line2D([0], [0], color="w", marker='X', markerfacecolor="red", ms=5, label='Pos. UTM tripod'),
    Line2D([0], [0], color="w", marker='^', markerfacecolor="grey", ms=5, label='Pos. measured CH4 [ppm*m]'),
    # Second row
  ]
  fig.legend(handles=legend_elements, loc="upper right")
  fig.show()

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

