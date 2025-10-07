import xarray as xr
import os
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd, numpy as np
import utm
from config import PATH, DATAPATH
import config
import matplotlib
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

# ----- Solve using the general function implemented in time series tools ------
from timeseries_tools import overlay_timeseries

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
# -> both tfs and timestamp
breakpoint()
ds_trisonica["tfs"] = ds_trisonica["tfs"] + offset_trisonica - offset_xcorrmax
ds_trisonica["Time"] = (\
  ds_trisonica["Time"] \
  #- (ds_trisonica["Time"].dropna(dim="tfs")[0,0] - ds_flightrecords["datetime"].dropna(dim="tfs")[1,0]) \
  + offset_trisonica - offset_xcorrmax # after setting algning first nonan times
)
# --------------------------------------------------------------------
# ------------ Offset correction STOP --------------------------------
# --------------------------------------------------------------------

# --------------------------------------------------------------------
# --------------- Split the Trisonica dataset -------------------------
# --------------------------------------------------------------------
itris_flights             = config.itris_flights
idrone_trisflights        = config.idrone_trisflights
itris_noflight            = config.itris_noflight
trisonica_split_datetimes = config.trisonica_split_datetimes

# NOTE moved the the code from here to merge tools to save space -> resulting dataset saved in below path
# Open Trisonica data from the last split and offset correction 
ds_trisonica = xr.open_dataset(os.path.join(PATH, "trisonica", "svalbard_trisonica_corrected_split_flights.nc"))

# -------- Trisonica wind speed correction --------------
# -> Body ref. sys. (BRS) to Ground ref. sys. (GRS), i.e. N_local -> N_true

# ------------------- Drone GRS -----------------------------

# NOTE phi is the angle wrt true north and in radians
#yaw        = 2*np.pi/360*ds_flightrecords["OSD.directionOfTravel"].isel(flight_frec = idrone_trisflights)
cdeg2rad = 2*np.pi/360
yaw = cdeg2rad*ds_flightrecords["OSD.yaw"].isel(flight_frec = idrone_trisflights).rolling(tfs=10).mean()
winddirection = cdeg2rad*ds_trisonica["D"].interp_like(ds_flightrecords.tfs).swap_dims({"flight_tris" : "flight_frec"})
pitch      = cdeg2rad*ds_flightrecords["OSD.pitch"].isel(flight_frec = idrone_trisflights)
pitch_tris = cdeg2rad*ds_trisonica["PI"].interp_like(ds_flightrecords.tfs).swap_dims({"flight_tris" : "flight_frec"})
roll       = cdeg2rad*ds_flightrecords["OSD.roll"].isel(flight_frec = idrone_trisflights)
roll_tris  = cdeg2rad*ds_trisonica["R0"].interp_like(ds_flightrecords.tfs).swap_dims({"flight_tris" : "flight_frec"})

# NOTE x is now W->E in the GRS
xpos = ds_flightrecords["UTM.easting"].isel(flight_frec = idrone_trisflights) 
xSpeed = ds_flightrecords["OSD.ySpeed [m_s]"].isel(flight_frec = idrone_trisflights) 
xSpeed_comp = ds_flightrecords["vx_computed"].isel(flight_frec = idrone_trisflights).rolling(tfs=20).mean() 

# NOTE y is S->N in the GRS
ypos = ds_flightrecords["UTM.northing"].isel(flight_frec = idrone_trisflights) 
ySpeed = ds_flightrecords["OSD.xSpeed [m_s]"].isel(flight_frec = idrone_trisflights) 
ySpeed_comp = ds_flightrecords["vy_computed"].isel(flight_frec = idrone_trisflights).rolling(tfs=20).mean() 

# Double check the comparison between the velocities
#[ds.isel(flight_frec=0).plot(label=l) for ds,l in zip( (xSpeed, xSpeed_comp, ySpeed, ySpeed_comp), ("Udr", "Upos", "Vdr", "Vpos"))]; plt.legend(); plt.plot()

# NOTE z is down
zSpeed = -ds_flightrecords["OSD.zSpeed [m_s]"].isel(flight_frec = idrone_trisflights) 


# Double check agreement between gradient of position vs. drone log vel.s
#[ds.isel(flight_frec=0).plot() for ds in (xSpeed,xSpeed_comp, ySpeed,ySpeed_comp)]; plt.show()

# ---------------- Trisonica BRS ----------------------
Uprime = ds_trisonica["U"].interp_like(ds_flightrecords.tfs).swap_dims({"flight_tris" : "flight_frec"})
Vprime = ds_trisonica["V"].interp_like(ds_flightrecords.tfs).swap_dims({"flight_tris" : "flight_frec"})
Wprime = ds_trisonica["W"].interp_like(ds_flightrecords.tfs).swap_dims({"flight_tris" : "flight_frec"})
Sprime = ds_trisonica["S"].interp_like(ds_flightrecords.tfs).swap_dims({"flight_tris" : "flight_frec"})

from timeseries_tools import correct_windspeed
# TODO determine the alignment of the axis wrt to the rotation angles
# i.e. Euler angles

# TODO need to determine when the drone is moving along and against the wind
# - try with simple distinction by above or below the mean wind velocity
mask_above_Smean = Sprime > Sprime.mean(dim="tfs")
signs_dronevel = xr.ones_like(xSpeed)
signs_dronevel = xr.where(mask_above_Smean, -signs_dronevel, signs_dronevel)

# Compute the corrections
Ucorr, Vcorr, Wcorr = correct_windspeed(
  umeas    = Uprime.rolling(tfs=2).mean(),
  vmeas    = Vprime.rolling(tfs=2).mean(),
  wmeas    = Wprime.rolling(tfs=2).mean(),
  vx_drone = xSpeed,
  vy_drone = ySpeed,
  vz_drone = zSpeed,
  yaw      = yaw,
  pitch    = 2*pitch,#_tris,
  roll     = roll,#_tris,
  # manual measurement of sensor midpoint and drones center of gravity
  rotation_radius = 0.6,
  tavg            = 10,
)
# Plot and compare wind speed components
fig, axs = plt.subplots(2,2)
ax = axs[0,0]
axu = axs[1,0]
axr = axs[0,1]
axru = axs[1,1]
iflight = 0#5 #NOTE here you set the flight number in Aeris trisonica numbers
ifr = 1#11
# GRS wind speed components
Uprime.isel(flight_frec=iflight).plot(label="U'", ax=ax, alpha=0.7)
Vprime.isel(flight_frec=iflight).plot(label="V'", ax=ax, alpha=0.7)
#Wprime.isel(flight_frec=iflight).plot(label="W'", ax=ax)
#Sprime.isel(flight_frec=iflight).plot(label="S'", ax=ax)
#ax.axhline(Sprime.isel(flight_frec=iflight).mean(), ls="dashed", color="green", label="S'-mean")

# GRS drone velocity components
xSpeed.isel(flight_frec=iflight).plot(label="Drone xSpeed", ax=ax, alpha=0.7)
ySpeed.isel(flight_frec=iflight).plot(label="Drone ySpeed", ax=ax, alpha=0.7)
#zSpeed.isel(flight_frec=iflight).plot(label="Drone ySpeed", ax=ax)
((xSpeed**2 + ySpeed**2)**.5).isel(flight_frec=iflight).plot(label="Drone hor. vel.", ax=ax, alpha=0.7)

# Corrected GRS wind speed components
Ucorr.isel(flight_frec=iflight).rolling(tfs=10).mean().plot(label="Ucorr 10roll", ax=ax)
Vcorr.isel(flight_frec=iflight).rolling(tfs=10).mean().plot(label="Vcorr 10roll", ax=ax)
#Wcorr.isel(flight_frec=iflight).plot(label="Wcorr", ax=ax)

# Lines from yr historical database from svalbard airport
# NOTE yr showd wind from W to WSW (just max 10deg southern comp)
ax.axhline(3.225, ls="dashed", color="black", label="Utrue")
ax.axhline(0.25,  ls="dashed", color="grey", label="Vtrue")
ax.set_ylim(-10,10)

# Lower axis: angle info
yaw.isel(flight_frec=iflight).plot(label="Yaw", ax=axu)
pitch.isel(flight_frec=iflight).rolling(tfs=10).mean().plot(label="Pitch drone", ax=axu)
pitch_tris.isel(flight_frec=iflight).rolling(tfs=20).mean().plot(label="Pitch trisonica", ax=axu)
roll.isel(flight_frec=iflight).rolling(tfs=10).mean().plot(label="Roll drone", ax=axu)
roll_tris.isel(flight_frec=iflight).rolling(tfs=20).mean().plot(label="Roll trisonica", ax=axu)

# plot the sampling path of the drone
axr.scatter(
  ds_flightrecords.isel(flight_frec=ifr)["UTM.easting"],
  ds_flightrecords.isel(flight_frec=ifr)["UTM.northing"],
  c=ds_flightrecords.isel(flight_frec=ifr).tfs,
)

# plot the corrected winds with the estimated wind from DJI
# ----- Anemometer corrected ------
Ucorr.isel(flight_frec=iflight).rolling(tfs=10).mean().plot(label="Ucorr 10roll", ax=axru)
Vcorr.isel(flight_frec=iflight).rolling(tfs=10).mean().plot(label="Vcorr 10roll", ax=axru)
Wcorr.isel(flight_frec=iflight).rolling(tfs=10).mean().plot(label="Wcorr 10roll", ax=axru)
# ----- DJI estimated
Uest_dji = ds_flightrecords.isel(flight_frec=ifr)["WEATHER.windSpeed [m_s]"] * np.sin(ds_flightrecords.isel(flight_frec=ifr)["WEATHER.windDirection"])
Vest_dji = ds_flightrecords.isel(flight_frec=ifr)["WEATHER.windSpeed [m_s]"] * np.cos(ds_flightrecords.isel(flight_frec=ifr)["WEATHER.windDirection"])

Uest_dji.plot(ax=axru)
Vest_dji.plot(ax=axru)

[a.legend() for a in axs.ravel()]
ax.set_ylabel("- [m/s]")
axr.set_ylabel("Northing [m]")
axr.set_xlabel("Easting [m]")
axu.set_ylabel("- [rad]")
axru.set_ylabel("- [m/s]")
fig.tight_layout()
fig.show()

# TODO compare the windspeed directions with MET's historical data from the Frost API

# ------ Sanity check: visualise the wind direction as a vector at drone positions -----
from plot_tools import plot_windvector_at_pos
""""
fig = plot_windvector_at_pos(
  xpos = xpos,
  ypos = ypos,
  Ucorr = Ucorr,
  Vcorr = Vcorr,
  wdrad_corr = 360*wdrad_corr/2/np.pi,
  index_flight=0,
  scale = 200,
)
"""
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
from plot_tools import plot_aeris_drone_pos
plot_aeris_drone_pos(ds_aeris, ds_flightrecords, ifr=(1,), ia=0)
#plot_aeris_drone_pos(ifr=(4, 5, 6, 7), ia=1)
#plot_aeris_drone_pos(ifr=(11, 12, 13, 14), ia=2)
# Here the drone has landed
# -> determined by the closeness in time
# -> check if usable for temporal statistics
#plot_aeris_drone_pos(ifr=(14,), ia=3) 
#plot_aeris_drone_pos(ifr=(19,20,21,22), ia=4)

# Split aeris DSs and append to list
aeris_splits = []
from timeseries_tools import aeris_sel_timewindow

# iterate through all splits
for ifr, ia in zip(
  [1, 4, 5, 6, 7, 11, 12, 13, 14, 19, 20, 21, 22],
  [0, 1, 1, 1, 1,  2,  2,  2,  2,  4,  4,  4,  4]
):
  aeris_splits.append( aeris_sel_timewindow(
    da  = ds_aeris.isel(flight_aeris=ia),
    tda = ds_flightrecords.isel(flight_frec=ifr)["datetime"].dropna(dim="tfs"),
  ))

# Merge the newly split aeris dataset
ds_aeris = xr.concat(aeris_splits, dim="flight_aeris"); del aeris_splits;

# Plot the grouped methane concentration
from plot_tools import plot_var_grouped
plot_var_grouped(ds = ds_aeris, group_bins = [0, 5, 10, 20, 40, 80, 120])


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

breakpoint()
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

# Rename UTM coords before merging aeris and drone
ds_aeris = ds_aeris.rename({
  "UTM.easting" : "UTM.easting_aeris",
  "UTM.northing" : "UTM.northing_aeris"  
})

# Rename dims before merge
ds_aeris = ds_aeris.rename({"flight_aeris" : "flight"})
ds_trisonica = ds_trisonica.rename({"flight_tris" : "flight"})
iflights_at =[1, 4, 5, 6, 7, 11, 12, 13, 14, 19, 20, 21, 22]
ds_drone_at = ds_flightrecords.loc[{"flight_frec" : iflights_at}].rename({"flight_frec" : "flight"})
# create merged datset
ds_merged = xr.merge([ds_aeris,ds_trisonica, ds_drone_at])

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
