import pandas as pd
import os

# -------------------------- Config general -----------------------------------------------------------

# define the root and relevant local directories
ROOT     = "/home/johanfag/"
local    = "Projects/lagoon-pingo-analysis"
PATH     = os.path.join(ROOT, local)
DATAPATH = os.path.join(PATH, "data")
PLOTPATH = os.path.join(PATH,"plots")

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
itris_noflight = [1,4,5,10]
# -> logs between 2-10 min : might be useful for more temporal information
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

# -------------------------- Config plot -----------------------------------------------------------
fn_thermal    = "thermal.zarr"
fn_rgb        = "RGB-lagoon.zarr"
fn_elevation  = "DSM-lagoon.zarr"
fn_ndvi = "NDVI-lagoon.zarr"


# -------------------------------- Config flight -----------------------------------------------------
# 1. make masks on sensor setup
# 2. add logged wind data closest weather station data within the measurement window, mean wind data from the measurements if possible
# 3. make flight pattern mask
# 4. make overall weather mask (e.g. overcast or bluebird)

# 1 : sensor setup masks based on flight indices (know sensor setup for each flight)
"""
Explanation:
  The sensor setup is based on numbered categories
    I   : altumPT
    II  : Trisonica Ultrasonic Anemometer + Aeris Strato gas analyser mounted on the drone
    III : Gasfinder2.0 mounted on static tripod + retro mounted on drone
    IV  : Trisonica Ultrasonic Anemometer + Aeris Strato gas anlyser mounted on the drone + Gasfinder 2.0 mounted on static tripod + retro on ground
"""
names_sensorsetup  = ("altumPT", "anemometer + gas analyser", "gasfinder + retro", "anemometer + gas analyes on drone and gasfinder + retro on ground")
dict_sensorsetup = {
  0  : 1,                         # 26.08.24 
  1  : 2,                         # 26.08.24 
  2  : 3, 3  : 3,                 # 27.08.24
  4  : 2, 5  : 2, 6  : 2 ,7  : 2, # 28.08.24
  8  : 3, 9  : 3, 10 : 3,         # 29.08.24
  11 : 2, 12 : 2, 13 : 2, 14 : 2, # 30.08.24
  15 : 3, 16 : 3, 17 : 4, 18 : 3, # 31.08.24
  19 : 4, 20 : 4, 21 : 4, 22 : 4, # 01.09.24
}


# 2 : Wind data
"""
Explanation:
  The wind data governs if we can see the sources or not with respect to the flight plan.
  If the source is downwind from the domain or the in the lower corner in the direction of the wind
  it is not included in the measurments.

  The wind data closes weather station is i) Longyearbyen airport and ii) Adventdalen weather station. Both of these are affected by the local topography such that they will most likely be different from the wind direction at the campaign site. However they can be used as prior directions.
"""
#TODO

# 3 : Flight pattern class
"""
Explanation:
  We have flown different classes of flight patterns and these will be divided into numbered categories
    I   : Horisontal lawnmower
    II  : Vertical lawnmower
    III : Random sampling
    IV  : Cross sampling (with gasfinder)
    V   : Hovering
    VI  : Vertical profile
    VII : Manual undefined
"""
names_flightpattern = ("horisontal lawnmower", "vertical lawnmower", "random sampling", "cross sampling", "hovering", "vertical profile")
dict_flightpatterns = {i : j for i,j in zip(range(23), [1, 1, 6, 7, 1, 1, 3, 6, 4, 4, 4, 3, 3, 1, 1, 5, 5, 6, 6, 1, 1, 2, 2])}  

# 4 : Overall weather mask
# TODO get help from Norbert to determine these classes
"""
Explanation:
  Overall weather indicates the atmospheric conditions and can therefore be usefull to determine
  the transport properties at the campaign site. The overall weather conditions are based on numbered classes
    I   : Overcast
    II  : Cloudy 
    III : Bluebird
"""
# TODO
