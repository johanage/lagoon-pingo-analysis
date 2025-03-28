# TODO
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
