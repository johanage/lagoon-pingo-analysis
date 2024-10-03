import xarray as xr
import os
from matplotlib import pyplot as plt
import pandas as pd

# define the root and relevant local directories
ROOT = "/home/johanfag/"
local = "Projects/lagoon-pingo-analysis"
PATH = os.path.join(ROOT, local)

# open the flight record dataset
fn_flightrecords = "flight_records/svalbard_flightrecords.nc"
ds_flightrecords = xr.open_dataset(os.path.join(PATH, fn_flightrecords) )
ds_flightrecords = ds_flightrecords.rename({
  "flight" : "flight_frec",
  "index"  : "index_frec"
})

# open aeris dataset
fn_aeris = "aeris/svalbard_aeris_all_flights.nc"
ds_aeris = xr.open_dataset(os.path.join(PATH, fn_aeris) )
ds_aeris = ds_aeris.rename({
  "flight" : "flight_aeris",
  "index"  : "index_aeris"
})

# open trisonica dataset
fn_trisonica = "trisonica/svalbard_trisonica_all_flights.nc"
ds_trisonica = xr.open_dataset(os.path.join(PATH, fn_trisonica) )
ds_trisonica = ds_trisonica.rename({
  "flight" : "flight_tris",
  "index"  : "index_tris"
})
# add time as a coordinate - this is not universal
ds_trisonica = ds_trisonica.assign_coords({"time_tris" : (("flight_tris", "index_tris"), ds_trisonica["Time"].values)})

# TODO add time from start (tfs) as global time coordinate
# Computing the samping frequency
# TODO difference between consecutive timesteps becomes 0 for some reason even though ns precision and the diffrence is ~0.05s
srs_trisonica = ds_trisonica["Time"][{"index_tris" : ds_trisonica.index_tris[1:]}] - ds_trisonica["Time"][{"index_tris" : ds_trisonica.index_tris[:-1]}]
sr_trisonica = srs_trisonica.median()
time_tris_equidist = xr.date_range(
  start   = ds_trisonica.isel(flight_tris=0, index_tris=0)["Time"].values, 
  periods = ds_trisonica.sizes["index_tris"],
  freq    = "0.05s",#sr_trisonica,
)
ds_trisonica = ds_trisonica.expand_dims({"tfs" : time_tris_equidist - time_tris_equidist[0]})  
breakpoint()

# open gasfinder dataset
fn_gasfinder = "gasfinder/svalbard_gasfinder_all_flights.nc"
ds_gasfinder = xr.open_dataset(os.path.join(PATH, fn_gasfinder) )
ds_gasfinder = ds_gasfinder.rename({
  "flight" : "flight_gasf",
  "index"  : "index_gasf"
})

# create merged datset
ds_merged = xr.merge([
  ds_flightrecords,
  ds_aeris,
  ds_trisonica,
  ds_gasfinder
])

# rename illegal variable names, e.g. not allowed to use /
ds_merged = ds_merged.rename_vars({key : key.replace("/", "_") for key in ds_merged.keys() if "/" in key})

# plot the time stamps as a sanity check
fig, axs = plt.subplots(2,4)
[axs[0,i].set_title(t) for i,t in enumerate(["Flight records", "Aeris", "Trisonica", "Gasfinder"]) ]
[axs[1,i].set_title(t) for i,t in enumerate(["$\Delta t [ns]$"]*4) ]

# iterate through all flights and do
#  - compute dt
#  - correct for jumps in the time stamp
#  - plot the time stamps vs. index
#  - plot the time step lenghts as a histogram (in ns)
for i, (ds, timekey, fkey, ikey) in enumerate(zip(
  [ds_flightrecords, ds_aeris, ds_trisonica, ds_gasfinder],
  ["datetime", "Time Stamp", "Time", "date_time"],
  ["flight_frec", "flight_aeris", "flight_tris", "flight_gasf"],
  ["index_frec", "index_aeris", "index_tris", "index_gasf"],
)):
  # check the logging freq of the drone
  ds["dt"] = xr.zeros_like(ds[timekey].astype(float))
  for j in range(ds.sizes[fkey]):
    # store time stamp in temp variable
    time = ds.isel({fkey : j})[timekey]
    # make mask for NaN-values
    masknan = ~time.isnull()
    # compute the time step length in ns
    dt = time[masknan][1:].values - time[masknan][:-1].values
    # store the time step length in each dataset
    ds["dt"].loc[{fkey:j, ikey : masknan.cumsum()[masknan][:-1]-1}] = dt
    
    # hardcoded correction to the jump happinenin between 12:59:59 and 13:00:00 due to am/pm format
    # condition for correction is if dt < 0, mask below masks negative time steps
    mask_jump = ds["dt"].isel({fkey : j}) < 0
    # find index at which the jump happens
    index_jump = mask_jump[ikey][mask_jump].values
    # from index_jump + 1 the time needs to be offset 12H
    if len(index_jump) != 0:
      dt12 = pd.Timedelta(hours=12)
      ds[timekey].loc[{fkey : j, ikey : mask_jump[ikey][index_jump[0]+1:]}] += dt12
      ds["dt"].loc[{fkey : j, ikey : mask_jump[ikey][index_jump]}] += 12*3600*1e9
       
    # plot the time vs. index
    axs[0,i].plot(ds[timekey].isel({fkey : j}))
    # plot hist over detla t
    axs[1,i].hist(ds["dt"].loc[{fkey:j, ikey : masknan.cumsum()[masknan][:-1]-1}])
    # print flight duration in minutes
    d_max_min = time[masknan].max().astype(float).values - time[masknan].min().astype(float).values
    print("Flight ", j, "Timekey : ", timekey, ", max - min", d_max_min*1e-9/60)

breakpoint()
# ------------- Inspection before synchronizing trisonica to drone ------------
# plot the common variables drone: pitch and roll of the drone, wind speed
f, axes = plt.subplots(2,3)
# NOTE: flight 0 for the drone was with the AltumPT camera
[axes[0,i].plot(
  ds_flightrecords.isel(flight_frec=1)["datetime"], 
  ds_flightrecords.isel(flight_frec=1)[key], 
) for i, key in enumerate(["OSD.pitch", "OSD.roll", "WEATHER.windSpeed [m_s]"]) ]
# plot common variables trisonica
[axes[1, i].plot(
  ds_trisonica.isel(flight_tris=0)["Time"],# - ds_trisonica.isel(flight_tris=0)["Time"][0] + ds_flightrecords.isel(flight_frec=1)["datetime"][0], 
  ds_trisonica.isel(flight_tris=0)[key],#["W"], 
) for i, key in enumerate(["PI", "R0", "S"]) ]
f.legend()
breakpoint()

# ------------ Synchronozing trisonica to drone ---------------------------
# Plan:
# 1. Use robust peak detection to determine the response when the drone is armed. i
#    NOTE: The hypothesis is that the first peak in the data is when the drone is armed, i.e. when the drone flight record start.
# 2. Determine trisonica roughly time stamp offset by comparison of the time at the spike detection (arguably left side of spike as this is the time when the drone starts its propellers and records/log).
# 3. Resample / interpolate the data with the highest frequency (e.g. trisonica with 20Hz sr vs. 10Hz sr for the drone)
# 4. Estimate and apply offset by maximising the correlation between the time series now that they have the same distance between "sampled" points.
# ---------------- Plan stop -----------------------------------------------------

# 1. Detect spikes, expect output as a binary mask with same lenght as time series
#  ALT1- simplest idea is to use the first point corresponding to a value over some set threshold
#tris_thresh_mask = ds_trisonica.isel(flight_tris=0)["S"] > 7
# ALT2 - robust peak detection: has to determine lag, threshold in terms of z-score and influence
from timeseries_tools import thresholding_algo
masknan_trisonica = ~ds_trisonica.isel(flight_tris=0)["S"].isnull().values
out_spikedet = thresholding_algo(
  ds_trisonica.isel(flight_tris=0)["S"].values[masknan_trisonica],
  lag       = 2000,
  threshold = 7, #TODO explain what this is
  influence = 0.5, #TODO same
)
# get spikes - as a mask
spikes = out_spikedet["signals"].astype(bool)
# get the time of the first spike
time_first_spike_trisonica = ds_trisonica.isel(flight_tris=0)["Time"][masknan_trisonica][spikes][0]
# compute the time difference of the first spike and the start time of the flight records
offset_trisonica = ds_flightrecords.isel(flight_frec=1)["datetime"][0] - time_first_spike_trisonica
# add offset to the trisonica data
ds_trisonica["Time"].loc[{"flight_tris" : 0}] -= (-1)**(offset_trisonica > 0).values.astype(int)*offset_trisonica

# ------------- Inspection after synchronizing trisonica to drone ------------
# plot the common variables drone: pitch and roll of the drone, wind speed
f, axes = plt.subplots(2,3)
# NOTE: flight 0 for the drone was with the AltumPT camera
palette = ["#ff5733", "#33dbff", "#75ff33"]
[axes[0,i].plot(
  ds_flightrecords.isel(flight_frec=1)["datetime"],
  ds_flightrecords.isel(flight_frec=1)[key],
  label = key,
  color = palette[i],
) for i, key in enumerate(["OSD.pitch", "OSD.roll", "WEATHER.windSpeed [m_s]"]) ]
# plot common variables trisonica
[axes[1, i].plot(
  ds_trisonica.isel(flight_tris=0)["Time"],# - ds_trisonica.isel(flight_tris=0)["Time"][0] + ds_flightrecords.isel(flight_frec=1)["datetime"][0], 
  ds_trisonica.isel(flight_tris=0)[key],#["W"], 
  label = key,
  color = palette[i],
) for i, key in enumerate(["PI", "R0", "S"]) ]
f.legend()

breakpoint()

# TODO resample the trisonica data to drone sampling freq
# TODO compute the correlation between the two time series to determine the last offset
# TODO check and control that the spike detection was successfull
# NOTE initial offset computation by spike detection has to overlay the two timeseries sufficiently before the offset computed by correlation can be done


# save merged dataset
ds_merged.to_netcdf(
  os.path.join(PATH, "svalbard_merged.nc"),
  format = "NETCDF4",
  engine = "netcdf4",
)

