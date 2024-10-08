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
#ds_trisonica = ds_trisonica.assign_coords({"time_tris" : (("flight_tris", "index_tris"), ds_trisonica["Time"].values)})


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
fig, axs = plt.subplots(3,4)
[axs[0,i].set_title(t) for i,t in enumerate(["Flight records", "Aeris", "Trisonica", "Gasfinder"]) ]
[axs[1,i].set_title(t) for i,t in enumerate(["TFS"]*4) ]
[axs[2,i].set_title(t) for i,t in enumerate(["$\Delta t [ns]$"]*4) ]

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
  ds["dt"] = xr.full_like(ds[timekey].astype(float), np.nan)
  for j in range(ds.sizes[fkey]):
    # store time stamp in temp variable
    time = ds.isel({fkey : j})[timekey]
    # make mask for NaN-values
    masknan = ~time.isnull()
    # compute the time step length in ns
    dt = time[masknan][1:].values - time[masknan][:-1].values
    # store the time step length in each dataset
    ds["dt"].loc[{fkey:j, ikey : masknan.cumsum()[masknan][:-1]-1}] = dt
    
    # hardcoded correction to the jump between 12:59:59 and 13:00:00 due to am/pm format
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
    axs[2,i].hist(ds["dt"].loc[{fkey:j, ikey : masknan.cumsum()[masknan][:-1]-1}])
    # print flight duration in minutes
    d_max_min = time[masknan].max().astype(float).values - time[masknan].min().astype(float).values
    print("Flight ", j, "Timekey : ", timekey, ", max - min", d_max_min*1e-9/60)
  
  # ---------- Establish equidistant global coordinates ------------
  # -> based on the sampling rate of the sensors
  # -> global time coordinate is time from start (tfs)
  # -> facilitate interpolation between datasets
  
  # NOTE mean was just a quick choice - check if other statistics like median is better
  sr = ds["dt"].median()#.mean()
  # want sampling rate rounded to 2 decimals in seconds (not nanosec.)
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
fig.show()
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
# NOTE initial offset computation by spike detection has to overlay the two timeseries sufficiently before the offset computed by correlation can be done
from timeseries_tools import thresholding_algo
masknan_trisonica = ~ds_trisonica.isel(flight_tris=0)["S"].isnull().values
out_spikedet = thresholding_algo(
  ds_trisonica.isel(flight_tris=0)["S"].values[masknan_trisonica],
  lag       = 2000, # Right lag has to be chosen to detect the correct type of peak, low lag means smaller peaks detected
  threshold = 7,    #TODO explain what this is
  influence = 0.5,  #TODO same
)
# get spikes - as a mask
spikes = out_spikedet["signals"].astype(bool)
# get the time of the first spike
#time_first_spike_trisonica = ds_trisonica.isel(flight_tris=0)["Time"][masknan_trisonica][spikes][0]
time_first_spike_trisonica = ds_trisonica.isel(flight_tris=0)["tfs"][masknan_trisonica][spikes][0]
# 2. compute the time difference of the first spike and the start time of the flight records
#offset_trisonica = ds_flightrecords.isel(flight_frec=1)["datetime"][0] - time_first_spike_trisonica
offset_trisonica = ds_flightrecords.isel(flight_frec=1)["tfs"][0] - time_first_spike_trisonica

# 3. Interpolate / resample and compute the correlation to get a better offset
# Resample to global time domain (sampe freq but still offset)
dsfr = ds_flightrecords.swap_dims({"index_frec" : "tfs"})
Sest_drone = dsfr["WEATHER.windSpeed [m_s]"].isel(flight_frec=1).dropna(dim="tfs")
Sresampled = ds_trisonica.swap_dims({"index_tris" : "tfs"})["S"].resample(tfs="%.2fs"%ds_flightrecords.attrs["median_sampling_rate"]).mean()
# add rough offset from spike detection
Sresampled["tfs"] = Sresampled["tfs"] + offset_trisonica
# plot entire series
Sresampled.isel(flight_tris=0).dropna(dim="tfs").plot(); Sest_drone.plot(); plt.show()

# 4. Estimate and apply fine offset from correlation maximization (equiv. max of a periodic convoloution)
# select flight
S0resampled = Sresampled.isel(flight_tris=0)
# use only positiv times and drop NaNs
S0resampled_postime_nonan = S0resampled[S0resampled.tfs>=0].dropna(dim="tfs")
# TODO make the part with rolling window + dot product more efficient
# NOTE window size is unecessarily large given that the offset is not very large (~few min)
# construct a rolling window of the same size as the trisonica time series
rollSest = Sest_drone.rolling(tfs=S0resampled_postime_nonan.sizes["tfs"]).construct("window_dim")
# construct a rolling window of the same size as the trisonica time series
rollS0 = S0resampled_postime_nonan.rolling(
  tfs    = Sest_drone.sizes["tfs"], 
  center = True,
  #min_periods = 100,
).construct("window_dim")
# compute correlation between the two datasets
dotmaxS0 = rollS0.fillna(0).dot(Sest_drone)
# ... and the index to the offset that corresponds to max correlation
dotmaxS0_idx = dotmaxS0.argmax().values
# offset as the time difference between last no-NaN time in first and dotmax time series
offset_xcorrmax = (\
  rollS0.isel(window_dim=0).dropna(dim="tfs").tfs[-1] \
  - \
  rollS0.isel(window_dim=dotmaxS0_idx).dropna(dim="tfs").tfs[-1] \
)
# TODO test other methods like periodic convolution which should peak at the shift were the two time series most overlap
# TODO Might have to copy Sest_drone and make rename dim to window_dim to match the rolling window
dotprod_Sest_S0rs = rollSest.fillna(0).dot(S0resampled_postime_nonan)
dotmax_idx = dotprod_Sest_S0rs.argmax().values
#xcorrS0wdim = xr.corr(rollS0wdim, Sest_drone, dim="window_dim")
# compute the time where the the two time series are maximally correlated = fine offset
offset_xcorrmax_incomplete_signal = rollSest.isel(window_dim=dotmax_idx).dropna(dim="tfs").tfs[0]
#offset_xcorrmax = xcorrS0wdim.tfs.isel(tfs=xcorrS0wdim.argmax())
#offset_xcorrmax = xcorrS0wdim.tfs.isel(tfs=abs(xcorrS0wdim).argmax())
# add fine offset from maximum correlation
S0resampled_postime_nonan["tfs"] = S0resampled_postime_nonan["tfs"] - offset_xcorrmax
#S0resampled_postime_nonan["tfs"] = S0resampled_postime_nonan["tfs"] - offset_xcorrmax_incomplete_signal
Sest_drone.plot(); S0resampled_postime_nonan.plot(); plt.show()
#print("offset from max xcorr is %.1f s"%(offset_xcorrmax.values.astype(float)*1e-9 ))
breakpoint()

# ------------- Inspection after synchronizing trisonica to drone ------------
# plot the common variables drone: pitch and roll of the drone, wind speed
f, axes = plt.subplots(2,3)
# plot all common variables to check if offset is plausible
ds_flightrecords = ds_flightrecords.swap_dims({"index_frec" : "tfs"})
ds_trisonica = ds_trisonica.swap_dims({"index_tris" : "tfs"})
ds_trisonica["tfs"] = ds_trisonica["tfs"] + offset_trisonica - offset_xcorrmax
# NOTE: flight 0 for the drone was with the AltumPT camera
palette = ["#ff5733", "#33dbff", "#75ff33"]
[axes[0,i].plot(
  ds_flightrecords.isel(flight_frec=1)["tfs"],
  ds_flightrecords.isel(flight_frec=1)[key],
  label = key,
  color = palette[i],
) for i, key in enumerate(["OSD.pitch", "OSD.roll", "WEATHER.windSpeed [m_s]"]) ]
# plot common variables trisonica
[axes[1, i].plot(
  ds_trisonica.isel(flight_tris=0)["tfs"],
  ds_trisonica.isel(flight_tris=0)[key], 
  label = key,
  color = palette[i],
) for i, key in enumerate(["PI", "R0", "S"]) ]
masknan = ~ds_flightrecords["OSD.pitch"].isel(flight_frec=1).isnull()
[ax.set_xlim(0,ds_flightrecords["tfs"][masknan][-1]) for ax in axes.flatten()]
f.legend()
f.show()
breakpoint()



# save merged dataset
ds_merged.to_netcdf(
  os.path.join(PATH, "svalbard_merged.nc"),
  format = "NETCDF4",
  engine = "netcdf4",
)

