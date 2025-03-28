
# Implementation of algorithm from http://stackoverflow.com/a/22640362/6029703
# Code from: https://gist.github.com/ximeg/587011a65d05f067a29ce9c22894d1d2
import numpy as np, xarray as xr, pandas as pd
import pylab
from typing import List, Dict, Tuple
from matplotlib import pyplot as plt

# TODO make dummy test case to test the synhcronization code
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

def thresholding_algo(
  y         : np.array, 
  lag       : int, 
  threshold : float, 
  influence : int,
  ) -> Dict:
  """
  Args:

  Out:

  """
  signals = np.zeros(len(y))
  filteredY = np.array(y)
  avgFilter = [0]*len(y)
  stdFilter = [0]*len(y)
  avgFilter[lag - 1] = np.mean(y[0:lag])
  stdFilter[lag - 1] = np.std(y[0:lag])
  for i in range(lag, len(y) - 1):
      if abs(y[i] - avgFilter[i-1]) > threshold * stdFilter [i-1]:
          if y[i] > avgFilter[i-1]:
              signals[i] = 1
          else:
              signals[i] = -1

          filteredY[i] = influence * y[i] + (1 - influence) * filteredY[i-1]
          avgFilter[i] = np.mean(filteredY[(i-lag):i])
          stdFilter[i] = np.std(filteredY[(i-lag):i])
      else:
          signals[i] = 0
          filteredY[i] = y[i]
          avgFilter[i] = np.mean(filteredY[(i-lag):i])
          stdFilter[i] = np.std(filteredY[(i-lag):i])

  return dict(signals = np.asarray(signals),
              avgFilter = np.asarray(avgFilter),
              stdFilter = np.asarray(stdFilter))

# ------------ Synchronozing trisonica to drone ---------------------------
# Plan:
# 1. Use robust peak detection to determine the response when the drone is armed. i
#    NOTE: The hypothesis is that the first peak in the data is when the drone is armed, i.e. when the drone flight record start.
# 2. Determine trisonica roughly time stamp offset by comparison of the time at the spike detection (arguably left side of spike as this is the time when the drone starts its propellers and records/log).
# 3. Resample / interpolate the data with the highest frequency (e.g. trisonica with 20Hz sr vs. 10Hz sr for the drone)
# 4. Estimate and apply offset by maximising the correlation between the time series now that they have the same distance between "sampled" points.
# 5. Do for as many variables as possible to check for consistent offset.
# ---------------------------------------------------------------------------

def overlay_timeseries(
  da1           : xr.DataArray, # array to compute offset for
  da2           : xr.DataArray, # reference data
  lag           : int   = 2000,
  threshold     : float = 7,
  influence     : float = 0.5,
  timekey       : str   = "tfs", # time from start
  offset_coarse : float = None,
  fill_method   : str   = "nearest",
) -> Tuple:
#TODO
  """
  Assumptions:
   - Expects a global time coordinate where default is "tfs" (time from start)
   - Requires precomputed median / mean /other statistic of sampling rate (assumes single sr)
  Args:
   - da1 : data-array from sensor 1, excpects that key is given
   - da2 : data-array from sensor 2, excpects that key is given
  Out:
  
  """
#TODO
  if offset_coarse is None:
    masknan1 = ~da1.isnull().values
    out_spikedet = thresholding_algo(
      da1.values[masknan1],
      # Right lag has to be chosen to detect the correct type of peak, low lag means smaller peaks detected
      lag       = lag, 
      threshold = threshold,
      influence = influence,
    )
    # get spikes - as a mask
    spikes = out_spikedet["signals"].astype(bool)
    # get the time of the first spike
    time_first_spike = da1[timekey][masknan1][spikes][0]

    # 2. compute the time difference of the first spike and the start time of the flight records
    # TODO currently dependent of the sign of the offset - now assumes negative offset, i.e. offset1 <0 is True
    offset1 = da2[timekey][0] - time_first_spike
  else:
    offset1 = offset_coarse

  # Fill gaps by interpolating 
  da2nonan = da2.interpolate_na(dim=timekey, method=fill_method).dropna(dim=timekey)
  
  # 3. Interpolate / resample and compute the correlation to get a better offset
  # -> interpolate onto global time domain (sampe freq but still offset)
  da1resampled = da1.interp_like(da2[timekey])
  #da1resampled = da1.resample({timekey : "%.2fs"%da2.attrs["median_sampling_rate"]}).mean()
  
  # add rough offset from spike detection
  da1resampled[timekey] = da1resampled[timekey] + offset1
  
  # ------------------ Rough offset corrected for ------------- #
  # 4. Estimate and apply fine offset from correlation maximization (equiv. max of a periodic convoloution)
  # use only positiv times and drop NaNs
  da1resampled_postime_nonan = da1resampled[da1resampled.tfs>=0].dropna(dim=timekey)
  
  # construct a rolling window of the same size as the trisonica time series
  roll1 = da1resampled_postime_nonan.rolling(
    tfs    = da1resampled_postime_nonan.sizes[timekey],
    center = True,
  ).construct("window_dim")
  
  # compute correlation between the rolling window and the low freq. dataset
  dotmax1 = xr.corr(roll1, da2nonan, dim=timekey)
  # ... and the index to the offset that corresponds to max correlation
  dotmax1_idx = dotmax1.argmax().values
  # offset as the time difference between last no-NaN time in first and dotmax time series
  offset_xcorrmax = (\
    # NOTE assumes that the time series is shifted from right to left
    roll1.isel(window_dim=0).dropna(dim=timekey)[timekey][-1] \
    - \
    roll1.isel(window_dim=dotmax1_idx).dropna(dim=timekey)[timekey][-1] \
  )
  # TODO fix, now only guessing that offset can be computed from difference between endpoints or strating points
  if offset_xcorrmax.astype(float) == 0:
    # NOTE assumes that time series is shifted from right to left
    offset_xcorrmax = roll1.isel(window_dim=dotmax1_idx).dropna(dim=timekey)[timekey][0]
  # add fine offset from maximum correlation
  da1resampled_postime_nonan[timekey] = da1resampled_postime_nonan[timekey] + abs(offset_xcorrmax)
  
  # ------------------ Fine offset corrected for --------------------------------------- #
  return (offset1, offset_xcorrmax, da1resampled_postime_nonan)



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

# ----------------------- Wind speed correction ----------------
def grad_firstorder(
  var : np.array,#xr.DataArray,
  t   : np.array,#xr.DataArray,
) -> xr.DataArray:
  dvar = var[:,1:] - var[:,:-1]
  if len(t.shape) == 1:
    dt = (t[1:] - t[:-1])
  if len(t.shape) == 2:
    dt = (t[:,1:] - t[:,:-1])
  return dvar / dt # return vel. in m/s


def correct_windspeed(
  umeas    : xr.DataArray,
  vmeas    : xr.DataArray,
  wmeas    : xr.DataArray,
  vx_drone : xr.DataArray,
  vy_drone : xr.DataArray,
  vz_drone : xr.DataArray,
  yaw      : xr.DataArray,
  pitch    : xr.DataArray,
  roll     : xr.DataArray,
  # manual measurement of sensor midpoint and drones center of gravity
  rotation_radius : float = 0.6,
  tavg            : int   = 10,
  alg             : int   = 2,
) -> Tuple[xr.DataArray] :
  """
  Correctst for erroneous wind speed measurements due to
  - tilt in pitch and roll
  - movement of the sensor

  The sensor rotation angles is defined as follows
  - Yaw   : angle in the WExNS-plane,     e.g. N=0, E=90, S=180, W=270 (deg)
  - Pitch : angle in the NSxUpDown-plane, e.g. P>0 is leaning forward in the dir. of N
  - Roll  : angle in the WExUpDown-plane, e.g. R>0 is leaning sideways in the dir. of E

  Further we associate the cardinal directions with the xyz
  - S->N : y>0 as std. trisonica cfg. logs V>0 in this direction
  - W->E : x>0 as std. trisonica cfg. logs U>0 in this direction
  - Up   : z>0, note that the DJI flight logger has Up : z<0
 
  Algorithm1
  1. Rotate ground-reference drone velocity to body-ref. vel. because the anemometer is mounted such that N points in the flight direction.
  2. State summation: measured air speed + angular velocity + rotated drone speed. Note that the last + sign is important.
  3. Inverse rotation of the summed state.
  
  Algorithm2
  1. Rotate anemometer measurements to ground-ref. sys..
  2. State summation: rotated measured air speed + angular velocity + drone speed. Note that the last + sign is important.


  NOTE: the drone starts moving in the direction of y>0 & V>0

  """
  # Define ones and zeros to be used as elements in the rotation matrices
  ones  = xr.ones_like(yaw)
  zeros = xr.zeros_like(yaw)
  # ---------- Define rotation matrices for forward rotation ------------
  # rotation around z-axis (in yaw direction)
  fRz = np.array([
    [ np.cos(yaw), -np.sin(yaw), zeros],
    [np.sin(yaw), np.cos(yaw),  zeros],
    [      zeros,       zeros,   ones],
  ])
  # rotation around x-axis (in pitch direction)
  fRy = np.array([
    [np.cos(pitch),  zeros, np.sin(pitch)],
    [        zeros,   ones,         zeros],
    [-np.sin(pitch), zeros, np.cos(pitch)],
  ])
  # rotation around y-axis (in roll direction)
  fRx = np.array([
    [ones,         zeros,         zeros],
    [zeros,  np.cos(roll),  -np.sin(roll)],
    [zeros,  np.sin(roll),  np.cos(roll)],
  ])
    # rotation around z-axis (in yaw direction)
  Rz = np.array([
    [ np.cos(yaw), np.sin(yaw),  zeros],
    [-np.sin(yaw), np.cos(yaw),  zeros],
    [      zeros,       zeros,    ones],
  ])
  # rotation around x-axis (in pitch direction)
  Ry = np.array([
    [np.cos(pitch),  zeros, -np.sin(pitch)],
    [        zeros,   ones,         zeros],
    [np.sin(pitch), zeros,  np.cos(pitch)],
  ])
  # rotation around y-axis (in roll direction)
  Rx = np.array([
    [ones,         zeros,         zeros],
    [zeros,  np.cos(roll), np.sin(roll)],
    [zeros, -np.sin(roll), np.cos(roll)],
  ])

  # ------------ Compute the corrections sequentially -----
  if alg == 1:
    # 0. init the data arrays
    mu_yaw   = xr.full_like(yaw, np.nan)
    mu_pitch = xr.full_like(yaw, np.nan)
    mu_roll  = xr.full_like(yaw, np.nan)
    
    # 0.1 compute the rotation velocities = rotation rate x arm (length of sensor mount to drone center of gravity
    time = yaw.tfs.astype(float).values*1e-9 # correct nanosec
    mu_yaw.loc[:,yaw.tfs[1]:]     = grad_firstorder(yaw.rolling(tfs=tavg).mean().values,   time) * rotation_radius
    mu_pitch.loc[:,pitch.tfs[1]:] = grad_firstorder(pitch.rolling(tfs=tavg).mean().values, time) * rotation_radius
    mu_roll.loc[:,roll.tfs[1]:]   = grad_firstorder(roll.rolling(tfs=tavg).mean().values,  time) * rotation_radius
  
    # Rotate the drone velocity components into body ref. sys. of sensor
    vdrone = np.array([vx_drone, vy_drone, vz_drone])
    frot1 = np.einsum("ijkl,jkl->ikl", fRz,vdrone)
    frot2 = np.einsum("ijkl,jkl->ikl", fRy,frot1)
    vx_droneBRS, vy_droneBRS, vz_droneBRS = np.einsum("ijkl,jkl->ikl", fRx,frot2)
    
    # sanity check plots
    #plt.plot(vx_droneBRS[0]); plt.show()
    #plt.plot(vy_droneBRS[0]); plt.show()
    #plt.plot(vz_droneBRS[0]); plt.show()
    
    # 0.2 Sum the components of the state
    state = np.array([umeas, vmeas, wmeas]) + np.array([vx_droneBRS, vy_droneBRS, vz_droneBRS]) + np.array([mu_pitch, mu_roll, mu_yaw])
    
    # sanity check plots
    #plt.plot(state[0,0]); plt.show()
    #plt.plot(state[1,0]), plt.show()
    #plt.plot(state[2,0]); plt.show()
    
    # 1. Apply R01, 2. Apply R12 and 3. Apply R23. 
    # NOTE inverse rotation in reverse order as forward rotations?
    rot1 = np.einsum("ijkl,jkl->ikl", Rz,state)
    rot2 = np.einsum("ijkl,jkl->ikl", Ry,rot1)
    ucorr, vcorr, wcorr = np.einsum("ijkl,jkl->ikl", Rx,rot2)
 
  if alg == 2:
    # 1. Apply R01, 2. Apply R12 and 3. Apply R23. 
    # NOTE inverse rotation in reverse order as forward rotations?
    rot1 = np.einsum("ijkl,jkl->ikl", Rz,np.array([umeas, vmeas, wmeas]))
    rot2 = np.einsum("ijkl,jkl->ikl", Ry,rot1)
    umeas_rot, vmeas_rot, wmeas_rot = np.einsum("ijkl,jkl->ikl", Rx,rot2)
    
    # 2. Add the air speed rotated to the GRS and the GRS drone velocity to get the wind speed
    ucorr, vcorr, wcorr = np.array([umeas_rot, vmeas_rot, wmeas_rot]) + np.array([vx_drone, vy_drone, vz_drone])

  # Add zeros to convert from np to xr
  ucorr += zeros
  vcorr += zeros
  wcorr += zeros
  
  return ucorr, vcorr, wcorr
