# Implementation of algorithm from http://stackoverflow.com/a/22640362/6029703
# Code from: https://gist.github.com/ximeg/587011a65d05f067a29ce9c22894d1d2
import numpy as np, xarray as xr, pandas as pd
import pylab
from typing import List, Dict, Tuple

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


def overlay_timeseries(
  da1           : xr.DataArray, # array to compute offset for
  da2           : xr.DataArray, # reference data
  lag           : int,
  threshold     : float,
  influence     : float,
  timekey       : str = "tfs", # time from start
  offset_coarse : float = None,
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
    offset1 = da2[timekey][0] - time_first_spike
  else:
    offset1 = offset_coarse
  # 3. Interpolate / resample and compute the correlation to get a better offset
  # Resample to global time domain (sampe freq but still offset)
  da1resampled = da1.resample({timekey : "%.2fs"%da2.attrs["median_sampling_rate"]}).mean()
  da2nonan = da2.dropna(dim=timekey)
  # add rough offset from spike detection
  da1resampled[timekey] = da1resampled["tfs"] + offset1
  
  # ------------------ Rough offset corrected for --------------------------------------- #
  # 4. Estimate and apply fine offset from correlation maximization (equiv. max of a periodic convoloution)
  # use only positiv times and drop NaNs
  da1resampled_postime_nonan = da1resampled[da1resampled.tfs>=0].dropna(dim=timekey)
  # TODO make the part with rolling window + dot product more efficient
  # NOTE window size is unecessarily large given that the offset is not very large (~few min)
  # construct a rolling window of the same size as the trisonica time series
  roll1 = da1resampled_postime_nonan.rolling(
    tfs    = da2nonan.sizes[timekey],
    center = True,
  ).construct("window_dim")
  # compute correlation between the two datasets
  dotmax1 = roll1.fillna(0).dot(da2nonan)
  # ... and the index to the offset that corresponds to max correlation
  dotmax1_idx = dotmax1.argmax().values
  # offset as the time difference between last no-NaN time in first and dotmax time series
  offset_xcorrmax = (\
    roll1.isel(window_dim=0).dropna(dim=timekey)[timekey][-1] \
    - \
    roll1.isel(window_dim=dotmax1_idx).dropna(dim=timekey)[timekey][-1] \
  )
  # add fine offset from maximum correlation
  da1resampled_postime_nonan[timekey] = da1resampled_postime_nonan[timekey] - offset_xcorrmax
  
  # ------------------ Fine offset corrected for --------------------------------------- #
  return (offset1, offset_xcorrmax, da1resampled_postime_nonan)
