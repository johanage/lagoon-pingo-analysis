import xarray as xr
import os
import pandas as pd
import numpy as np

# define directories where data and git repo is
PATH = "/home/johanfag/Projects/lagoon-pingo-analysis/"
datadir = "trisonica"
path2files = os.path.join(PATH, datadir)

# from inspection of the datalogger file
colnames = ["Time", "S", "S2", "D", "DV", "U", "V", "W", "T", "PI", "R0", "P", "A", "VIN", "J", "K"]

# make empty dataset for all flights
ds_all = xr.Dataset()

# make a list of csv filenames
fns = [x for x in os.listdir(path2files) if ".txt" in x]

# sort the filenames after date
fns.sort()

# some of the files had an erroneous structure
fns_badstructure = [
  "File_24-08-30-16-59-18.txt", 
  "File_24-08-30-17-00-00.txt",
  "File_24-09-01-12-35-33.txt",
]
for i,fn in enumerate([x for x in fns if x not in fns_badstructure]):
  fpath = os.path.join(path2files, fn) # e.g. "File_24-08-26-18-02-03.txt")

  # try to read as csv file
  df = pd.read_csv(
    fpath,
    names            = colnames,
    sep              = "\s+",
    #delim_whitespace = True,
    index_col        = False,
    usecols          = 1+np.arange(32)[::2],
    header           = None,
    on_bad_lines     = "skip",
  )

  df["Time"] = pd.to_datetime(
    df["Time"], 
    yearfirst = True,
    format    = "%y:%m:%d:%H:%M:%S.%f"
  )
  # Set timestamp as index
  df = df.set_index("Time")
  # add the timestamp as a variable
  df["Time"] = df.index.copy()
  
  # convert strings of numerical data to numerical data
  for k in df.keys():
    if "Time" not in k:
      df[k] = pd.to_numeric(df[k], errors="coerce")

  # Resample onto regular (time) domain with raw timestamp as index (domain)
  # TODO determine the best resampling approach
  #  -> check if pandas allow for nearest, linear, cubic interpolation schemes
  # TODO confirm how the resampled timeseries compare to the raw timeseries
  #  -> use high freq variable to evaluate the resampling
  df = df.resample("0.05s").mean()
  # establish the global coordinate time from start
  df["tfs"] = df.index - df.index[0]
  # set the global time coord as index
  df = df.set_index("tfs") 
  

  # convert from dataframe to xarary dataset
  ds_temp = df.to_xarray()

  # ---- Resample onto regular (time) domain -----
  # NOTE Trisonica has a sampling rate of ~20Hz (logged but in reality ~10Hz max)
  #      -> this can be checked from the hist of dt's in the raw data
  #ds_temp = ds_temp.resample({"tfs" : "0.05s"}).interpolate("cubic")
  # TODO figure out why resampling sometimes produce duplicate indices
  #ds_temp = ds_temp.drop_duplicates(dim="tfs")

  # add NaNs to the missing datapoints to match the shape
  if i > 0:
    shape_old = ds_all.sizes["tfs"]
    shape_new = ds_temp.sizes["tfs"]
    largest_isnew = shape_new > shape_old
    shape_largest = max(shape_old, shape_new)
    if largest_isnew:
      dsnans = xr.full_like(ds_temp[{
        "tfs" : slice(shape_old, shape_new)
      }], np.nan)
      ds_all = xr.concat([ds_all, dsnans], dim="tfs")
    else:
      if len(ds_all.sizes) == 2:
        dsnans = xr.full_like(ds_all[{
          "flight" : i-1,
          "tfs"  : slice(shape_new, shape_old)
        }], np.nan)
      else:
        dsnans = xr.full_like(ds_all[{
          "tfs"  : slice(shape_new, shape_old)
        }], np.nan)
      ds_temp = xr.concat([ds_temp, dsnans], dim="tfs")
    
    ds_all = xr.concat([ ds_all, ds_temp], dim="flight")

  if ds_all.sizes == {}:
    ds_all = ds_temp.copy()

ds_all.to_netcdf(os.path.join(path2files, "svalbard_trisonica_all_flights.nc"))
