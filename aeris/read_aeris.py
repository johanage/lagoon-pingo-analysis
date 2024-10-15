import xarray as xr
import os
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt

# define directories where data and git repo is
PATH = "/home/johanfag/Projects/lagoon-pingo-analysis/"
datadir = "aeris"
path2files = os.path.join(PATH, datadir)

# make empty dataset for all flights
ds_all = xr.Dataset()

# make a list of csv filenames
fns = [x for x in os.listdir(path2files) if "Eng.txt" in x]
# sort by date
fns.sort()

# read all files and merge into one dataset
for i,fn in enumerate(fns):
  fpath = os.path.join(path2files, fn) # e.g. "File_24-08-26-18-02-03.txt")

  # try to read as csv file
  df = pd.read_csv(
    fpath,
    index_col        = False,
    header           = 0,
    on_bad_lines     = "skip",
  )

  # convert time stamp to datetime type
  df["Time Stamp"] = pd.to_datetime(
    df["Time Stamp"],
    format   = "%m/%d/%Y %H:%M:%S.%f",
  )
  # establish the global coordinate time from start
  # -> resample from later
  df = df.set_index("Time Stamp")
  # copy the timestamp as a variable
  df["Time Stamp"] = df.index.copy()
  # ---- Resample onto regular (time) domain -----
  # NOTE Aeris has a sampling rate of ~1Hz
  #      -> this can be checked from the hist of dt's in the raw data
  #      -> Resample with timestamp as index
  df = df.resample("1s").mean()
  # compute the time from start based on the regular (equidist.) timestamp
  df["tfs"] = df.index - df.index[0]
  # set index from timestamp to time from start as this is a global time coord
  df = df.set_index("tfs")
  # convert all vars that are numeric
  for k in df.keys():
    if "Time Stamp" not in k:
      df[k] = pd.to_numeric(df[k], errors="coerce")
  # make temporary dataset
  ds_temp = df.to_xarray()
  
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

# rename variables with illegal symbols, e.g. /
ds_all = ds_all.rename_vars({x : x.replace("/", "_") for x in ds_all.keys()}) 
#ds_all = ds_all.rename_vars({"C2/C1" : "C2_C1"}) 
# save to netcdf
ds_all.to_netcdf(
  os.path.join(path2files, "svalbard_aeris_all_flights.nc"),
  engine = "netcdf4",
  format = "NETCDF4",
)
