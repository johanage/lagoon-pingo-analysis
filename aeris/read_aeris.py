import xarray as xr
import os
import pandas as pd
import numpy as np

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
  
  # convert all vars that are numeric
  for k in df.keys():
    if "Time Stamp" not in k:
      df[k] = pd.to_numeric(df[k], errors="coerce")
  
  # make temporary dataset
  ds_temp = df.to_xarray()
  # add NaNs to the missing datapoints to match the shape
  if i > 0:
    shape_old = ds_all.sizes["index"]
    shape_new = ds_temp.sizes["index"]
    largest_isnew = shape_new > shape_old
    shape_largest = max(shape_old, shape_new)
    if largest_isnew:
      dsnans = xr.full_like(ds_temp[{
        "index" : slice(shape_old, shape_new)
      }], np.nan)
      ds_all = xr.concat([ds_all, dsnans], dim="index")
    else:
      if len(ds_all.sizes) == 2:
        dsnans = xr.full_like(ds_all[{
          "flight" : i-1,
          "index"  : slice(shape_new, shape_old)
        }], np.nan)
      else:
        dsnans = xr.full_like(ds_all[{
          "index"  : slice(shape_new, shape_old)
        }], np.nan)
      ds_temp = xr.concat([ds_temp, dsnans], dim="index")
    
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
