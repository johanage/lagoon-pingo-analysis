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
  for k in df.keys():
    if "Time" not in k:
      df[k] = pd.to_numeric(df[k], errors="coerce")

  ds_temp = df.to_xarray()
  # if want to save as .nc files for each separate flight
  #ds_all.to_netcdf(os.path.join(path2files, fn.split(".")[0]+".nc")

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

ds_all.to_netcdf(os.path.join(path2files, "svalbard_trisonica_all_flights.nc"))
