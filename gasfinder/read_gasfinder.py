import os, sys, numpy as np
from matplotlib import pyplot as plt
import pandas as pd
import xarray as xr

# setup paths and filenames
ROOT = "/home/johanfag"
PATH = "Projects/lagoon-pingo-analysis/gasfinder"
path2files = os.path.join(ROOT, PATH)
# config plotting
import matplotlib as mpl
plotparams = {
  "lines.markersize" : 1,
  "lines.linewidth"  : 2,
}
for k, v in plotparams.items():
  mpl.rcParams[k] = v

# make a list of csv filenames
fns = [x for x in os.listdir(path2files) if "csv" in x]
# sort by date
fns.sort()

# column names from inspection of log file
headers_log = [
  "Dheader", 
  "gas_concentration", 
  "confidence_factor_R2", 
  "distance",
  "light_level", 
  "date_time", 
  "ser_nr", 
  "status_code", 
  "check_sum"
]

header_types = [
  str,
  float,
  float,
  float,
  float,
  str,# pd.Timestamp,
  str,
  str,
]


dtype_dict = {x : y for (x, y) in zip(headers_log, header_types)}

header_dimensions = [
  "ppmm",
  None,
  "m",
  None,
  "YYYY/MM/DD HH:MM:SS",
  None,
  None,
  None
]


header_descriptions = [
  "Header designating the type of data",
  "In ppmm (parts per million meter)",
  "Between 0 and 99",
  "User-set distance to retro in meters",
  "returning light level",
  "current date and time",
  "identification number of the system",
  "code giving system operating status",
  "checks the data stream for erros",
]

headers_range = [
  None,
  [0,99999999],
  [0,99],
  [1, 9999],
  [1000,16384],
  None,
  None,
  ["1", "FFFF"],
  ["0", "FF"],
]

# make empty dataset
ds_all = xr.Dataset()

for i, fn in enumerate(fns):
  filepath = os.path.join(ROOT, PATH, fn)
  log = pd.read_csv(
    filepath, 
    names = headers_log, 
    on_bad_lines="skip", 
    skiprows=1
  )
  for k,v in dtype_dict.items():
      if v is float:
          log[k] = pd.to_numeric(log[k], errors="coerce")
      else:
          log[k].astype(v)

  # remove buggy datapoints
  nobug_mask = (log["Dheader"].astype(str) == "$GFDTA") # the buggy lines with Dheader $GFDBG gets filtered out already in the read_csv function
  #log.loc[nobug_mask, "date_time"] = pd.to_datetime(log.loc[nobug_mask, "date_time"])
  log["date_time"] = pd.to_datetime(log["date_time"])
  # establish the global coordinate time from start
  log["tfs"] = log["date_time"] - log["date_time"][0]
  log = log.set_index("tfs")

  # make dataset from dataframe
  ds_temp = log.to_xarray()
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
    
    #  ----- Merge consecutive temp. datsets into one -------
    # NOTE dropping the duplicate values (different variable value at same index, aka tfs)
    # -> instead of some average or similar
    # -> defaults to left value, also here not apparent what to choose  
    ds_all = xr.concat(
      [ 
        ds_all.drop_duplicates(dim="tfs"), 
        ds_temp.drop_duplicates(dim="tfs")
      ], 
      dim="flight"
    )

  if ds_all.sizes == {}:
    ds_all = ds_temp.copy()

# rename variables with illegal symbols, e.g. /
ds_all = ds_all.rename_vars({x : x.replace("/", "_") for x in ds_all.keys()}) 

# TODO
# Compute locations of the tripod at the three locations
# -> Format : (lat, lon, alt)
loc1 = []
loc2 = []
loc3 = []

# TODO
# Add location of the tripod at each flight
ds_all["pos_tripod"] = ("flight", [


# save to netcdf
ds_all.to_netcdf(
  os.path.join(ROOT, PATH, "svalbard_gasfinder_all_flights.nc"),
  engine = "netcdf4",
  format = "NETCDF4",
)
 
