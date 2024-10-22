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
        ds_all.drop_duplicates(  dim="tfs" ), 
        ds_temp.drop_duplicates( dim="tfs" )
      ], 
      dim="flight"
    )

  if ds_all.sizes == {}:
    ds_all = ds_temp.copy()

# rename variables with illegal symbols, e.g. /
ds_all = ds_all.rename_vars({x : x.replace("/", "_") for x in ds_all.keys()}) 

# TODO split the several logs per flight into different flights
# -> determine the slices by inspection aka manually
# --- Split dataset by date - on some dates several flights in one log file ----
# Date : 27.08.24
# --- 1st split ---
t1_270824     = np.array([0.33e12]).astype("<m8[ns]")
t2_270824     = np.array([2.35e12]).astype("<m8[ns]")
idx_t1_270824 = ( ds_all.tfs < t1_270824 ).sum().values
idx_t2_270824 = ( ds_all.tfs < t2_270824).sum().values
ds270824_1    = xr.full_like(ds_all.isel(flight=0), np.nan)

# NOTE keeps the old tfs indexing
ds270824_1.loc[{"tfs" : ds_all.tfs[idx_t1_270824:idx_t2_270824]}] = ds_all.isel(flight=0, tfs=slice(idx_t1_270824, idx_t2_270824) )

# Shift such that tfs at index 0 to 0
mask = ~ds270824_1["Dheader"].isnull()
ds270824_1["tfs"] = ds270824_1["tfs"] - ds270824_1["tfs"][mask][0]   

# NOTE new indexing starting from 0
#ds270824_1.loc[{"tfs" : ds_all.tfs[:idx_t2_270824-idx_t1_270824]}] = ds_all.isel(flight=0, tfs=slice(0, idx_t2_270824 - idx_t1_270824) )

# --- 2nd split ----
t3_270824     = np.array([3.11e12]).astype("<m8[ns]")
t4_270824     = np.array([4.78e12]).astype("<m8[ns]")
idx_t3_270824 = (ds_all.tfs < t3_270824).sum().values
idx_t4_270824 = (ds_all.tfs < t4_270824).sum().values
ds270824_2    = xr.full_like(ds_all.isel(flight=0), np.nan)

# NOTE keps the old tfs indexing
ds270824_2.loc[{"tfs" : ds_all.tfs[idx_t3_270824:idx_t4_270824]}] = ds_all.isel(flight=0, tfs=slice(idx_t3_270824, idx_t4_270824) )

# Shift such that tfs at index 0 to 0
mask = ~ds270824_2["Dheader"].isnull()
ds270824_2["tfs"] = ds270824_2["tfs"] - ds270824_2["tfs"][mask][0]   

# NOTE set correct tfs indexing but timestamp becomes incorrect 
#ds270824_2.loc[{"tfs" : ds_all.tfs[:idx_t4_270824-idx_t3_270824]}] = ds_all.isel(flight=0, tfs=slice(0, idx_t4_270824 - idx_t3_270824) )

# Date : 29.08.24
# TODO double check that this is correct now
# --- 1st split ---
t1_290824     = np.array([0.15e12]).astype("<m8[ns]")
t2_290824     = np.array([1.65e12]).astype("<m8[ns]")
idx_t1_290824 = ( ds_all.tfs < t1_290824 ).sum().values
idx_t2_290824 = ( ds_all.tfs < t2_290824).sum().values
ds290824_1    = xr.full_like(ds_all.isel(flight=0), np.nan)

# NOTE old indexing -> correct timestamp but incorrect indexing
ds290824_1.loc[{"tfs" : ds_all.tfs[idx_t1_290824:idx_t2_290824]}] = ds_all.isel(flight=1, tfs=slice(idx_t1_290824, idx_t2_290824) )

# -> shift indexing s.t. tfs at index 0 is 0
mask = ~ds290824_1["Dheader"].isnull()
ds290824_1["tfs"] = ds290824_1["tfs"] - ds290824_1["tfs"][mask][0]   

# NOTE new indexing -> incorrect timestamp
#ds290824_1.loc[{"tfs" : ds_all.tfs[:idx_t2_290824-idx_t1_290824]}] = ds_all.isel(flight=1, tfs=slice(0, idx_t2_290824 - idx_t1_290824) )

# --- 2nd split ---
t3_290824     = np.array([1.95e12]).astype("<m8[ns]")
t4_290824     = np.array([3.28e12]).astype("<m8[ns]")
idx_t3_290824 = ( ds_all.tfs < t3_290824 ).sum().values
idx_t4_290824 = ( ds_all.tfs < t4_290824 ).sum().values
ds290824_2    = xr.full_like(ds_all.isel(flight=0), np.nan)

# NOTE old indexing -> correct timestamp but incorrect indexing
ds290824_2.loc[{"tfs" : ds_all.tfs[idx_t3_290824:idx_t4_290824]}] = ds_all.isel(flight=1, tfs=slice(idx_t3_290824, idx_t4_290824) )

# -> shift indexing s.t. tfs at index 0 is 0
mask = ~ds290824_2["Dheader"].isnull()
ds290824_2["tfs"] = ds290824_2["tfs"] - ds290824_2["tfs"][mask][0]   

# NOTE new indexing -> incorrect timestamp
#ds290824_2.loc[{"tfs" : ds_all.tfs[:idx_t4_290824-idx_t3_290824]}] = ds_all.isel(flight=1, tfs=slice(0, idx_t4_290824 -idx_t3_290824) )

# --- 3rd split ---
t5_290824     = np.array([4.28e12]).astype("<m8[ns]")
t6_290824     = np.array([4.98e12]).astype("<m8[ns]")
idx_t5_290824 = ( ds_all.tfs < t5_290824 ).sum().values
idx_t6_290824 = ( ds_all.tfs < t6_290824 ).sum().values
ds290824_3    = xr.full_like(ds_all.isel(flight=0), np.nan)

# NOTE old indexing -> correct timestamp bu tincorrect indexing
ds290824_3.loc[{"tfs" : ds_all.tfs[idx_t5_290824:idx_t6_290824]}]= ds_all.isel(flight=1, tfs=slice(idx_t5_290824, idx_t6_290824) )

# -> shift indexing s.t. tfs at index 0 is 0
mask = ~ds290824_3["Dheader"].isnull()
ds290824_3["tfs"] = ds290824_3["tfs"] - ds290824_3["tfs"][mask][0]   

# NOTE new indexing -> incorrect timestamp
#ds290824_3.loc[{"tfs" : ds_all.tfs[:idx_t6_290824-idx_t5_290824]}]= ds_all.isel(flight=1, tfs=slice(0, idx_t6_290824 - idx_t5_290824) )

# --- 4th split --- NOTE there were only 3 flights so this is wrong
"""
t7_290824     = np.array([4.28e12]).astype("<m8[ns]")
t8_290824     = np.array([4.98e12]).astype("<m8[ns]")
idx_t7_290824 = ( ds_all.tfs < t7_290824 ).sum().values
idx_t8_290824 = ( ds_all.tfs < t8_290824 ).sum().values
ds290824_4    = xr.full_like(ds_all.isel(flight=0), np.nan)
#ds290824_4.loc[{"tfs" : ds_all.tfs[idx_t7_290824:idx_t8_290824]}] = ds_all.isel(flight=1, tfs=slice(idx_t7_290824, idx_t8_290824) )
ds290824_4.loc[{"tfs" : ds_all.tfs[:idx_t8_290824-idx_t7_290824]}] = ds_all.isel(flight=1, tfs=slice(0, idx_t8_290824 - idx_t7_290824) )
"""
# Concatenate the datasets after split
ds_merged = xr.concat([
    ds270824_1,
    ds270824_2,
    ds290824_1,
    ds290824_2,
    ds290824_3,
    #ds290824_4,
    ds_all.isel(flight=2), # 310824 nr.1
    ds_all.isel(flight=3), # 310824 nr.2
    ds_all.isel(flight=4), # 310824 nr.3
    ds_all.isel(flight=5), # 310824 nr.4
    ds_all.isel(flight=6), # 010924 nr.1-4 : use offset computed from other flights + split based on times from drone records
  ],
  dim = "flight",
)
#TODO determine to split or keep one length
# -> can use the times from the drone flights to determine the splitting once the offset is computed
"""
# Date: 01.09.24
# --- 1st split ---
t1_010924     = np.array([0.15e12]).astype("<m8[ns]")
t2_010924     = np.array([0.6e12]).astype("<m8[ns]")
idx_t1_010924 = ( ds_all.tfs < t1_010924 ).sum().values
idx_t2_010924 = ( ds_all.tfs < t2_010924).sum().values
ds010924_1    = ds_all.isel(flight=7, tfs=slice(idx_t1_010924, idx_t2_010924) )

# --- 2nd split ---
t3_010924     = np.array([0.85e12]).astype("<m8[ns]")
t4_010924     = np.array([1.65e12]).astype("<m8[ns]")
idx_t3_010924 = ( ds_all.tfs < t3_010924 ).sum().values
idx_t4_010924 = ( ds_all.tfs < t4_010924 ).sum().values
ds010924_2    = ds_all.isel(flight=7, tfs=slice(idx_t3_010924, idx_t4_010924) )

# --- 3rd split ---
t5_010924     = np.array([1.95e12]).astype("<m8[ns]")
t6_010924     = np.array([3.28e12]).astype("<m8[ns]")
idx_t5_010924 = ( ds_all.tfs < t5_010924 ).sum().values
idx_t6_010924 = ( ds_all.tfs < t6_010924 ).sum().values
ds010924_3    = ds_all.isel(flight=7, tfs=slice(idx_t5_010924, idx_t6_010924) )

# --- 4th split ---
t7_010924     = np.array([4.28e12]).astype("<m8[ns]")
t8_010924     = np.array([4.98e12]).astype("<m8[ns]")
idx_t7_010924 = ( ds_all.tfs < t7_010924 ).sum().values
idx_t8_010924 = ( ds_all.tfs < t8_010924 ).sum().values
ds010924_4    = ds_all.isel(flight=7, tfs=slice(idx_t7_010924, idx_t8_010924) )
"""
# Compute locations of the tripod at the three locations
# -> Format : (lat, lon), set alt later
# Date(s): 27.08.24
loc1 = [ # on the north side of the large pond
  (78.24129, 15.75064), # Camera iPhone11: Straigt aboce the tripod mount
  (78.24125, 15.75063), # Camera iPhone11: south side of tripod
  (78.24126, 15.75056), # Camera iPhone11: west side of tripod
  (78.24130, 15.75067), # Camera iPhone11: NNW side of tripod
  (78.24138, 15.74978), # Camera iPhone11: NNE side of tripod
]

# Date(s): {29, 31}.08.24
loc2 = [ # on top of the Pingo between the two ponds
  (78.23975, 15.75372), # Garmin GPSMAP position from top of tripod  
  (78.23977, 15.75403), # Camera iPhoneSE Gen2: east side of the tripod
  (78.23975, 15.75408), # Camera iPhoneSE Gen2: southe side of the tripod
  (78.23975, 15.75385), # Camera iPhoneSE Gen2: west side of the tripod
  (78.23976, 15.75372), # Camera iPhoneSE Gen2: WNW side of the tripod
  (78.23977, 15.75382), # Camera iPhoneSE Gen2: NNW side of the tripod
]

# Date(s): 01.09.24
loc3 = [ # On the west side of the middle between the two ponds
  (78.23994, 15.75100), # Garmin GPSMAP position from the top of the tripod
  (78.23994, 15.75098), # Camera iPhoneSE Gen2: ENE side of the tripod
  (78.23994, 15.75098), # Camera iPhoneSE Gen2: ESE side of the tripod
]

# Add location of the tripod at each flight
# --- Computing the mean/other statistic of the position of the tripod 
#     -> from the GPS and camera position
meanloc1 = np.mean(loc1, axis=0)
meanloc2 = np.mean(loc2, axis=0)
meanloc3 = np.mean(loc3, axis=0)
# NOTE have to look at the data before determining the which flight nr is associated to which tripod position 
# -> because the logging was not always stopped after each flight
ds_merged["lat_tripod"] = ("flight", [
  meanloc1[0], #1 27.08.24 - 2 flight in one
  meanloc1[0], #1 27.08.24 - 2 flight in one
  meanloc2[0], #2 29.08.24 - 3 flight in one
  meanloc2[0], #2 29.08.24 - 3 flight in one
  meanloc2[0], #2 29.08.24 - 3 flight in one
  meanloc2[0], #3 31.08.24
  meanloc2[0], #4 31.08.24
  meanloc2[0], #5 31.08.24
  meanloc2[0], #6 31.08.24
  meanloc3[0], #7 01.09.24 - 4 flight in one
])

ds_merged["lon_tripod"] = ("flight", [
  meanloc1[1], #1 27.08.24 - 2 flight in one
  meanloc1[1], #1 27.08.24 - 2 flight in one
  meanloc2[1], #2 29.08.24 - 3 flight in one
  meanloc2[1], #2 29.08.24 - 3 flight in one
  meanloc2[1], #2 29.08.24 - 3 flight in one
  meanloc2[1], #3 31.08.24
  meanloc2[1], #4 31.08.24
  meanloc2[1], #5 31.08.24
  meanloc2[1], #6 31.08.24
  meanloc3[1], #7 01.09.24 - 4 flight in one
])

# NOTE try in the merge script first as we need the drone position as pos_retro = pos_drone
# TODO add retro location as well
# NOTE mostly mounted on the drone but in the experiment where all sensors were used it was placed on the ground

# save to netcdf
ds_merged.to_netcdf(
  os.path.join(ROOT, PATH, "svalbard_gasfinder_all_flights.nc"),
  engine = "netcdf4",
  format = "NETCDF4",
)

