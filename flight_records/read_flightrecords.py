import xarray as xr
import pandas as pd
import os
import numpy as np
from matplotlib import pyplot as plt

PATH = "/home/johanfag/Projects/lagoon-pingo-analysis/flight_records"

# make a list of csv filenames
fns = [x for x in os.listdir(PATH) if "csv" in x]
# sort the files according to date
fns.sort()
# keys to save
keys_to_save = [
  'CUSTOM.date [local]', 'CUSTOM.updateTime [local]', 'OSD.flyTime [s]', # time variables
  'OSD.latitude', 'OSD.longitude',                             # drone hor position
  # height above ground?  altitude (above sealevel)?
  'OSD.height [m]', 'OSD.altitude [m]',                        # drone vert position
  'OSD.xSpeed [m/s]', 'OSD.ySpeed [m/s]', 'OSD.zSpeed [m/s]',  # drone velocity
  'WEATHER.windDirection', 'WEATHER.windSpeed [m/s]',          # wind variable estimation
  'OSD.pitch', 'OSD.roll', 'OSD.yaw',                          # orientation drone 
]

# make an xarray dataset
ds_flightrecords = xr.Dataset()
for i, x in enumerate(fns):
  # the filename from DJI is header_date_number-device.csv
  df_temp =  pd.read_csv(
    filepath_or_buffer = os.path.join(PATH, x),
    sep                = ";",
    skiprows           = 1,
    on_bad_lines       = "skip",
    index_col          = False,
    usecols            = keys_to_save,
    decimal            = ",",
  )
  df_temp["datetime"] = pd.to_datetime(
    [
      "%s %s"%( x,y.replace(",",".").replace("p.m.", "PM").replace("a.m.", "AM")) for x,y in zip(
        df_temp["CUSTOM.date [local]"].astype(str).to_numpy(), 
        df_temp["CUSTOM.updateTime [local]"].astype(str).to_numpy()
      )
    ],
    dayfirst = True,
    format="%d.%m.%Y %I:%M:%S.%f %p",
  )
  # convert all vars that are numeric
  for k in df_temp.keys():
    if "datetime" not in k:
      df_temp[k] = pd.to_numeric(df_temp[k], errors="coerce")

  # establish the global coordinate time from start
  # -> resample from later
  df_temp = df_temp.set_index("datetime")
  # copy the timestamp as a variable
  df_temp["datetime"] = df_temp.index.copy()
  #---- Resample onto regular (time) domain -----
  # NOTE DJI M300 has a sampling rate of ~10Hz
  #      -> this can be checked from the hist of dt's in the raw data
  #      -> Resample with timestamp as index
  df_temp = df_temp.resample("0.1s").mean()
  # compute the time from start based on the regular (equidist.) timestamp
  df_temp["tfs"] = df_temp.index - df_temp.index[0]
  # set index from timestamp to time from start as this is a global time coord
  df_temp = df_temp.set_index("tfs")
  # convert dataframe to dataset
  ds_temp = xr.Dataset.from_dataframe( df_temp )
  # ---- Resample onto regular (time) domain -----
  # NOTE drone has a sampling rate of ~10Hz 
  #      -> this can be checked from the hist of dt's in the raw data
  #ds_temp = ds_temp.resample({"tfs" : "0.1s"}).interpolate("cubic")
  # TODO figure out why resampling sometimes produce duplicate indices
  #ds_temp = ds_temp.drop_duplicates(dim="tfs")

  # add NaNs to the missing datapoints to match the shape
  if i > 0:
    shape_old = ds_flightrecords.sizes["tfs"]
    shape_new = ds_temp.sizes["tfs"]
    largest_isnew = shape_new > shape_old
    shape_largest = max(shape_old, shape_new)
    if largest_isnew:
      dsnans = xr.full_like(ds_temp[{
        "tfs" : slice(shape_old, shape_new)
      }], np.nan)
      ds_flightrecords = xr.concat([ds_flightrecords, dsnans], dim="tfs")
    else:
      if len(ds_flightrecords.sizes) == 2:
        dsnans = xr.full_like(ds_flightrecords[{
          "flight" : i-1, 
          "tfs"    : slice(shape_new, shape_old)
        }], np.nan)
      else:
        dsnans = xr.full_like(ds_flightrecords[{
          "tfs"  : slice(shape_new, shape_old)
        }], np.nan)
      ds_temp = xr.concat([ds_temp, dsnans], dim="tfs")
  
  if ds_flightrecords.sizes == {}:
    ds_flightrecords = ds_temp.copy()
  else:
    # TODO fix issue due to pandas index (tfs) has duplicate values
    # NOTE errmsg: ValueError: cannot reindex or align along dimension 'tfs' because the (pandas) index has duplicate values
    ds_flightrecords = xr.concat([ ds_flightrecords, ds_temp], dim="flight")

# example plot of height per datetime
fig, ax = plt.subplots(1,1)
ax.plot(
  ds_flightrecords.isel(flight=0)["datetime"], 
  ds_flightrecords.isel(flight=0)["OSD.height [m]"]
)
fig.show()

# rename illegal variable names, e.g. not allowed to use /
ds_flightrecords = ds_flightrecords.rename_vars({key : key.replace("/", "_") for key in ds_flightrecords.keys() if "/" in key})

# save to netcdf
ds_flightrecords.to_netcdf(os.path.join(PATH, "svalbard_flightrecords.nc") )
