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
  'OSD.latitude', 'OSD.longitude', 'OSD.height [m]',           # drone position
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
    #dtype              = float,
    decimal            = ",",
  )#[keys_to_save]
  df_temp["datetime"] = pd.to_datetime(
    [
      "%s %s"%( x,y.replace(",",".").replace("p.m.", "pm").replace("a.m.", "am")) for x,y in zip(
        df_temp["CUSTOM.date [local]"].astype(str).to_numpy(), 
        df_temp["CUSTOM.updateTime [local]"].astype(str).to_numpy()
      )
    ],
    dayfirst = True,
    #format   = "%d.%m.%Y %I:%M:S.%f %p",
  )

  ds_temp = xr.Dataset.from_dataframe(df_temp.set_index(np.arange(df_temp.shape[0])) )
  
  # add NaNs to the missing datapoints to match the shape
  if i > 0:
    shape_old = ds_flightrecords.sizes["index"]
    shape_new = ds_temp.sizes["index"]
    largest_isnew = shape_new > shape_old
    shape_largest = max(shape_old, shape_new)
    if largest_isnew:
      dsnans = xr.full_like(ds_temp[{
        "index" : slice(shape_old, shape_new)
      }], np.nan)
      ds_flightrecords = xr.concat([ds_flightrecords, dsnans], dim="index")
    else:
      if len(ds_flightrecords.sizes) == 2:
        dsnans = xr.full_like(ds_flightrecords[{
          "flight" : i-1, 
          "index"  : slice(shape_new, shape_old)
        }], np.nan)
      else:
        dsnans = xr.full_like(ds_flightrecords[{
          "index"  : slice(shape_new, shape_old)
        }], np.nan)
      ds_temp = xr.concat([ds_temp, dsnans], dim="index")
  
  if ds_flightrecords.sizes == {}:
    ds_flightrecords = ds_temp.copy()
  else:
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
