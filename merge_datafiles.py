import xarray as xr
import os
from matplotlib import pyplot as plt

# define the root and relevant local directories
ROOT = "/home/johanfag/"
local = "Projects/lagoon-pingo-analysis"
PATH = os.path.join(ROOT, local)

# open the flight record dataset
fn_flightrecords = "flight_records/svalbard_flightrecords.nc"
ds_flightrecords = xr.open_dataset(os.path.join(PATH, fn_flightrecords) )
ds_flightrecords = ds_flightrecords.rename_dims({
  "flight" : "flight_frec",
  "index"  : "index_frec"
})
ds_flightrecords = ds_flightrecords.rename({"index" : "index_frec"})

# open aeris dataset
fn_aeris = "aeris/svalbard_aeris_all_flights.nc"
ds_aeris = xr.open_dataset(os.path.join(PATH, fn_aeris) )
ds_aeris = ds_aeris.rename_dims({
  "flight" : "flight_aeris",
  "index"  : "index_aeris"
})
ds_aeris = ds_aeris.rename({"index" : "index_aeris"})

# open trisonica dataset
fn_trisonica = "trisonica/svalbard_trisonica_all_flights.nc"
ds_trisonica = xr.open_dataset(os.path.join(PATH, fn_trisonica) )
ds_trisonica = ds_trisonica.rename_dims({
  "flight" : "flight_tris",
  "index"  : "index_tris"
})
ds_trisonica = ds_trisonica.rename({"index" : "index_tris"})

# open gasfinder dataset
fn_gasfinder = "gasfinder/svalbard_gasfinder_all_flights.nc"
ds_gasfinder = xr.open_dataset(os.path.join(PATH, fn_gasfinder) )
ds_gasfinder = ds_gasfinder.rename_dims({
  "flight" : "flight_gasf",
  "index"  : "index_gasf"
})
ds_gasfinder = ds_gasfinder.rename({"index" : "index_gasf"})

# create merged datset

ds_merged = xr.merge([
  ds_flightrecords,
  ds_aeris,
  ds_trisonica,
  ds_gasfinder
])

# rename illegal variable names, e.g. not allowed to use /
ds_merged = ds_merged.rename_vars({key : key.replace("/", "_") for key in ds_merged.keys() if "/" in key})

# plot the time stamps as a sanity check
fig, axs = plt.subplots(2,4)
[axs[0,i].set_title(t) for i,t in enumerate(["Flight records", "Aeris", "Trisonica", "Gasfinder"]) ]
for i, (ds, timekey, fkey, ikey) in enumerate(zip(
  [ds_flightrecords, ds_aeris, ds_trisonica, ds_gasfinder],
  ["datetime", "Time Stamp", "Time", "date_time"],
  ["flight_frec", "flight_aeris", "flight_tris", "flight_gasf"],
  ["index_frec", "index_aeris", "index_tris", "index_gasf"],
)):
  # check the logging freq of the drone
  ds["dt"] = xr.zeros_like(ds[timekey].astype(float))
  for j in range(ds.sizes[fkey]):
    time = ds.isel({fkey : j})[timekey]
    masknan = ~time.isnull()
    dt = time[masknan][1:].values - time[masknan][:-1].values
    ds["dt"].loc[{fkey:j, ikey : masknan.cumsum()[masknan][:-1]-1}] = dt
    # plot the time vs. index
    axs[0,i].plot(time)
    # plot hist over detla t
    axs[1,i].hist(ds["dt"].loc[{fkey:j, ikey : masknan.cumsum()[masknan][:-1]-1}])
    # print flight duration in minutes
    d_max_min = time[masknan].max().astype(float).values - time[masknan].min().astype(float).values
    print("Flight ", j, "Timekey : ", timekey, ", max - min", d_max_min*1e-9/60)

breakpoint()
# plot the first timeseries overlapping
f, axes = plt.subplots(2,1)
axes[0].plot(
  ds_aeris.isel(flight_aeris=0)["Time Stamp"], 
  ds_aeris.isel(flight_aeris=0)["CH4 (ppm)"], 
  color = "blue",
  label="CH4 [ppm]"
)
axes[1].plot(
  ds_trisonica.isel(flight_tris=0)["Time"] - ds_trisonica.isel(flight_tris=0)["Time"][0] + ds_aeris.isel(flight_aeris=0)["Time Stamp"][0], 
  ds_trisonica.isel(flight_tris=0)["W"], 
  color = "orange",
  label="w [m/s]"
)
f.legend()


breakpoint()

# save merged dataset
ds_merged.to_netcdf(
  os.path.join(PATH, "svalbard_merged.nc"),
  format = "NETCDF4",
  engine = "netcdf4",
)

