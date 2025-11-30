import config
import os
import xarray as xr
from matplotlib import pyplot as plt
import torch

ds_merged = xr.open_dataset(os.path.join(config.DATAPATH, "svalbard_merged.nc") )
breakpoint()
# define reference position
xref = ds_merged["UTM.easting"].isel(flight=11).dropna(dim="tfs").min().values - 50
yref = ds_merged["UTM.northing"].isel(flight=11).dropna(dim="tfs").min().values - 50

print("x and y ref is : ", xref, yref)

# define keys of DAs to be converted to tensors
keys_ch4 = [ 
  "CH4 (ppm)", 'P (mbars)', 'T0 (degC)',                 # gas analyser
  'T5 (degC)', 'Tgas(degC)', 'Det Bkgd', 'H2O (ppm)',    # gas analyser
  'S', 'S2', 'D', 'DV', 'ucorr', 'vcorr', 'wcorr', 'T', 'P',              # anemometer
  #"UTM.northing", "UTM.easting", "tfs", "datetime", "OSD.height [m]", "OSD.altitude [m]" # drone
  "UTM.northing", "UTM.easting", "tfs", "datetime", "RTK.aircraftEllipsoidalHeight [m]", "RTK.aircraftGeoidHeight [m]" # drone
]
# keys not to take rolling avg of
keys_nonavg = [
  "CH4 (ppm)", "Det Bkgd", # gas analyser
  'S', 'S2', 'D', 'DV', 'ucorr', 'vcorr', 'wcorr', 'T', 'P',              # anemometer
  #"UTM.northing", "UTM.easting", "tfs", "datetime", "OSD.height [m]", "OSD.altitude [m]", # drone
  "UTM.northing", "UTM.easting", "tfs", "datetime", "RTK.aircraftEllipsoidalHeight [m]", "RTK.aircraftGeoidHeight [m]" # drone
]
names_ch4 = [
  "ch4", "Pmbars_cell", "T0_degC", "T5_degC", "Tgas_degC", "det_bkgd", "h2o",  
  'S_anem', 'S2_anem', 'D_anem', 'DV_anem', 'u', 'v', 'w', 'T_anem_degC', "P_anem_kPA",
  "northing", "easting", "tfs", "datetime", "h_ellipsoidal", "h_geoid"
]
# get the relevant ch4 keys
ds_ch4 = ds_merged[keys_ch4]
ds_ch4["RTK.aircraftOrthometricHeight [m]"] = ds_ch4["RTK.aircraftEllipsoidalHeight [m]"] - ds_ch4["RTK.aircraftGeoidHeight [m]"]
keys_ch4    = keys_ch4 + ["RTK.aircraftOrthometricHeight [m]"]
keys_nonavg = keys_ch4 + ["RTK.aircraftOrthometricHeight [m]"]
names_ch4   = names_ch4 + ["h_ortho"]

# define rolling avg window size
window_size = 1
fn_suffix = ""
tensordir = "nonavg_xref%i_yref%i"%(xref, yref)
for i in ds_ch4.flight.values:
  # get important information on 
  date = str(ds_ch4["datetime"][i].dropna(dim="tfs").dt.date[0].values).replace("-", "_")
  time_start = str(ds_ch4["datetime"][i].dropna(dim="tfs").dt.time[0].values).replace(":","_").replace(".","_")
  (hour, minute, seconds, desimalsec) = time_start.split("_")

  # time from start for ch4 measurement at each flight
  tfs_nonan = ds_ch4["CH4 (ppm)"][i].dropna(dim="tfs").tfs

  
  ds_ch4["UTM.easting"][i]  -= xref
  ds_ch4["UTM.northing"][i] -= yref

  # store values in key as tensor 
  for fn, key in zip(names_ch4, keys_ch4):
    if key == "tfs":
      tensor = torch.tensor(tfs_nonan.values.astype(float), dtype=torch.float)
    #elif key not in keys_nonavg:
     # tensor = torch.tensor(ds_ch4[key][i].sel(tfs=tfs_nonan).rolling(tfs=window_size).mean().values.astype(float), dtype=torch.float)
      #fn_suffix = "_rollavg_ws{ws}".format(ws=window_size)
    else:
      tensor = torch.tensor(ds_ch4[key][i].sel(tfs=tfs_nonan).values.astype(float), dtype=torch.float)
    torch.save(
      tensor,
      f = os.path.join(
        config.DATAPATH, 
        "tensordata",
        tensordir,
        "{fn}_xref{xr}_yref{yr}_timestart_date{date}_h{h}_m{m}_s{s}_d{d}_flight{flight}{suffix}.pt".format(
          fn     = fn,
          xr     = int(xref),
          yr     = int(yref),
          date   = date,
          h      = hour,
          m      = minute,
          s      = seconds,
          d      = desimalsec,
          flight = i,
          suffix = fn_suffix,
        ),
      )
    )
