# All the splitting and synchronizing related functions that must be done
# with all the datasets present will be added here
"""
# iterate through all splits
trisonica_splits = []
# add the first flight outside the loop
trisonica_splits.append(ds_trisonica.isel(
    flight_tris=0, tfs=ds_trisonica.isel(flight_tris=0).tfs>=0
))
gbins_trisonica = ds_trisonica.groupby_bins("Time", trisonica_split_datetimes)
# TODO save the intermediate time series as these (can) contain valuable temporal statistics
# define a leftover list for temporal statistics when drone i not armed but trisonica still logs
trisonica_leftovers = []
dtris = [v for v in ds_trisonica.sizes.values()]
from timeseries_tools import sel_gbins_window

# ----- Synchronize each trisonica flight -------------------------------------------
from plot_tools import plot_trisonica_checksynch

# ------------ Splitting and synching trisonica dataset ----------------------------
for i, key in enumerate([k for k in gbins_trisonica.groups.keys()]):
  # NOTE only even indices is flights and odd correspond to time between flights
  if not i%2:
    trisonica_window = sel_gbins_window(
      ds    = ds_trisonica,
      gbins = gbins_trisonica,
      key   = key,
      shape = dtris
    )
    # removie duplicates in domain
    trisonica_window = trisonica_window.drop_duplicates(dim="tfs")
    # pitch trisonica
    pitch_trisonica = trisonica_window["PI"].rolling(tfs=20).mean()
    # associated pitch drone
    ifr = idrone_trisflights[i//2+1]
    print(ifr)
    pitch_drone = ds_flightrecords.isel(flight_frec=ifr)["OSD.pitch"]
    offset_coarse, offset_fine, da_corrected = overlay_timeseries(
      da1 = pitch_trisonica,
      da2 = pitch_drone,
      offset_coarse = np.array(0).astype("<m8[ns]"),
    )
    # plot before offset correction
    #pitch_trisonica.plot(label="TriSonica")
    # correct the offset
    #pitch_trisonica["tfs"] = pitch_trisonica["tfs"] - offset_fine - np.array([500], "<m8[ms]")
    # plot offset mark and drone timeseries of pitch
    #plt.vlines(offset_fine, -10,10, ls="dashed", color="black")
    #ds_flightrecords.isel(flight_frec=ifr)["OSD.pitch"].plot(label="Drone")
    #pitch_trisonica.plot(label="Corrected TriSonica")
    #plt.legend(); plt.show()

    # correct for the offset
    # NOTE offset alwys positive because splits were defined before drone was armed (rec. starts)
    # NOTE subtracting 1s additionally becuase we used 20 timeframes rolling avg. to compute offset
    trisonica_window["tfs"] = trisonica_window["tfs"] - offset_fine - np.array([1], "<m8[s]")
    trisonica_splits.append( trisonica_window )

# ----- Merging the trisonica dataset --------
ds_trisonica = xr.concat(
  [ds.drop_duplicates(dim="tfs") for ds in trisonica_splits],
  dim="flight_tris"
)
del trisonica_splits
# TODO make above synch and split loop to a function and move to time series tools script
ds_trisonica.to_netcdf(os.path.join(PATH, "trisonica", "svalbard_trisonica_corrected_split_flights.nc"))
"""

