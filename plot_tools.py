import xarray as xr
from matplotlib import pyplot as plt
# ------------- Inspection before synchronizing trisonica to drone ------------
# plot the common variables drone: pitch and roll of the drone, wind speed
"""
fprev, axes_prev = plt.subplots(1,3)
# NOTE: flight 0 for the drone was with the AltumPT camera
[axes_prev[i].plot(
  #ds_flightrecords.isel(flight_frec=1)["tfs"], 
  ds_flightrecords.isel(flight_frec=1)["datetime"], 
  ds_flightrecords.isel(flight_frec=1)[key], 
) for i, key in enumerate(["OSD.pitch", "OSD.roll", "WEATHER.windSpeed [m_s]"]) ]
# plot common variables trisonica
[axes_prev[i].plot(
  #ds_trisonica.isel(flight_tris=0)["tfs"], 
  ds_trisonica.isel(flight_tris=0)["Time"], 
  ds_trisonica.isel(flight_tris=0)[key],
  alpha=0.5,
) for i,key in enumerate(["PI", "R0", "S"]) ]
fprev.show()
#"""



# NOTE: flight 0 for the drone was with the AltumPT camera
"""
f, axes = plt.subplots(1,3)
palette1 = ["#ff5733", "#33dbff", "#75ff33"]
palette2 = ["#ff1733", "#331bff", "#499f20"]
# plot common variables trisonica
[axes[i].plot(
  #ds_trisonica.isel(flight_tris=0)["tfs"],
  ds_trisonica.isel(flight_tris=0)["Time"],
  ds_trisonica.isel(flight_tris=0)[key], 
  label = key,
  color = palette2[i],
  alpha = 0.5,
) for i, key in enumerate(["PI", "R0", "S"]) ]
# plot the drone variables
[axes[i].plot(
  #ds_flightrecords.isel(flight_frec=1)["tfs"],
  ds_flightrecords.isel(flight_frec=1)["datetime"],
  ds_flightrecords.isel(flight_frec=1)[key],
  label = key,
  color = palette1[i],
) for i, key in enumerate(["OSD.pitch", "OSD.roll", "WEATHER.windSpeed [m_s]"]) ]
f.legend()
f.show()
"""



"""fig, ax = plt.subplots(1,1)
window_size = 20
for itris, ifr in zip(itris_flights, idrone_trisflights):
  ax.plot(
    ds_flightrecords.isel(flight_frec=ifr)["datetime"],
    #ds_flightrecords.isel(flight_frec=ifr)["WEATHER.windSpeed [m_s]"],
    #ds_flightrecords.isel(flight_frec=ifr)["OSD.ySpeed [m_s]"],
    #ds_flightrecords.isel(flight_frec=ifr)["OSD.directionOfTravel"],
    ds_flightrecords.isel(flight_frec=ifr)["OSD.pitch"].rolling(tfs=window_size).mean(),
    color = "blue",
  )
  ax.plot(
    ds_trisonica.isel(flight_tris=itris)["Time"],
    #ds_trisonica.isel(flight_tris=itris)["S"].rolling(tfs=40).mean(),
    #ds_trisonica.isel(flight_tris=itris)["V"].rolling(tfs=40).mean(),
    #ds_trisonica.isel(flight_tris=itris)["D"].rolling(tfs=40).mean(),
    ds_trisonica.isel(flight_tris=itris)["PI"].rolling(tfs=2*window_size).mean(),
    color = "red",
    alpha = 0.5,
  )
ax.vlines(trisonica_split_datetimes, ymin = -15, ymax = 10, color="black", ls="dashed")
fig.show()"""

# --------------------------------------------------------------------------------------------------
# -----------------  Trisonica plotting ------------------------------------------------------------
# --------------------------------------------------------------------------------------------------


def plot_trisonica_checksynch(
  ds_flightrecords  : xr.Dataset,
  ds_trisonica      : xr.Dataset,
  ifr               : int,
  itr               : int,
):
  """
  Plots the variables we use to synchronize the data from the 
  Trisonica and the drone records.
  """
  fig, axs = plt.subplots(2,2, figsize=(15,15))
  ax = axs.flatten()
  # ------ Horisontal wind speeds and drone velocity -------------------------
  ds_trisonica.isel(flight_tris=itr)["S"].plot(ax=ax[0], label="TS S $[m/s]$")
  ds_trisonica.isel(flight_tris=itr)["U"].plot(ax=ax[0], label="TS U $[m/s]$")
  ds_trisonica.isel(flight_tris=itr)["V"].plot(ax=ax[0], label="TS V $[m/s]$")
  ds_flightrecords.isel(flight_frec=ifr)["WEATHER.windSpeed [m_s]"].plot(ax=ax[0], label="D est. S $[m/s]$")
  ds_flightrecords.isel(flight_frec=ifr)["OSD.xSpeed [m_s]"].plot(ax=ax[0], label="D.xSpeed $[m/s]$")
  ds_flightrecords.isel(flight_frec=ifr)["OSD.ySpeed [m_s]"].plot(ax=ax[0], label="D.ySpeed $[m/s]$")
  ((ds_flightrecords.isel(flight_frec=ifr)["OSD.xSpeed [m_s]"]**2 \
   + \
   ds_flightrecords.isel(flight_frec=ifr)["OSD.xSpeed [m_s]"]**2 \
  )**0.5).plot(ax=ax[0], label="Drone hor. speed $[m/s]$")
  # ---- Vertical wind speed and drone velocity --------------
  ds_trisonica.isel(flight_tris=itr)["W"].plot(ax=ax[1], label="TS W $[m/s]$")
  ds_flightrecords.isel(flight_frec=ifr)["OSD.zSpeed [m_s]"].plot(
    ax=ax[1], label="D.zSpeed $[m/s]$"
  )

  # ---- Trisonica pressure and drone altitude ----------------
  ds_trisonica.isel(flight_tris=itr)["P"].plot(ax=ax[2], label="TS P $[mBar]$")
  vert_offset = 980
  (vert_offset+ds_flightrecords.isel(flight_frec=ifr)["OSD.altitude [m]"]).plot(
    ax=ax[2], label="%im + Drone alt. $[m]$"%vert_offset,
  )
  # ---- Trisonica pressure and drone altitude ----------------
  ds_trisonica.isel(flight_tris=itr)["PI"].rolling(tfs=20).mean().plot(ax=ax[3], label="Pitch 20-roll [deg]")
  ds_flightrecords.isel(flight_frec=ifr)["OSD.pitch"].plot(
    ax=ax[3], label="Drone pitch [deg]$"
  )
  fig.legend()

  return fig


# NOTE for some reason the logger has duplicates at HH:16:39.7***, maybe this is a time where it resets or does something particular
# NOTE all domain duplicates were NaNs
"""
# check duplicates before concatinating
fig, ax = plt.subplots(1,1)
[ax.scatter(
  ds["Time"][ds.indexes["tfs"].duplicated()], 
  ds["S"][ds.indexes["tfs"].duplicated()], 
  marker="o", label=i
) for i, ds in enumerate(trisonica_splits) if ds.indexes["tfs"].duplicated().sum() != 0]
[ax.text(
  ds["Time"][ds.indexes["tfs"].duplicated()], 
  ds["S"][ds.indexes["tfs"].duplicated()],
  "%s"%ds["Time"][ds.indexes["tfs"].duplicated()].values.astype(str)
) for i, ds in enumerate(trisonica_splits) if ds.indexes["tfs"].duplicated().sum() != 0]
fig.legend(); fig.show()
"""

"""
# --------------- Split the Trisonica dataset -------------------------
# -> start with plotting all : in total 11 flights from raw log
# --> one flight each time the trisonica was turned on and off
itris_flights      = [0, 2, 2, 3, 3,  6,  6,  7,  7,  8,  8,  9,  9]
idrone_trisflights = [1, 4, 5, 6, 7, 11, 12, 13, 14, 19, 20, 21, 22]

# plotting timeseries to check overlap
for ifr, itr in zip(idrone_trisflights, range(13)):
  fig = plot_trisonica_checksynch(ds_flightrecords, ds_trisonica, ifr, itr)
  fig.savefig(os.path.join(
    "/home/johanfag/Pictures/svalbard_plots/temp",
    "droneflight_%i_trisonicaflight_%i_checksynch.png"%( ifr, itr ),
  ))
  fig.show()

"""

# --------------------------------------------------------------------------------------------------
# -----------------  Aeris plotting ----------------------------------------------------------------
# --------------------------------------------------------------------------------------------------

def plot_aeris_drone_pos(ifr, ia):
  # Flight 2 (starting from 1)
  fig, ax = plt.subplots(1,1)
  ax.plot(
    ds_aeris.isel(flight_aeris=ia)["Time Stamp"],
    ds_aeris.isel(flight_aeris=ia)["Latitude"],
  )
  [ax.plot(
    ds_flightrecords.isel(flight_frec=i)["datetime"],
    ds_flightrecords.isel(flight_frec=i)["OSD.latitude"],
  ) for i in ifr]
  fig.show()
