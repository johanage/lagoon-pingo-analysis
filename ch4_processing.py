import xarray as xr
import os
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable
mpl.use("qt5agg")
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import utm
import config_merge

def get_interp_da(
  ds      : xr.Dataset,
  key     : str,
  flight  : int,
  key_support : str = "tfs",
  support     : xr.DataArray = None,
) -> xr.DataArray:
  bounds  = ds.isel(flight=flight)[key].dropna(dim=key_support).tfs[[0,-1]].values
  if support is None:
    support = ds.isel(flight=flight)[key].dropna(dim=key_support)[key_support].loc[bounds[0]:bounds[1]]
  da_bounded = ds.isel(flight=flight)[key].loc[bounds[0]:bounds[1]]
  da_interp = da_bounded.dropna(dim=key_support).interp_like(support)
  return da_interp

iflight = 12
ds         = xr.open_dataset( os.path.join(config_merge.DATAPATH, "svalbard_merged.nc") )
ch4        = ds["CH4 (ppm)"]
ch4_interp = get_interp_da(ds, "CH4 (ppm)", iflight)
x_interp = get_interp_da(ds, "UTM.easting", iflight, support=ch4_interp.tfs)
y_interp = get_interp_da(ds, "UTM.northing", iflight, support=ch4_interp.tfs)
z_interp = get_interp_da(ds, "OSD.height [m]", iflight, support=ch4_interp.tfs)
datetime_nearest = ds.isel(flight=iflight)["datetime"].sel(tfs = ch4_interp.tfs, method="nearest")
ch4_mean   = ch4_interp.rolling(tfs=10).mean()
ch4_prime  = ch4_interp - ch4_mean
fig, axs = plt.subplots(1,2)
ch4_interp.plot(ax=axs[0])
ch4_mean.plot(ax=axs[0])
ch4_prime.plot(ax=axs[1])
axs[1].set_ylabel("$c_\\mathrm{CH4}'$")
fig.tight_layout()
plt.show()

# Get the digital surface model
dsm = xr.open_dataset(
  os.path.join(config_merge.DATAPATH, "DSM-lagoon.zarr"),
  engine="zarr"
)
thermal = xr.open_dataset(
  os.path.join(config_merge.DATAPATH, "thermal.zarr"),
  engine="zarr"
)

x_dsm = dsm["X"].sel(X=x_interp, method="nearest")
y_dsm = dsm["Y"].sel(Y=y_interp, method="nearest")
z_dsm = dsm["DSM-lagoon"].sel(X=x_interp, Y=y_interp, method="nearest")
therm = thermal["thermal_zarr_test"]
x_dom = therm.X.loc[{
  "X" : slice(
    therm.X.sel(X=x_interp.min(), method="nearest")-50, 
    therm.X.sel(X=x_interp.max(), method="nearest")+50, 
  )
}]
y_dom = therm.Y.loc[{
  "Y" : slice(
    therm.Y.sel(Y=y_interp.max(), method="nearest")+50, 
    therm.Y.sel(Y=y_interp.min(), method="nearest")-50, 
  )
}]
x_ref = x_dom.min().values
y_ref = y_dom.min().values
therm_domain = therm.sel(
  X=x_dom,  
  Y=y_dom,
)
therm_flight = thermal["thermal_zarr_test"].sel(X=x_interp, Y=y_interp, method="nearest")
# plot the flight pattern - use take-off point alt as reference for 0 alt
alt_takeoff = dsm["DSM-lagoon"].sel(X=x_interp[0], Y=y_interp[0], method="nearest")

fig, axs = plt.subplots(1,2)
fig.suptitle("Startime flight : %s"%datetime_nearest[0].values)
# thermal background
therm_domain.assign_coords({
  "X" : therm_domain["X"] - x_ref,
  "Y" : therm_domain["Y"] - y_ref,
})
therm_domain[::10,::10].plot(ax=axs[0])
axs[0].collections[0].colorbar.set_label("Surface temp [$\\mathrm{C}^\\circ$]")
divider0 = make_axes_locatable(axs[0])
cax0 = divider0.append_axes("top", size="5%", pad=0.5)
# scatter plot hor plane
scat = axs[0].scatter(
  x_interp, 
  y_interp, 
  s=400*ch4_prime,
  c=ch4_interp, 
  cmap="cool",
)
axs[0].set_xlabel("x [m]")
axs[0].set_ylabel("y [m]")
plt.colorbar(scat, cax=cax0, orientation="horizontal", label="CH4 (ppm)")
# scatter plot vertical plane
scat_vert = axs[1].scatter(
  ( (x_interp - x_ref)**2 + (y_interp - y_ref)**2)**.5,
  z_interp + alt_takeoff,
  c=ch4_interp,
)
divider1 = make_axes_locatable(axs[1])
cax1 = divider1.append_axes("right", size="5%", pad=0.05)
plt.colorbar(scat_vert, cax=cax1, label="CH4 (ppm)")
# plot the surface using the nearest surface points closest to the hor pos of the drone
axs[1].plot(
  ( (x_dsm.values.flatten() - x_ref)**2 + (y_dsm.values.flatten()-y_ref)**2)**.5, 
  z_dsm.values.flatten(),
)
axs[1].set_xlabel("$d = \\Vert(x,y)\\Vert_2 [m]$")
axs[1].set_ylabel("Alt. [m] (above DEM's lowest point)")
#[ax.legend() for ax in axs]
plt.show()
breakpoint()
# ----------------------------------------------------------------------------------------
# ------- Analysis of the flight wind triangle relationsship ------------------------------
# ----------------------------------------------------------------------------------------
# -> check if it's possible to get the wind vector from the sum of the ground vector and the air vector
# - ground vector : vector related to how fast the drone is moving wrt. the ground (in the inertial coordinate sys.)
# - air vector    : vector related to the sensed wind vector field
# - wind vector   : the wind vector field in the inertial coordinate system
#yaw   = 2*np.pi/360*ds.isel(flight=iflight)["OSD.directionOfTravel"]

tfs_trisonica = ds.isel(flight=iflight)["U"].dropna(dim="tfs").tfs 
window_size = 20
yaw   = (2*np.pi/360*ds.isel(flight=iflight)["OSD.yaw"] + 2*np.pi)%(2*np.pi)
yaw   = yaw.dropna(dim="tfs").interp_like(tfs_trisonica).rolling(tfs=window_size).mean()
pitch = 2*np.pi/360*ds.isel(flight=iflight)["OSD.pitch"]
pitch = pitch.dropna(dim="tfs").interp_like(tfs_trisonica).rolling(tfs=window_size).mean()
roll  = 2*np.pi/360*ds.isel(flight=iflight)["OSD.roll"]
roll  = roll.dropna(dim="tfs").interp_like(tfs_trisonica).rolling(tfs=window_size).mean()
# rotation around BRS z-axis (in yaw direction)
zeros = np.zeros(yaw.shape)
ones  = np.ones(yaw.shape)
Rz = np.array([
  [ np.cos(yaw), np.sin(yaw),  zeros],
  [-np.sin(yaw), np.cos(yaw),  zeros],
  [      zeros,       zeros,    ones],
])
# rotation around BRS x-axis (in pitch direction)
Ry = np.array([
  [np.cos(pitch),  zeros, -np.sin(pitch)],
  [        zeros,   ones,         zeros],
  [np.sin(pitch), zeros,  np.cos(pitch)],
])
# rotation around BRS y-axis (in roll direction)
Rx = np.array([
  [ones,         zeros,         zeros],
  [zeros,  np.cos(roll), np.sin(roll)],
  [zeros, -np.sin(roll), np.cos(roll)],
])

# sensed wind direction measured from true North
v_vec_brs = np.array([ds.isel(flight=iflight)[k].dropna(dim="tfs").values for k in ["U", "V", "W"]])

# rotate back to GRS
v_rot_yaw  = np.einsum("ijk, jk -> ik", Rz, v_vec_brs)
v_rot_roll = np.einsum("ijk, jk -> ik", Ry, v_rot_yaw)
v_vec_grs  = np.einsum("ijk, jk -> ik", Rx, v_rot_roll)
v_vec_grs  += np.array([sign*ds.isel(flight=iflight)["OSD.%sSpeed [m_s]"%k].dropna(dim="tfs").interp_like(tfs_trisonica).values for sign, k in zip([1, 1, -1], ["y", "x", "z"])]) 

wind_dir_sensed_2d = (
  np.arctan2(
    v_vec_brs[0], 
    v_vec_brs[1],
  ) + 2*np.pi
)%(2*np.pi)

wind_dir_corr_2d = (
  np.arctan2(
    v_vec_grs[0],
    v_vec_grs[1],
  ) + 2*np.pi
)%(2*np.pi)


# plot comparison
fig, axs = plt.subplots(1,2)
yaw.plot(marker=".", label="flight-direction", ax=axs[0])
fig.suptitle("Start flight : %s"%ds.isel(flight=iflight)["datetime"].dropna(dim="tfs").values[0])
axs[0].plot(
  tfs_trisonica, 
  wind_dir_sensed_2d,
  label = "$\\tan^{-1}(U/V)$",
)
axs[0].plot(
  tfs_trisonica, 
  wind_dir_corr_2d,
  label = "$[R_z R_y R_x v]\\mathrm{mod} 2\\pi, v \\in \\mathbb{R}^3$",
)
scatpos = axs[1].scatter(
  ds.isel(flight=iflight)["UTM.easting"].dropna(dim="tfs"),
  ds.isel(flight=iflight)["UTM.northing"].dropna(dim="tfs"),
  c = ds.isel(flight=iflight)["datetime"].dropna(dim="tfs").tfs,
)
plt.colorbar(scatpos, ax=axs[1], label="Time from start")
[ax.legend() for ax in axs]
plt.show()
