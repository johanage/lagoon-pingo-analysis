import xarray as xr
import config_plot
from matplotlib import pyplot as plt
import os

fig, ax = plt.subplots(1,1,figsize=(5,5))
zarr = xr.open_dataset(os.path.join(config_plot.PATH_altumpt, config_plot.fn_thermal))
zarr = zarr.update({k : zarr[k] - zarr[k].min() for k in ("X", "Y")}  )
zarr["thermal_zarr_test"][::5,::5].plot(
  ax=ax, cmap="hot",
  vmin = zarr["thermal_zarr_test"].min(),
  vmax = zarr["thermal_zarr_test"].max(),
)
ax.set_ylabel("y [m]")
ax.set_xlabel("x [m]")
fig.axes[1].set_ylabel("Temperature $C^\\circ$")
plt.show()

