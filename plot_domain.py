import xarray as xr
import config_plot
from matplotlib import pyplot as plt
import os

# open merged dataset 
ds = xr.open_dataset(os.path.join(config_plot.DATAPATH, "svalbard_merged.nc") )
# flight to get reference from
ds_case = ds.isel(flight=9)
x = ds_case["UTM.easting"]
xref = x.min().astype(float)
y = ds_case["UTM.northing"]
yref = y.min().astype(float)

# plot domain with key coloured
fig, ax = plt.subplots(1,1,figsize=(5,5))
zarr = xr.open_dataset(os.path.join(config_plot.DATAPATH, config_plot.fn_thermal))
zarr = zarr.update({k : zarr[k] - ref for k, ref in zip(["X", "Y"], [xref, yref])}  )
key = "thermal_zarr_test"
zarr[key][::10,::10].plot(
  ax=ax, cmap="hot",
  vmin = zarr[key].min(),
  vmax = zarr[key].max(),
)
ax.set_ylabel("y [m]")
ax.set_xlabel("x [m]")
ax.set_xlim(-10, (x-xref).max())
ax.set_ylim(-10, (y-yref).max())
fig.axes[1].set_ylabel("Temperature $C^\\circ$")
plt.show()
breakpoint()
fig.savefig(
  os.path.join(
    config_plot.PLOTPATH, 
    "domain", 
    "thermal_image_centered_at_x{xref}_y{yref}.png".format(
      xref=int(xref.values), 
      yref=int(yref.values) 
   ) 
 )
)
