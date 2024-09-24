import xarray as xr
import os

# define the root and relevant local directories
ROOT = "/home/johanfag/"
local = "Projects/lagoon-pingo-analysis"
PATH = os.path.join(ROOT, local)

# open the flight record dataset
fn_flighrecords = "flight_records/svalbard_flightrecords.nc"
ds_flighrecords = xr.open_dataset(os.path.join(PATH, fn_flighrecords) )


breakpoint()
