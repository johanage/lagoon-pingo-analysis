import os, sys, numpy as np
from matplotlib import pyplot as plt
import pandas as pd
from matplotlib import animation

# setup paths and filenames
ROOT = "/home/johanfag"
PATH = "Projects/gasfinder"
fn   = "gasfinder2_log_010924_flight1.csv"
assert fn.split(".")[-1] == "csv"

filepath = os.path.join(ROOT, PATH, fn)

headers_log = [
  "Dheader", 
  "gas_concentration", 
  "confidence_factor_R2", 
  "distance",
  "light_level", 
  "date_time", 
  "ser_nr", 
  "status_code", 
  "check_sum"
]

header_types = [
  str,
  float,
  float,
  float,
  float,
  str,# pd.Timestamp,
  str,
  str,
]


dtype_dict = {x : y for (x, y) in zip(headers_log, header_types)}

header_dimensions = [
  "ppmm",
  None,
  "m",
  None,
  "YYYY/MM/DD HH:MM:SS",
  None,
  None,
  None
]


header_descriptions = [
  "Header designating the type of data",
  "In ppmm (parts per million meter)",
  "Between 0 and 99",
  "User-set distance to retro in meters",
  "returning light level",
  "current date and time",
  "identification number of the system",
  "code giving system operating status",
  "checks the data stream for erros",
]

headers_range = [
  None,
  [0,99999999],
  [0,99],
  [1, 9999],
  [1000,16384],
  None,
  None,
  ["1", "FFFF"],
  ["0", "FF"],
]

# make fig
import matplotlib as mpl
plotparams = {
  "lines.markersize" : 1,
  "lines.linewidth"  : 2,
}
for k, v in plotparams.items():
  mpl.rcParams[k] = v
fig, (ax1, ax2,) = plt.subplots(2,1, figsize=(10,5), sharex=True)

def animate(i):
    [ax.clear() for ax in (ax1, ax2)]
    ax1.set_ylabel("Concentration gas [ppmm]")
    ax2.set_ylabel("Light level [-]")
    log = pd.read_csv(
      filepath, 
      names = headers_log, 
      #dtype = dtype_dict, # better to set type manually afterwards as pd has functoins that handles errors on types
      on_bad_lines="skip", 
      skiprows=1
    )
    for k,v in dtype_dict.items():
        if v is float:
            log[k] = pd.to_numeric(log[k], errors="coerce")
        else:
            log[k].astype(v)
    #breakpoint()
    nobug_mask = (log["Dheader"].astype(str) == "$GFDTA") # the buggy lines with Dheader $GFDBG gets filtered out already in the read_csv function
    log.loc[nobug_mask, "date_time"] = pd.to_datetime(log.loc[nobug_mask, "date_time"])
    T = 3600
    c_gas_timeframe = log[nobug_mask].set_index("date_time")["gas_concentration"][-T:]
    r2_timeframe = log[nobug_mask].set_index("date_time")["confidence_factor_R2"][-T:]
    ll_timeframe = log[nobug_mask].set_index("date_time")["light_level"][-T:]
    #ll_range_mask = (ll_timeframe >= 4000) & (ll_timeframe <= 8000) # optimal range
    ll_range_mask = (ll_timeframe >= 2000) & (ll_timeframe <= 12000)
    ll_counter = ll_range_mask.sum()
    fig.suptitle("Gasfinder2.0 w/ retro on DJI M300 LL-counter: %i"%ll_counter)
    ax2.scatter(
      ll_timeframe.keys()[ll_range_mask], 
      ll_timeframe[ll_range_mask],
    )
    [ax2.axhline(
      xmin=0,#log_nobug["date_time"][0], 
      xmax=1,#log_nobug["date_time"][len(log_nobug)-1], 
      y=x, 
      ls="dashed", label=label, color=c) for x, label, c in zip(
        [3000, 11000], 
        ["Pref. min", "Pref. max"],
        ["grey", "black"]
      ) 
    ] # from master thesis KIT
    ax1.scatter(
      c_gas_timeframe.keys()[ll_range_mask], 
      c_gas_timeframe[ll_range_mask],
    )
    # Note: R^2 = 1 - SS_res / SS_tot, so 1 - R^2 = SS_res / SS_tot
    # - SS_res : residual sum of squares
    # - SS_tot : total sum of squares (prop to variance of data) sum_i^T (measurement_i - mean_measurement)^2
    ax1.errorbar(
      x     = r2_timeframe.keys()[ll_range_mask],
      y     = c_gas_timeframe[ll_range_mask],
      yerr  = (1 - r2_timeframe[ll_range_mask]/100) * c_gas_timeframe[ll_range_mask],
      ls    = "",
      label = "confidence R2 concentration",
    )
    #( # idea here was to see if the concentration varied with the light level which would indicate that the concentration measurement is calculated wrongly in the gasfinder
    #  c_gas_timeframe[ll_range_mask] / (ll_timeframe[ll_range_mask] / 11000)  
    #).plot(ax=ax1, label="Weighted conc. [ppmm/-]")
    [ax.tick_params(axis="x", labelrotation=45) for ax in (ax1, ax2)]
    [ax.legend() for ax in (ax1, ax2)]

def Main():
    ani = animation.FuncAnimation(fig, animate, interval=1000, cache_frame_data=False)
    plt.show()
    print("done")

Main()
