import pandas as pd
import os

# define the root and relevant local directories
ROOT = "/home/johanfag/"
local = "Projects/lagoon-pingo-analysis"
PATH = os.path.join(ROOT, local)
DATAPATH = os.path.join(PATH, "data")
# --------------- Split the Trisonica dataset -------------------------
# -> start with plotting all : in total 11 flights from raw log
# --> one flight each time the trisonica was turned on and off
itris_flights      = [0, 2, 2, 3, 3,  6,  6,  7,  7,  8,  8,  9,  9]
idrone_trisflights = [1, 4, 5, 6, 7, 11, 12, 13, 14, 19, 20, 21, 22]
# Explanation:
# 0: 2x flights 26.08.24
# 2: 2x flights 28.08.24, 1st half, should be drone flights 4, 5
# 3: 2x flights 28.08.24, 2nd half, should be drone flights 6, 7
# 6: 2x flights 30.08.24, 1st half, should be drone flights 11,12
# 7: 2x flights 30.08.24, 2nd half, should be drone flights 13,14
# 8: 2x flights 01.09.24, 1st half, should be drone flights 19,20
# 9: 2x flights 01.09.24, 2nd half, should be drone flights 21,22
itris_noflight = [1,4,5,10]
# -> logs between 2-10 min : might be useful for more temporal information
trisonica_split_datetimes = [pd.to_datetime(x, dayfirst=True) for x in (
  # give start and end times in datetime format for each split
  "28.08.24 15:53:30.00", "28.08.24 16:12:00.00", # 1
  "28.08.24 16:13:00.00", "28.08.24 16:32:10.00", # 2
  "28.08.24 16:38:30.00", "28.08.24 17:02:30.00", # 3
  "28.08.24 17:04:00.00", "28.08.24 17:22:50.00", # 4
  # 30.08.24
  "30.08.24 14:18:30.00", "30.08.24 14:39:10.00", # 5
  "30.08.24 14:41:05.00", "30.08.24 15:06:30.00", # 6
  "30.08.24 15:12:00.00", "30.08.24 15:38:00.00", # 7
  "30.08.24 15:40:00.00", "30.08.24 16:05:00.00", # 8
  # 01.09.24
  "01.09.24 12:35:00.00", "01.09.24 12:57:00.00", # 9
  "01.09.24 12:58:00.00", "01.09.24 13:22:10.00", # 10
  "01.09.24 13:23:00.00", "01.09.24 13:45:00.00", # 11
  "01.09.24 13:46:30.00", "01.09.24 14:16:00.00", # 12
)]

