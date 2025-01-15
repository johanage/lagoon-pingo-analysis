import numpy as np
from matplotlib import pyplot as plt
from timeseries_tools import correct_windspeed

# Generate synthetic examples

# 1: stationary wind from west
wind = np.array([2, 0, 0])
utrue = wind[0]
unoisy = utrue + np.random.randn(100)
vtrue = wind[1]
vnoisy = vtrue + np.random.randn(100)

# Anemometer N points SE
yaw = 2.5
pitch = 0.2
roll = 0.1

# Define ones and zeros to be used as elements in the rotation matrices
ones  = 1
zeros = 0
# ---------- Define rotation matrices for forward rotation ------------
# rotation around z-axis (in yaw direction)
fRz = np.array([
  [ np.cos(yaw), -np.sin(yaw), zeros],
  [ np.sin(yaw), np.cos(yaw),  zeros],
  [      zeros,       zeros,   ones],
])
# rotation around x-axis (in pitch direction)
fRy = np.array([
  [np.cos(pitch),  zeros, np.sin(pitch)],
  [        zeros,   ones,         zeros],
  [-np.sin(pitch), zeros, np.cos(pitch)],
])
# rotation around y-axis (in roll direction)
fRx = np.array([
  [ones,         zeros,         zeros],
  [zeros,  np.cos(roll),  -np.sin(roll)],
  [zeros,  np.sin(roll),  np.cos(roll)],
])
rot1 = np.einsum("ij,j -> i", fRx, wind) 
rot2 = np.einsum("ij,j -> i", fRy, rot1) 
wind_brs = np.einsum("ij,j -> i", fRz, rot2) 

# rotation around z-axis (in yaw direction)
Rz = np.array([
  [ np.cos(yaw), np.sin(yaw),  zeros],
  [-np.sin(yaw), np.cos(yaw),  zeros],
  [      zeros,       zeros,    ones],
])
# rotation around x-axis (in pitch direction)
Ry = np.array([
  [np.cos(pitch),  zeros, -np.sin(pitch)],
  [        zeros,   ones,         zeros],
  [np.sin(pitch), zeros,  np.cos(pitch)],
])
# rotation around y-axis (in roll direction)
Rx = np.array([
  [ones,         zeros,         zeros],
  [zeros,  np.cos(roll), np.sin(roll)],
  [zeros, -np.sin(roll), np.cos(roll)],
])

irot1 = np.einsum("ij,j -> i", Rz, wind_brs)
irot2 = np.einsum("ij,j -> i", Ry, irot1)
wind_invrot = np.einsum("ij,j -> i", Rx, irot2)
breakpoint()
