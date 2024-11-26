# All functions related to the Bayesian inversion
"""
The problem to be solved is

  Given concentration measurements y = f(phi) + epsilon find phi,

where phi is the surface flux of methane.

We solve this by using the following Bayesian estimation

  p(theta | y) = p(y | theta) p(theta)
"""
import numpy as np, pandas as pd, xarray as xr
from matplotlib import pyplot as plt
import matplotlib
def inverse_transformation_resampling(
  x : np.array, 
  w : np.array,
  m : int = 0,
):
  """
  Following Alg 11.4 (Inverse transform sampling for resampling) 
  given in Bayesian filtering and Smoothing 2nd edition
  """
  N = len(w)
  assert len(x) == N
  s = w[0]
  uordered = np.random.uniform(0,1,N)
  uordered.sort()
  indices = np.ones(N)*np.nan
  for n in range(N):
    while s < uordered[n]:
      m += 1
      s += w[m]
    indices[n] = m
  # reset weights to 1/N
  w = np.ones(w.shape)/N
  return indices.astype(int), w

def neffective_particles(w):
  sum_w2 = np.sum(w**2)
  return 1 / sum_w2

def particle_filter(
  bleft      : float,
  bright     : float,
  noise_meas : float,
  prior    = np.random.uniform,
  proposal = np.random.normal,
  propmean : float = 0.,
  propstd  : float = 10.,
  nparticles : int = 1000,
  steps      : int = 100,
  rsteps     : int = 10,
):
  xtemp = prior(bleft,bright,nparticles)
  wtemp = np.ones(nparticles)/nparticles
  for i in range(steps):
    # 1. Draw samples from the importance distribution
    xtemp = proposal( propmean, propstd, nparticles )
    # 2. Calculate the new weights
    # - prior(x) = 1/N, as prior = Uniform
    px = 1 / nparticles
    # - p(y | x)
    py_x = gaussian_pdf(xtemp, np.mean(xtemp), noise_meas )
    # - pi( x | y)
    pix_y = gaussian_pdf(xtemp, propmean, propstd)
    wtemp = py_x * px / pix_y
    # 3. Normalize weights
    wtemp = wtemp / np.sum(wtemp)

    # Resampling every k'th step
    if i%rsteps == 0:
      indices, wtemp = inverse_transformation_resampling(xtemp, wtemp)
      xtemp = xtemp[indices]
    print("Sample step", i+1)
    fig = plot_gaussian_test(0,1,xtemp)
    fig.show()
    breakpoint()
  return xtemp, wtemp

def gaussian_pdf(x, mean, std):
  return (1 / (2*np.pi *std*2) ) * np.exp(-(x - mean)**2/ (2 * std**2) )

def plot_gaussian_test(
  mean    : float,
  std     : float,
  samples : np.array, 
  bins    : int = 25
) -> matplotlib.figure.Figure:
  domain_equidist = np.linspace(2*samples.min(), 2*samples.max(), len(samples) )
  pdf = gaussian_pdf(domain_equidist, mean, std)
  fig, ax = plt.subplots(1,1)
  ax.hist(samples, label="Samples", bins=bins,density=True)
  ax.plot(domain_equidist, pdf, label="True PDF")
  fig.legend()
  fig.tight_layout()
  return fig

def test_gaussian(
  mean = 0,
  std  = 1,
  nparticles = 1000,
):
  true_domain = np.random.normal(mean, std, nparticles)
  measurements = gaussian_pdf(
    x    = true_domain,
    mean = mean,
    std  = std,
  )
  fig = plot_gaussian_test(mean, std, true_domain)
  ax = fig.get_axes()[0]
  
  # Exectue particle filter
  west, xest = particle_filter(
    bleft      = -1.,
    bright     = 1.,
    noise_meas = 0.1,
    prior      = np.random.uniform,
    proposal   = np.random.normal,
    propmean   = 0.,
    propstd    = 1.,
    nparticles = 1000,
    steps      = 100,
  )
  postfig = plot_gaussian_test(mean, std, xest)
  postfig.show()
  breakpoint()
  
if __name__ == "__main__":
  test_gaussian(mean = 1, std = 0.5)
