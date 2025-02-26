# Include all forward models
import numpy as np

def ADE_3D_homowind3D_homodiff3D_finite_lifetime_multipleDiracSources(
  pos               : np.array,
  rates             : np.array,
  source_loc        : np.array,
  particle_lifetime : float,
  coeff_diffusion   : float,
  windspeed         : np.array,
) -> np.array:
  """
  Extension of model from Vergassola et al. 2007 Infotaxis paper.
  
  Based on the stationary advection-diffusion equation (ADE)

    0 = D d^2u(x)/dx - v_a \dot u(x) - u(x)/tau + sum_i rate_i * dirac(x - x_{s_i})
  
  where \dot is the dot product, * is the symbol used for multiplication and
  - x in R^3 is the spatial coordinate
  - t in R_>=0 is the temporal coordinate
  - u in R is the scalar field (in this case the concentration with [conc.] = 1/m^3 in 3D)
  - D in R is the diffusion coefficient, [D] = m^2/s - NOTE that the diffusion coeff. not only represents the moleculare diffusion but also diffusion due to turbulence
  - v_a in R^3 is the advection velocity in 3D, [v_a] = m/s
  - tau in R is the lifetime of a particle at (x)
  - rate in R^N is the source rates at source locations x_{s_i} in R^3 (for i'th source)
  - dirac is the dirac delta function

  Inputs:
   - pos is the position at which we want to evaluate the concentration, shape = (3, Npos) where Npos is the number of positions we want to evaluate the concentration
   - rates are the source rates = (N_s) where N_s is the number of sources
   - particle_lifetime is the lifetime of particles at (x,t)
   - coeff_diffusion is the diffusion coefficient
   - windspeed is the windspeed in 3D, shape windspeed = (3)
   - source_loc is the source locations, shape source_loc = (3,N_s) where N_s is the number of sources and location in R^3

  Out:
   - concentration in R at pos (scalar value) 
  """
  # check that source parameters have same length
  assert source_loc.shape[-1] == rates.shape[-1]
 
  # common variables
  shape = (3, pos.shape[-1], source_loc.shape[-1],)
  nanmat = np.ones(shape)*np.nan
  
  # Fill the source locations correctly
  sltemp = nanmat.copy()
  for i in range(nanmat.shape[1]): sltemp[:,i] = source_loc
  source_loc = sltemp; del sltemp

  # Fill the measurement positions correctly
  postemp = nanmat.copy()
  for i in range(nanmat.shape[-1]): postemp[:,:,i] = pos
  pos = postemp; del postemp
  # compute the l2norm of r-r0
  l2pos_sourceloc = np.linalg.norm(pos - source_loc,axis=0, ord=2)

  # First term
  #term1 = rates / ( 4 * np.pi * coeff_diffusion * l2pos_sourceloc )
  logterm1 = np.log(rates) - np.log( 4 * np.pi * coeff_diffusion * l2pos_sourceloc) 
  
  # Driftterm
  # NOTE the shapes must be pos = (3, Npos), souce_loc = (3, Ns) and windspeed = (3)
  # e^(- (r - r0) dot V  )
  rVdotprod = np.einsum("ijk,i->jk", pos - source_loc, windspeed )
  #term2 = np.exp( rVdotprod/ 2 / coeff_diffusion )
  logterm2 = rVdotprod/ 2 / coeff_diffusion 

  # compute lambda the characteristic transport distance
  V = np.linalg.norm(windspeed, ord=2)
  difflength = coeff_diffusion * particle_lifetime
  diff_vs_drift = V**2 * particle_lifetime / 4 / coeff_diffusion
  charlength = np.sqrt( difflength / (1 + diff_vs_drift) )
  
  # Exponential from source term (diffusion)
  #term3 = np.exp( - l2pos_sourceloc / charlength)
  logterm3 = - l2pos_sourceloc / charlength
  
  # multiply to get concentration
  #conc_sources = term1 * term2 * term3 
  conc_sources = np.exp( logterm1 + logterm2 + logterm3) 
  concentration = conc_sources.sum(axis=-1)
  return concentration


def vergassola_vy_single_source(
  pos               : np.array,
  rate              : float,
  source_loc        : np.array,
  particle_lifetime : float,
  coeff_diffusion   : float,
  windspeed         : float,
) -> float:
  """
  Model from Vergassola et al. 2007 Infotaxis paper.
  
  Based on the stationary advection-diffusion equation (ADE)

    0 = D d^2u(x)/dx - v_y u(x) - u(x)/tau + rate * dirac(x - x_s)
  
  where \dot is the dot product, * is the symbol used for multiplication and
  - x in R^3 is the spatial coordinate
  - t in R_>=0 is the temporal coordinate
  - u in R is the scalar field (in this case the concentration with [conc.] = 1/m^3 in 3D)
  - D in R is the diffusion coefficient, [D] = m^2/s - NOTE that the diffusion coeff. not only represents the moleculare diffusion but also diffusion due to turbulence
  - v_y in R is the advection velocity along y-axis (North-South), [v_y] = m/s
  - tau in R is the lifetime of a particle at (x)
  - rate in R is the source rate at source location x_s in R^3 
  - dirac is the dirac delta function

  Inputs:
   - pos is the position at which we want to evaluate the concentration, shape = (3, Npos) where Npos is the number of positions we want to evaluate the concentration
   - rates are the source rates = (N_s) where N_s is the number of sources
   - particle_lifetime is the lifetime of particles at (x,t)
   - coeff_diffusion is the diffusion coefficient
   - windspeed is the windspeed in 3D, shape windspeed = (3)
   - source_loc in R^3 is the source locations, shape source_loc = (3) 

  Out:
   - concentration at pos in R (scalar value) 
  """
  # check that source parameters have same length
  assert source_loc.shape[-1] == rates.shape[-1]

  # common variavles
  shape = (3, pos.shape[-1], source_loc.shape[-1],)
  source_loc = np.repeat(source_loc, pos.shape[-1], axis=-1).reshape(shape)
  pos = np.repeat(pos, source_loc.shape[-1], axis=-1).reshape(shape)
  l2pos_sourceloc = np.linalg.norm(pos - source_loc,axis=0, ord=2)

  # First term
  term1 = rates / ( 4 * np.pi * coeff_diffusion * l2pos_sourceloc )

  # Driftterm
  # NOTE the shapes must be pos = (3, Npos), souce_loc = (3, Ns) and windspeed = (3)
  term2 = np.exp( -(pos[1] - source_loc[1], windspeed ) / 2 / coeff_diffusion )

  # compute lambda the characteristic transport distance
  difflength = coeff_diffusion * particle_lifetime
  diff_vs_drift = windspeed**2 * particle_lifetime / 4 / coeff_diffusion
  charlength = np.sqrt( difflength / (1 + diff_vs_drift) )

  # Exponential from source term (diffusion)
  term3 = np.exp( - l2pos_sourceloc / charlength)

  # multiply to get concentration
  concentration = (term1 * term2 * term3).sum(axis=-1)
  return concentration

