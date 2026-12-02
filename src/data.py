# data is boundary conditions, and how to define x and t
# use this to set boundary conditions, input dimensions

# at production level code, we give user the BC, but for training, we set our own BC

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from scipy.stats import qmc
from constants import L, K

def load_solver_csv(csv_path):
  # for later, not now

def generate_points(domain_bounds, n_points, seed=0):
  l_bounds = [pair[0] for pair in domain_bounds]
  u_bounds = [pair[1] for pair in domain_bounds]

  LHS_sampler = qmc.LatinHypercube(d=len(domain_bounds), seed=seed)
  array_to_scale = LHS_sampler.random(n=n_points)
  scaled_array = qmc.scale(array_to_scale, l_bounds, u_bounds)
  return jnp.asarray(scaled_array)

# the generate points function is for colloc, ic, and bc.
# for colloc, generate_collocation_points([[0, L], [0, T]], 2000, seed=0)
# for ic,     same thing but no T, 200, seed is 1
# for bc,     same thing but no L, 200, seed is 2

def initial_conditions(x):
  u0 = jnp.zeros_like(x)
  B_init = jnp.zeros_like(x)
  return u0, B_init

def boundary_conditions(t):
  u_bc = jnp.zeros_like(t)
  B_bc = jnp.zeros_like(t)
  return u_bc, B_bc



