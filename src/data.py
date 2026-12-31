# data is boundary conditions, and how to define x and t
# use this to set boundary conditions, input dimensions

# at production level code, we give user the BC, but for training, we set our own BC

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from scipy.stats import qmc
from constants import L, T_MAX, A, OMEGA

def generate_points(n_colloc, n_ic, n_bc, seed=0):
  L = 500.0
  x_min = 0.0
  t_min, t_max = 0.0, 3.0

  l_bounds = jnp.array([x_min, t_min])
  u_bounds = jnp.array([L, t_max])

  key = jax.random.PRNGKey(seed)
  k_colloc, k_ic, k_bc_left, k_bc_right = jax.random.split(key, 4)

  colloc_pts = jax.random.uniform(
      k_colloc,
      shape=(n_colloc, 2),
      minval=l_bounds,
      maxval=u_bounds
  )

  x_ic = jax.random.uniform(k_ic, shape=(n_ic, 1), minval=x_min, maxval=L)
  t_ic = jnp.full((n_ic, 1), t_min)
  ic_pts = jnp.hstack([x_ic, t_ic])

  u_y_ic = jnp.sin(jnp.pi * x_ic / L)
  B_y_ic = jnp.zeros_like(x_ic)
  ic_vals = jnp.hstack([B_y_ic, u_y_ic])  # shape (n_ic, 2) -> [B_y, u_y]

  t_bc_left = jax.random.uniform(k_bc_left, shape=(n_bc, 1), minval=t_min, maxval=t_max)
  bc_left_pts = jnp.hstack([jnp.full((n_bc, 1), x_min), t_bc_left])
  t_bc_right = jax.random.uniform(k_bc_right, shape=(n_bc, 1), minval=t_min, maxval=t_max)
  bc_right_pts = jnp.hstack([jnp.full((n_bc, 1), L), t_bc_right])

  bc_pts = jnp.vstack([bc_left_pts, bc_right_pts])
  bc_vals = jnp.zeros_like(bc_pts)

  return colloc_pts, (ic_pts, ic_vals), (bc_pts, bc_vals)

# the generate points function is for colloc, ic, and bc.
# for colloc, generate_collocation_points([[0, L], [0, T]], 2000, seed=0)
# for ic,     same thing but no T, 200, seed is 1
# for bc,     same thing but no L, 200, seed is 2

def generate_coronal_loop_points(n_colloc,n_ic,n_bc,L=500.0,t_max=3.0,
    A=A,            # Driving amplitude from solar granules
    omega=OMEGA,    # Driving frequency (1 full oscillation per second)
    seed=0
):
    
    x_min = 0.0
    t_min = 0.0
    key = jax.random.PRNGKey(seed)
    k_colloc, k_ic, k_bc_left, k_bc_right = jax.random.split(key, 4)
    colloc_pts = jax.random.uniform(
        k_colloc,
        shape=(n_colloc, 2),
        minval=jnp.array([x_min, t_min]),
        maxval=jnp.array([L, t_max])
    )

    x_ic = jax.random.uniform(k_ic, shape=(n_ic, 1), minval=x_min, maxval=L)
    t_ic = jnp.full((n_ic, 1), t_min)
    ic_pts = jnp.hstack([x_ic, t_ic])
    ic_vals = jnp.zeros((n_ic, 2))  # Column 0: B=0, Column 1: u=0

    t_bc_left = jax.random.uniform(k_bc_left, shape=(n_bc, 1), minval=t_min, maxval=t_max)
    bc_left_pts = jnp.hstack([jnp.full((n_bc, 1), x_min), t_bc_left])
  
    B_left_vals = jnp.zeros_like(t_bc_left)
    u_left_vals = A * jnp.sin(omega * t_bc_left)
    bc_left_vals = jnp.hstack([B_left_vals, u_left_vals])  # [B, u]

    t_bc_right = jax.random.uniform(k_bc_right, shape=(n_bc, 1), minval=t_min, maxval=t_max)
    bc_right_pts = jnp.hstack([jnp.full((n_bc, 1), L), t_bc_right])
    bc_right_vals = jnp.zeros((n_bc, 2))  # [B, u]

    bc_pts = jnp.vstack([bc_left_pts, bc_right_pts])
    bc_vals = jnp.vstack([bc_left_vals, bc_right_vals])

    return colloc_pts, (ic_pts, ic_vals), (bc_pts, bc_vals)


