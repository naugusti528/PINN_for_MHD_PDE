# this is where the loss function(s)/mechanisms will go
# (line 58 in equinox jax link is the pde loss)
# for now 1D assuming isothermal, incompressible, and momentum conservation
import jax
import jax.numpy as jnp
from constants import B0, ETA, NU, L

def B_fn(model, x, t):
 x_t_stacked = jnp.stack([x,t])
 output = model(x_t_stacked)
 return output[0]

def u_fn(model, x, t):
 x_t_stacked = jnp.stack([x,t])
 output = model(x_t_stacked)
 return output[1]

# ---- derivatives of the network ----
u_t = jax.grad(u_fn, argnums=2)
u_x = jax.grad(u_fn, argnums=1)
u_xx = jax.grad(u_x, argnums=1)
 
B_t = jax.grad(B_fn, argnums=2)
B_x = jax.grad(B_fn, argnums=1)
B_xx = jax.grad(B_x, argnums=1)

def pde_residual(model, x, t):
 r_u = u_t(model, x, t) - B0 * B_x(model, x, t) - NU * u_xx(model, x, t)
 r_B = B_t(model, x, t) - B0 * u_x(model, x, t) - ETA * B_xx(model, x, t)
 return r_u, r_B

def total_loss(model, n_colloc, ic, bc, weights=(1.0,1.0,1.0)):
 r_u, r_B = jax.vmap(pde_residual, in_axes=(None, 0, 0))(model, n_colloc[:,0], n_colloc[:,1])
 loss_pde = jnp.mean(r_u**2) + jnp.mean(r_B**2)

 ic_preds = jax.vmap(model)(ic[0]) # ic pts is samples[1][0] [1][1]
 loss_ic = jnp.mean((ic_preds - ic[1])**2)

 bc_preds = jax.vmap(model)(bc[0])
 loss_bc = jnp.mean((bc_preds - bc[1])**2)

 w_pde, w_ic, w_bc = weights
 total = w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc
 return total, (loss_pde, loss_ic, loss_bc)
