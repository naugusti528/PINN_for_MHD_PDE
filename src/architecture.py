import jax
import jax.numpy as jnp
import equinox as eqx
from constants import L, T_MAX

class PINN(eqx.Module):
    mlp: eqx.nn.MLP
    scale: jax.Array
    def __init__(self, key, input_dim=2, output_dim=2):
        self.mlp = eqx.nn.MLP(in_size=input_dim, out_size=output_dim, width_size=128, depth=4,
                              activation=jax.nn.tanh, final_activation=jax.nn.tanh, key=key)
        self.scale = jnp.array([L, T_MAX])

    def __call__(self, xt):
        return self.mlp(xt / jax.lax.stop_gradient(self.scale))

def PINN_Architecture(PRNG_key, input_dim=2, output_dim=2):
    return PINN(PRNG_key, input_dim, output_dim)
