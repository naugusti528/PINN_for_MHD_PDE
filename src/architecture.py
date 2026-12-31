import jax
import equinox as eqx

def PINN_Architecture(PRNG_key, input_dim=2, output_dim=2):
    # input dim, output dim = (x,t), (B,u)
    model = eqx.nn.MLP(in_size=input_dim, out_size=output_dim, width_size=128, depth=4,
        activation=jax.nn.tanh, final_activation=jax.nn.tanh, key=PRNG_key)

    return model
