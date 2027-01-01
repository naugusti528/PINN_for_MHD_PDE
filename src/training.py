from architecture import PINN_Architecture
import jax
import equinox as eqx
import jax.numpy as jnp
from data import generate_coronal_loop_points
import optax
from loss import total_loss
from visualization import visualize_loss, plot_pinn_results, animate_pinn_simulation


# this is what a training loop in JAX looks like
'''
for step in range(num_steps):
    grads = jax.grad(loss_fn)(params, x, y)
    params = jax.tree.map(lambda p, g: p - lr*g, params, grads)
'''

# dedicated to training the PINN
# create instance of model, pass vector (input) to instance, observe output, construct loss
# call loss: pass input values to loss, collect output (call function, we give inputs, it gives outputs)
# backpropagation: when implementing architecture, how update weights? grad
# start with random weights, backprop adjusts to actual values
# optimized model --> PINN should act like a solver (first use inputs and BC's)
# validation mechanism - how much it captures physics (or what we need to add); validate for points we don't see
# afterwards plot results with matplotlib
# output is u(x,t) and B(x,t), input 1000x1 vectors for x and t individually

# load model, ask for input/output (accepted shapes)

# we should be able to print summary of model or whole network
# tensorflow - model summary function
# extend training loop, get data; more importantly first solidify boundary/initial conditions

# create instance of architecture, pass random input, run for some iterations, take output from network. 2x1000x1000



def train_model(model, learning_rate, epochs, samples):
    optimizer = optax.adam(learning_rate=learning_rate)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def make_step(model, opt_state, samples):
        (loss_val, parts), grads = eqx.filter_value_and_grad(total_loss, has_aux=True)(
            model, samples[0], samples[1], samples[2])
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss_val, parts

    loss_history = []
    for epoch in range(epochs):
        model, opt_state, loss, (l_pde, l_ic, l_bc) = make_step(model, opt_state, samples)
        loss_history.append(float(loss))
        if epoch % 100 == 0:
            print(f"Epoch {epoch} | total {loss:.3e} | pde {l_pde:.3e} | ic {l_ic:.3e} | bc {l_bc:.3e}")

    return model, loss_history


key = jax.random.key(0)
model = PINN_Architecture(key)
samples = generate_coronal_loop_points(n_colloc=2000, n_ic=200, n_bc=200)

learning_rate = 1e-4
epochs = 5000
trained_model, loss_history = train_model(model, learning_rate, epochs, samples)
animate_pinn_simulation(trained_model)

'''
eqx.tree_pprint(model)
print('collocation points:', samples[0])
print('initial points & values:', samples[1])
print('boundary points & values:', samples[2])
train_model(model, learning_rate=1e-2)
visualize_loss(loss_history)
plot_pinn_results(trained_model)
'''
