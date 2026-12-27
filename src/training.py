from architecture import PINN_Architecture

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

'''
def train_model(model):
    


def __main__():
    #something
'''
