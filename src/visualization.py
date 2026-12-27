# visualization of 1000 epochs loss vals
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import numpy as np

def visualize_loss(loss_history):
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history, label="Total Loss", color="royalblue", linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("PINN Training Loss History")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_pinn_results(trained_model, L=500.0, t_max=3.0, nx=200, nt=100):
    x = jnp.linspace(0.0, L, nx)
    t = jnp.linspace(0.0, t_max, nt)
    X, T = jnp.meshgrid(x, t, indexing="ij")

    # Flatten grid to (nx * nt, 2) to pass through the model
    xt_grid = jnp.stack([X.ravel(), T.ravel()], axis=-1)

    preds = jax.vmap(trained_model)(xt_grid)
    B_pred = np.array(preds[:, 0].reshape(nx, nt))
    u_pred = np.array(preds[:, 1].reshape(nx, nt))
    X_np, T_np = np.array(X), np.array(T)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # --- Top-Left: 2D Heatmap of Velocity u(x, t) ---
    c1 = axes[0, 0].pcolormesh(T_np, X_np, u_pred, shading="auto", cmap="RdBu_r")
    fig.colorbar(c1, ax=axes[0, 0], label="u(x, t)")
    axes[0, 0].set_title("Velocity Field u(x, t)")
    axes[0, 0].set_xlabel("Time (t)")
    axes[0, 0].set_ylabel("Space (x)")

    # --- Top-Right: 2D Heatmap of Magnetic Field B(x, t) ---
    c2 = axes[0, 1].pcolormesh(T_np, X_np, B_pred, shading="auto", cmap="PuOr_r")
    fig.colorbar(c2, ax=axes[0, 1], label="B(x, t)")
    axes[0, 1].set_title("Magnetic Field B(x, t)")
    axes[0, 1].set_xlabel("Time (t)")
    axes[0, 1].set_ylabel("Space (x)")

    # --- Bottom-Left: 1D Time Slices of u(x, t) ---
    slice_indices = [0, nt // 3, 2 * nt // 3, nt - 1]
    for idx in slice_indices:
        axes[1, 0].plot(x, u_pred[:, idx], label=f"t = {t[idx]:.2f}s")

    axes[1, 0].plot(x, np.sin(np.pi * x / L), "k--", linewidth=1.2, label="Exact IC (t=0)")
    axes[1, 0].set_title("Velocity Snapshots u(x) Over Time")
    axes[1, 0].set_xlabel("Space (x)")
    axes[1, 0].set_ylabel("u(x, t)")
    axes[1, 0].grid(True, linestyle=":", alpha=0.6)
    axes[1, 0].legend()

    # --- Bottom-Right: 1D Time Slices of B(x, t) ---
    for idx in slice_indices:
        axes[1, 1].plot(x, B_pred[:, idx], label=f"t = {t[idx]:.2f}s")
    axes[1, 1].axhline(0.0, color="k", linestyle="--", linewidth=1.2, label="Exact IC (t=0)")
    axes[1, 1].set_title("Magnetic Field Snapshots B(x) Over Time")
    axes[1, 1].set_xlabel("Space (x)")
    axes[1, 1].set_ylabel("B(x, t)")
    axes[1, 1].grid(True, linestyle=":", alpha=0.6)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("mhd_pinn_results.png", dpi=300)
    plt.show()