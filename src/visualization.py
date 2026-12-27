# visualization of 1000 epochs loss vals
import matplotlib.pyplot as plt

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
