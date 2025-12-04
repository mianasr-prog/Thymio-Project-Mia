import numpy as np
import matplotlib.pyplot as plt

data = np.load("traj_test_ekf.npz")

cam = data["cam"]
ekf = data["ekf"]

fig, ax = plt.subplots()

if cam.size > 0:
    ax.plot(cam[:, 0], cam[:, 1], "--", label="Caméra (sans filtre)")

if ekf.size > 0:
    ax.plot(ekf[:, 0], ekf[:, 1], label="EKF (filtré)")

ax.set_xlabel("x [mm]")
ax.set_ylabel("y [mm]")
ax.set_title("Trajectoire caméra vs EKF")
ax.legend()
ax.set_aspect('equal')
ax.set_ylim(ax.get_ylim()[::-1])  # Invert y-axis: 0 at top
ax.grid(True)
plt.show()