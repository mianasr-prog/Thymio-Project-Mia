import numpy as np
import matplotlib.pyplot as plt
import time

from localization_filter import LocalizationFilter

# ------------------------------------------------------------
# Robot + EKF parameters
# ------------------------------------------------------------
L_AXLE = 0.15   # axle length of your robot (meters)

loc_filter = LocalizationFilter(
    axle_length=L_AXLE,
    dist_threshold=1.0,   # disable kidnapping
    angle_threshold=1.0,
    x0=0.0,
    y0=0.0,
    theta0=0.0,
)

# ------------------------------------------------------------
# Simulation parameters
# ------------------------------------------------------------
dt = 0.05   # 20 Hz simulation
T  = 12     # seconds
N  = int(T/dt)

# Allocate logs
true_states = np.zeros((N, 3))
ekf_states = np.zeros((N, 3))

# Initial true state
x_true = 0.0
y_true = 0.0
theta_true = 0.0

true_states[0] = [x_true, y_true, theta_true]
ekf_states[0] = [x_true, y_true, theta_true]

# Noise values
sigma_v = 0.02     # noise on wheel speeds
sigma_cam_xy = 0.02
sigma_cam_theta = 0.02

# ------------------------------------------------------------
# SIMULATION LOOP
# ------------------------------------------------------------
for k in range(1, N):
    t = k * dt

    # ------------------------------------------
    # 1. TRUE COMMANDS (like a robot moving)
    # ------------------------------------------
    if t < 4:
        v_cmd = 0.25
        w_cmd = 0.0
    elif t < 8:
        v_cmd = 0.20
        w_cmd = 0.5
    else:
        v_cmd = 0.25
        w_cmd = 0.0

    # Convert (v, w) to wheel speeds
    vL_true = v_cmd - w_cmd * L_AXLE/2
    vR_true = v_cmd + w_cmd * L_AXLE/2

    # ------------------------------------------
    # 2. TRUE MOTION
    # ------------------------------------------
    v_true = 0.5 * (vL_true + vR_true)
    omega_true = (vR_true - vL_true) / L_AXLE

    dS_true = v_true * dt
    dTheta_true = omega_true * dt

    theta_mid = theta_true + dTheta_true/2

    x_true += dS_true * np.cos(theta_mid)
    y_true += dS_true * np.sin(theta_mid)
    theta_true += dTheta_true
    theta_true = (theta_true + np.pi) % (2*np.pi) - np.pi

    true_states[k] = [x_true, y_true, theta_true]

    # ------------------------------------------
    # 3. SENSOR READINGS (noisy wheel speeds)
    # ------------------------------------------
    vL_meas = vL_true + sigma_v * np.random.randn()
    vR_meas = vR_true + sigma_v * np.random.randn()

    # ------------------------------------------
    # 4. CAMERA MEASUREMENT (every 5 steps)
    # ------------------------------------------
    if k % 5 == 0:
        x_cam = x_true + sigma_cam_xy * np.random.randn()
        y_cam = y_true + sigma_cam_xy * np.random.randn()
        th_cam = theta_true + sigma_cam_theta * np.random.randn()
        cam = (x_cam, y_cam, th_cam)
    else:
        cam = None

    # ------------------------------------------
    # 5. EKF STEP
    # ------------------------------------------
    x_est, y_est, th_est = loc_filter.step(
        v_L=vL_meas,
        v_R=vR_meas,
        dt=dt,
        camera_pose=cam,
    )

    ekf_states[k] = [x_est, y_est, th_est]

# ------------------------------------------------------------
# PLOTS
# ------------------------------------------------------------
plt.figure()
plt.plot(true_states[:,0], true_states[:,1], 'k-', label='True')
plt.plot(ekf_states[:,0], ekf_states[:,1], 'r--', label='EKF')
plt.legend()
plt.axis('equal')
plt.grid()
plt.title("True vs EKF trajectory")

plt.figure()
plt.subplot(3,1,1)
plt.plot(true_states[:,0] - ekf_states[:,0])
plt.ylabel("Error X [m]")
plt.grid()

plt.subplot(3,1,2)
plt.plot(true_states[:,1] - ekf_states[:,1])
plt.ylabel("Error Y [m]")
plt.grid()

plt.subplot(3,1,3)
theta_err = (true_states[:,2] - ekf_states[:,2] + np.pi)%(2*np.pi)-np.pi
plt.plot(theta_err)
plt.ylabel("Error Theta [rad]")
plt.xlabel("Time step")
plt.grid()

plt.show()
