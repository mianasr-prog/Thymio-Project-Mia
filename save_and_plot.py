   

def save_and_plot(self):
        cam_arr = np.array(self.cam_traj)
        ekf_arr = np.array(self.ekf_traj)

        np.savez("traj_test_ekf.npz", cam=cam_arr, ekf=ekf_arr)
        print("[TEST] Trajectoires sauvegardées dans traj_test_ekf.npz")

        plt.figure()
        if cam_arr.size > 0:
            plt.plot(cam_arr[:, 0], cam_arr[:, 1],
                     label="Caméra (sans filtre)", linestyle="--")
        if ekf_arr.size > 0:
            plt.plot(ekf_arr[:, 0], ekf_arr[:, 1],
                     label="EKF (filtré)")

        plt.xlabel("x [mm]")
        plt.ylabel("y [mm]")
        plt.title("Trajectoire du robot : caméra vs EKF")
        plt.legend()
        plt.axis("equal")
        plt.grid(True)
        plt.show()

