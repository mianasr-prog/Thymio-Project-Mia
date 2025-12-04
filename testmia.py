# test_ekf_traj.py

import asyncio
import time
import math

import numpy as np
import matplotlib.pyplot as plt

from tdmclient import ClientAsync
from vision import Vision
from global_navigation.visibility_graph import PathPlanner
from local_navigation.local_nav import LocalNavigator
from localization_filter import LocalizationFilter


def motor_speed_to_mm_s(motor_speed: float) -> float:
    """
    Conversion unités moteur Thymio -> mm/s.
    Même convention que dans main.py :
        ~ 100 -> 32 mm/s  => 1 -> 0.32 mm/s.
    """
    return float(motor_speed) * 0.32


class EKFTest:

    def __init__(self):
        # ---------------------------
        # 1) ARENA + VISION
        # ---------------------------
        self.world_points = {
            0: (0, 0),
            1: (1916, 0),
            2: (1916, 1000),
            3: (0, 1000)
        }

        print("[INIT] Initialisation de la vision…")
        self.vision = Vision(self.world_points)
        self.vision.update()

        # Positions initiales (mm, deg)
        self.goal_coord = self.vision.goal
        self.robot_coord = self.vision.robot_pose
        self.obstacles_coord = self.vision.obstacles

        print(f"[INIT] Robot: {self.robot_coord}")
        print(f"[INIT] Goal: {self.goal_coord}")
        print(f"[INIT] Obstacles: {len(self.obstacles_coord)} détectés")

        if not self.robot_coord:
            raise RuntimeError("Robot not detected! Place les marqueurs 10 et 11 visibles.")
        if not self.goal_coord:
            raise RuntimeError("Goal not detected! Assure-toi que le but est visible.")
        if not self.obstacles_coord:
            print("[INIT] ⚠ Aucun obstacle détecté, liste vide.")
            self.obstacles_coord = []

        # ---------------------------
        # 2) PLANIFICATION GLOBALE
        # ---------------------------
        print("[INIT] Construction du graphe de visibilité…")
        self.planner = PathPlanner(
            self.obstacles_coord,
            (self.robot_coord[0], self.robot_coord[1]),  # start mm
            self.goal_coord,                             # goal mm
            self.robot_coord[2],                         # θ en degrés
            self.world_points,
            robot_radius=220
        )

        self.graph, self.edges = self.planner.build_visibility()
        self.path = self.planner.astar(self.graph,self.edges)
        print(f"[INIT] Chemin global : {len(self.path)} waypoints")

        self.planner.draw(self.edges, self.path)
        self.vision.set_global_path(self.path)

        # ---------------------------
        # 3) NAVIGATION LOCALE
        # ---------------------------
        self.local_nav = LocalNavigator()

        # ---------------------------
        # 4) EKF (en mm, rad)
        # ---------------------------
        x0 = self.robot_coord[0]                  # mm
        y0 = self.robot_coord[1]                  # mm
        theta0 = math.radians(self.robot_coord[2])

        self.loc_filter = LocalizationFilter(
            axle_length=150.0,   # 15 cm -> 150 mm
            x0=x0,
            y0=y0,
            theta0=theta0,
        )

        self.last_time = time.time()

        # ---------------------------
        # 5) LOGS TRAJECTOIRES
        # ---------------------------
        self.cam_traj = []   # [(x_cam_mm, y_cam_mm), ...]
        self.ekf_traj = []   # [(x_ekf_mm, y_ekf_mm), ...]

    # ---------------------------------------------------------
    # CONNEXION ROBOT
    # ---------------------------------------------------------
    async def connect_robot(self):
        print("[TDM] Connexion au Thymio…")

        self.client = ClientAsync()
        self.node = await self.client.wait_for_node()

        try:
            await self.node.lock()
            print("[TDM] Robot locké, prêt !")
        except Exception:
            print("[TDM] Robot déjà pris, impossible de locker.")
            return False

        await self.node.wait_for_variables({"prox.horizontal"})
        await self.node.wait_for_variables({"motor.left.speed", "motor.right.speed"})
        await self.node.wait_for_variables({"prox.ground.delta"})

        return True

    # ---------------------------------------------------------
    # BOUCLE PRINCIPALE DE TEST
    # ---------------------------------------------------------
    async def run(self):
        if not await self.connect_robot():
            return

        print("[TEST] Début du test EKF (traj caméra vs EKF)…")

        try:
            while True:
                # 1) Update vision
                self.vision.update()
                cam_pose_raw = self.vision.robot_pose   # (x_mm, y_mm, theta_deg) ou None

                # Log caméra brute si dispo
                if cam_pose_raw is not None:
                    self.cam_traj.append((cam_pose_raw[0], cam_pose_raw[1]))

                # 2) dt
                now = time.time()
                dt = now - self.last_time
                self.last_time = now
                if dt <= 0:
                    dt = 0.001
                dt = min(dt, 0.2)   # clamp pour stabilité

                # 3) vitesses roues (Thymio -> mm/s)
                vL_raw = self.node.v.motor.left.speed
                vR_raw = self.node.v.motor.right.speed

                vL = motor_speed_to_mm_s(vL_raw)
                vR = motor_speed_to_mm_s(vR_raw)

                # 4) Préparation mesure caméra pour EKF
                if cam_pose_raw is not None:
                    x_cam = cam_pose_raw[0]
                    y_cam = cam_pose_raw[1]
                    th_cam = math.radians(cam_pose_raw[2])
                    cam_pose = (x_cam, y_cam, th_cam)
                else:
                    cam_pose = None

                # 5) EKF : prédiction + update éventuel
                ekf_state = self.loc_filter.step(
                    vL=vL,
                    vR=vR,
                    dt=dt,
                    camera_pose=cam_pose,
                )

                x_est, y_est, theta_est, vx_est, vy_est, w_est = ekf_state

                # Log trajectoire EKF
                self.ekf_traj.append((x_est, y_est))

                # 6) Pose pour la nav locale (mm, deg)
                self.robot_coord = (x_est, y_est, math.degrees(theta_est))

                # Mise à jour waypoint courant pour affichage
                self.vision.set_current_waypoint(self.local_nav.current_waypoint_idx)

                # Vérifier si robot soulevé
                await self.local_nav.wait_until_grounded(self.node, self.client,vision=self.vision)

                # Une étape de navigation (le robot AVANCE vraiment)
                status = await self.local_nav.navigate_step(
                    self.node,
                    self.robot_coord,
                    self.path,
                    self.goal_coord
                )

                if status == 'goal_reached':
                    print("[TEST] Goal reached, fin du test.")
                    break

                await asyncio.sleep(0.1)

        except KeyboardInterrupt:
            print("\n[TEST] Interrompu par l'utilisateur (Ctrl+C).")

        # Après la boucle : sauvegarde + plot
        self.save_and_plot()

    # ---------------------------------------------------------
    # SAUVEGARDE + PLOT
    # ---------------------------------------------------------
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


# -------------------------------------------------------------
# ENTRY POINT
# -------------------------------------------------------------
if __name__ == "__main__":
    test = EKFTest()
    asyncio.run(test.run())
