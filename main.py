# main.py

from vision import Vision
from global_navigation.visibility_graph import PathPlanner
from local_navigation.local_nav import LocalNavigator
from tdmclient import ClientAsync

import numpy as np
import matplotlib.pyplot as plt

import asyncio
import time
import math
from localization_filter import LocalizationFilter


def motor_speed_to_mm_s(motor_speed: float) -> float:
    return float(motor_speed) * 0.32


class Main:

    def __init__(self):
        # Arena corner coordinates in mm
        self.world_points = {
            0: (0, 0),
            1: (1916, 0),
            2: (1916, 1000),
            3: (0, 1000)
        }

        # Initialize vision
        self.vision = Vision(self.world_points)
        self.vision.update()

        # Read robot, goal, obstacles
        self.goal_coord = self.vision.goal
        self.robot_coord = self.vision.robot_pose
        self.obstacles_coord = self.vision.obstacles

        print(f"Robot: {self.robot_coord}")
        print(f"Goal: {self.goal_coord}")
        print(f"Obstacles: {len(self.obstacles_coord)} detected")

        if not self.robot_coord:
            raise RuntimeError("Robot not detected!")
        if not self.goal_coord:
            raise RuntimeError("Goal not detected!")
        if not self.obstacles_coord:
            print("Warning: No obstacles detected.")
            self.obstacles_coord = []

        # =====================================================
        #                     PATH PLANNING
        # =====================================================
        self.planner = PathPlanner(
            self.obstacles_coord,
            (self.robot_coord[0], self.robot_coord[1]),
            self.goal_coord,
            self.robot_coord[2],
            self.world_points,
            robot_radius=220       # ✔️ TA VALEUR
        )

        self.graph, self.edges = self.planner.build_visibility()
        self.path = self.planner.astar(self.graph, self.edges)

        if not self.path:
            raise RuntimeError("No valid path found!")

        # ✔️ TON PRINT remis ici exactement comme tu l’avais
        print(f"Path computed: {len(self.path)} waypoints")

        self.planner.draw(self.edges, self.path)
        self.vision.set_global_path(self.path)

        # =====================================================
        #                     LOCAL NAV
        # =====================================================
        self.local_nav = LocalNavigator()

        # =====================================================
        #                     EKF INIT
        # =====================================================
        x0 = self.robot_coord[0]
        y0 = self.robot_coord[1]
        theta0 = math.radians(self.robot_coord[2])

        self.loc_filter = LocalizationFilter(
            axle_length=150.0,  # ✔️ TA VALEUR
            x0=x0,
            y0=y0,
            theta0=theta0,
        )

        self.last_time = time.time()

        self.cam_traj = []
        self.ekf_traj = []

        # NEW: To filter camera noise/bad jumps
        self.last_valid_cam = None

    # =====================================================
    #                 CAMERA FILTERING
    # =====================================================
    @staticmethod
    def _angle_diff(a, b):
        d = a - b
        return (d + math.pi) % (2 * math.pi) - math.pi

    def filter_camera_pose(self, raw_pose):
        """
        Rejects camera jumps (bad detections, camera hidden, markers lost).
        If rejected → return None → EKF uses only encoders (desired behavior).
        """
        if raw_pose is None:
            return None

        x, y, th_deg = raw_pose
        th = math.radians(th_deg)

        # First valid measurement
        if self.last_valid_cam is None:
            self.last_valid_cam = (x, y, th)
            return (x, y, th)

        lx, ly, lth = self.last_valid_cam
        dist = math.hypot(x - lx, y - ly)
        dth = self._angle_diff(th, lth)

        # Thresholds — if camera jumps too much, ignore it
        if dist > 200 or abs(math.degrees(dth)) > 60:
            print(f"[CAMERA] JUMP REJECTED Δd={dist:.1f}mm Δθ={math.degrees(dth):.1f}°")
            return None

        self.last_valid_cam = (x, y, th)
        return (x, y, th)

    # =====================================================
    #                 ROBOT CONNECTION
    # =====================================================
    async def connect_robot(self):
        print("Connecting to robot...")
        self.client = ClientAsync()
        self.node = await self.client.wait_for_node()

        try:
            await self.node.lock()
            print("Robot locked!")
        except Exception:
            print("Robot is busy.")
            return False

        await self.node.wait_for_variables({"prox.horizontal"})
        await self.node.wait_for_variables({"motor.left.speed", "motor.right.speed"})
        await self.node.wait_for_variables({"prox.ground.reflected"})
        return True

    async def cleanup(self):
        print("\nCleaning up...")
        try:
            await self.local_nav.set_motors(self.node, 0, 0)
            await self.node.unlock()
        except:
            pass

    # =====================================================
    #                      MAIN LOOP
    # =====================================================
    async def run(self):
        if not await self.connect_robot():
            return

        print("Starting navigation loop...")

        try:
            while True:

                # ---------- Vision update ----------
                self.vision.update()
                cam_raw = self.vision.robot_pose

                # ---------- dt ----------
                now = time.time()
                dt = now - self.last_time
                self.last_time = now
                dt = max(0.001, min(dt, 0.2))

                # ---------- Motor speeds ----------
                vL = motor_speed_to_mm_s(self.node.v.motor.left.speed)
                vR = motor_speed_to_mm_s(self.node.v.motor.right.speed)

                # ---------- Filtered camera pose ----------
                cam_pose = self.filter_camera_pose(cam_raw)

                # ---------- EKF ----------
                ekf_state = self.loc_filter.step(
                    vL=vL,
                    vR=vR,
                    dt=dt,
                    camera_pose=cam_pose   # ✔️ camera ignored when None
                )

                x_est, y_est, theta_est, _, _, _ = ekf_state
                self.robot_coord = (x_est, y_est, math.degrees(theta_est))

                self.vision.set_current_waypoint(self.local_nav.current_waypoint_idx)

                # ---------- KIDNAPPING FIX ----------
                # Only check kidnapping if CAMERA RAW is valid (camera sees robot).
                if cam_raw is not None:
                    was_lifted = await self.local_nav.wait_until_grounded(
                        self.node, self.client, self.vision
                    )
                else:
                    was_lifted = False   # ✔️ camera hidden → NO kidnapping

                if was_lifted:
                    print("Recomputing path after kidnapping...")
                    for _ in range(20):
                        self.vision.update()
                        await self.client.sleep(0.1)

                    self.vision.update()
                    self.robot_coord = self.vision.robot_pose
                    if not self.robot_coord:
                        continue

                    # Recompute path
                    self.planner = PathPlanner(
                        self.obstacles_coord,
                        (self.robot_coord[0], self.robot_coord[1]),
                        self.goal_coord,
                        self.robot_coord[2],
                        self.world_points,
                        robot_radius=220   # ✔️ TA VALEUR
                    )
                    self.graph, self.edges = self.planner.build_visibility()
                    self.path = self.planner.astar(self.graph, self.edges)
                    print("New path computed.")
                    self.planner.draw(self.edges, self.path)
                    self.vision.set_global_path(self.path)

                # ---------- Save trajectories ----------
                if cam_pose is not None:
                    self.cam_traj.append((cam_pose[0], cam_pose[1]))
                self.ekf_traj.append((x_est, y_est))

                # ---------- LOCAL NAV ----------
                status = await self.local_nav.navigate_step(
                    self.node, self.robot_coord, self.path, self.goal_coord
                )

                if status == 'goal_reached':
                    print("Navigation complete!")
                    break

                await asyncio.sleep(0.1)

        finally:
            await self.cleanup()

    # =====================================================
    #                    SAVE & PLOT
    # =====================================================
    def save_and_plot(self):
        cam_arr = np.array(self.cam_traj)
        ekf_arr = np.array(self.ekf_traj)

        np.savez("traj_test_ekf.npz", cam=cam_arr, ekf=ekf_arr)
        print("[TEST] Saved traj_test_ekf.npz")

        data = np.load("traj_test_ekf.npz")
        cam = data["cam"]
        ekf = data["ekf"]

        fig, ax = plt.subplots()
        if cam.size > 0:
            ax.plot(cam[:, 0], cam[:, 1], "--", label="Caméra brute")
        ax.plot(ekf[:, 0], ekf[:, 1], label="EKF filté")

        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title("Trajectoire caméra vs EKF")
        ax.legend()
        ax.set_aspect('equal')
        ax.set_ylim(ax.get_ylim()[::-1])
        ax.grid(True)
        plt.show()


if __name__ == "__main__":
    app = Main()
    print("Initialization complete")
    try:
        asyncio.run(app.run())
    finally:
        app.save_and_plot()

