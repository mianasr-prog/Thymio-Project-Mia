# main_filtre.py

from vision import Vision
from global_navigation.visibility_graph import PathPlanner
from local_navigation.local_nav import LocalNavigator
from tdmclient import ClientAsync

import asyncio
import time
import numpy as np

from localization_filter import LocalizationFilter


class MainFiltre:

    def __init__(self):
        # Arena corner coordinates
        self.world_points = {
            0: (0, 0),
            1: (1916, 0),
            2: (1916, 1000),
            3: (0, 1000)
        }

        # Initialize vision
        self.vision = Vision(self.world_points)
        self.vision.update()

        # Initial positions
        self.goal_coord = self.vision.goal
        self.robot_coord = self.vision.robot_pose
        self.obstacles_coord = self.vision.obstacles

        if not self.robot_coord:
            raise RuntimeError("Robot not detected!")

        # Build global path
        self.planner = PathPlanner(
            self.obstacles_coord,
            (self.robot_coord[0], self.robot_coord[1]),
            self.goal_coord,
            self.robot_coord[2],
            self.world_points,
            robot_radius=220
        )

        self.graph, self.edges = self.planner.build_visibility()
        self.path = self.planner.astar(self.graph)
        print(f"Computed {len(self.path)} waypoints")

        self.planner.draw(self.edges, self.path)
        self.vision.set_global_path(self.path)

        # Local navigation
        self.local_nav = LocalNavigator()

        # ---------------------------
        # EKF INITIALIZATION
        # ---------------------------
        self.loc_filter = LocalizationFilter(axle_length=0.15)
        self.last_time = time.time()



    async def connect_robot(self):
        print("Connecting to robot...")

        self.client = ClientAsync()
        self.node = await self.client.wait_for_node()

        try:
            await self.node.lock()
            print("Robot locked!")
        except Exception:
            print("Robot busy.")
            return False

        await self.node.wait_for_variables({"motor.left.speed", "motor.right.speed"})
        await self.node.wait_for_variables({"prox.ground.reflected"})
        return True



    async def run(self):
        if not await self.connect_robot():
            return

        print("Starting filtered navigation loop...")

        while True:

            # -----------------------------------
            # 1) UPDATE VISION
            # -----------------------------------
            self.vision.update()
            cam_pose = self.vision.robot_pose   # (x,y,theta)

            # DT computing
            now = time.time()
            dt = now - self.last_time
            self.last_time = now

            # -----------------------------------
            # 2) READ WHEEL SPEEDS FROM THYMIO
            # -----------------------------------
            vL = self.node.v.motor.left.speed     # << REAL ROBOT
            vR = self.node.v.motor.right.speed    # << REAL ROBOT

            # -----------------------------------
            # 3) EKF PREDICTION + UPDATE
            # -----------------------------------
            if cam_pose is not None:
                # Convert theta from degrees (Vision) to radians (EKF)
                cam_pose_rad = (cam_pose[0], cam_pose[1], np.deg2rad(cam_pose[2]))
                ekf_state = self.loc_filter.step(vL, vR, dt, camera_pose=cam_pose_rad)
            else:
                ekf_state = self.loc_filter.step(vL, vR, dt, camera_pose=None)

            x_est, y_est, theta_est, vx_est, vy_est, w_est = ekf_state

            # -----------------------------------
            # 4) POSE FOR LOCAL NAVIGATION
            # -----------------------------------
            # Convert theta from radians (EKF) back to degrees (LocalNav)
            robot_pose_for_localnav = (x_est, y_est, np.rad2deg(theta_est))

            # Visualization
            self.vision.set_current_waypoint(self.local_nav.current_waypoint_idx)

            # Ground check
            await self.local_nav.wait_until_grounded(self.node)

            # One navigation step
            status = await self.local_nav.navigate_step(
                self.node,
                robot_pose_for_localnav,   # <<<<<< EKF POSE
                self.path,
                self.goal_coord
            )

            if status == 'goal_reached':
                print("Navigation with EKF complete!")
                break

            await asyncio.sleep(0.05)   # ~20Hz loop


if __name__ == "__main__":
    app = MainFiltre()
    asyncio.run(app.run())
