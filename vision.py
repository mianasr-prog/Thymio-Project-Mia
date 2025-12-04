import cv2
import numpy as np

class Vision:
    def __init__(self, world_points):
        self.robot_id = 10

        # World coordinates of arena corners
        self.world_points = world_points

        # Prepare ArUco detector
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, params)

        # Initialize camera
        self.cap = cv2.VideoCapture(1)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

        print("Initializing vision…")
        self.H = None
        self._initialize_homography()   # compute H when markers are detected
        self._initialize_robot()        # wait for robot markers to be detected
        self._initialize_color()
        self._initialize_obstacles()    # calibrate obstacle detection
        self._initialize_goal()         # calibrate goal detection

        self.obstacles = []  # placeholder structure
        self.goal = None
        self.robot_pose = None
        
        # Path visualization
        self.global_path = None
        self.current_waypoint_idx = None

    # ---------------------------------------------------------
    # HOMOGRAPHY INIT
    # ---------------------------------------------------------
    def _initialize_homography(self):

        REQUIRED = [0, 1, 2, 3]

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(gray)

            detected = []
            img_points = {}

            if ids is not None:
                ids_flat = ids.flatten()

                for i, mid in enumerate(ids_flat):
                    c = corners[i][0]
                    cx, cy = np.mean(c, axis=0)

                    # Draw detected marker
                    cv2.polylines(frame, [c.astype(int)], True, (0, 255, 0), 2)
                    cv2.putText(frame, str(mid), (int(cx), int(cy)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    if mid in REQUIRED and mid not in detected:
                        detected.append(mid)
                        img_points[mid] = (cx, cy)

            missing = [m for m in REQUIRED if m not in detected]

            cv2.putText(frame, f"Found: {detected}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Missing: {missing}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("Init Arena Markers", frame)

            # All markers found (check for 4 unique markers)
            if len(detected) == 4 and all(i in img_points for i in [0, 1, 2, 3]):
                print("Arena markers detected. Computing homography…")
                img_pts = np.float32([img_points[i] for i in [0, 1, 2, 3]])
                wld_pts = np.float32([self.world_points[i] for i in [0, 1, 2, 3]])
                self.H, _ = cv2.findHomography(img_pts, wld_pts)
                cv2.destroyWindow("Init Arena Markers")
                return

            if cv2.waitKey(1) & 0xFF == ord('q'):
                exit()

    def _initialize_robot(self):
        """Block until robot markers (front=10, back=11) are detected."""
        REQUIRED = [self.robot_id, 11]  # front and back markers

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(gray)

            detected = []
            marker_positions = {}

            if ids is not None:
                ids_flat = ids.flatten()

                for i, mid in enumerate(ids_flat):
                    c = corners[i][0]
                    cx, cy = np.mean(c, axis=0)

                    # Draw detected marker
                    cv2.polylines(frame, [c.astype(int)], True, (0, 255, 0), 2)
                    cv2.putText(frame, str(mid), (int(cx), int(cy)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    if mid in REQUIRED and mid not in detected:
                        detected.append(mid)
                        marker_positions[mid] = (cx, cy)

            missing = [m for m in REQUIRED if m not in detected]

            cv2.putText(frame, f"Robot markers found: {detected}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Missing: {missing}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, "Place robot in arena (markers 10 & 11 visible)", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow("Init Robot Detection", frame)

            # Both robot markers found
            if len(detected) == 2 and all(m in marker_positions for m in REQUIRED):
                print("Robot markers detected. Initialization complete.")
                cv2.destroyWindow("Init Robot Detection")
                return

            if cv2.waitKey(1) & 0xFF == ord('q'):
                exit()

    def _initialize_color(self):
        self.HSV_COLOR_LIBRARY = {
            "white": {"lower": np.array([0, 0, 180]), "upper": np.array([180, 40, 255])},
            "grey": {"lower": np.array([0, 0, 10]), "upper": np.array([180, 40, 120])},
            "orange": {"lower": np.array([5, 150, 150]), "upper": np.array([20, 255, 255])},
            "blue": {"lower": np.array([100, 150, 50]), "upper": np.array([130, 255, 255])},
            "green": {"lower": np.array([40, 40, 40]), "upper": np.array([80, 255, 255])},
            "yellow": {"lower": np.array([20, 100, 100]), "upper": np.array([30, 255, 255])},
            "black": {"lower": np.array([0, 0, 0]), "upper": np.array([50, 255, 40])},

            # Red has two ranges because HSV wraps around
            "red": {
                "lower1": np.array([0, 100, 100]), "upper1": np.array([10, 255, 255]),
                "lower2": np.array([160, 100, 100]), "upper2": np.array([180, 255, 255])
            }
        }

        # Which color belongs to what
        self.GOAL_COLOR_NAME = "red"
        self.OBSTACLE_COLOR_NAME = "green"

    def _initialize_obstacles(self):
        """
        Block until obstacles are detected or user skips.
        Allows click-to-calibrate with live mask feedback.
        """
        MIN_OBSTACLE_AREA = 150
        clicks = []
        
        print("\n" + "="*50)
        print("OBSTACLE CALIBRATION")
        print("="*50)
        print("Controls:")
        print("  LEFT-CLICK  → Sample obstacle color (need 5 clicks)")
        print("  SPACE       → Accept current detection")
        print("  R           → Reset clicks and try again")
        print("  S           → Skip (no obstacles)")
        print("  Q           → Quit program")
        print("="*50 + "\n")

        def detect_with_current_settings(hsv):
            """Try to detect obstacles with current HSV settings."""
            hsv_obs = self.HSV_COLOR_LIBRARY[self.OBSTACLE_COLOR_NAME]
            
            if "lower1" in hsv_obs:
                mask = (cv2.inRange(hsv, hsv_obs["lower1"], hsv_obs["upper1"]) |
                        cv2.inRange(hsv, hsv_obs["lower2"], hsv_obs["upper2"]))
            else:
                mask = cv2.inRange(hsv, hsv_obs["lower"], hsv_obs["upper"])
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            obstacles = []
            for c in contours:
                if cv2.contourArea(c) < MIN_OBSTACLE_AREA:
                    continue
                epsilon = 0.02 * cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, epsilon, True)
                polygon_points = [(int(point[0][0]), int(point[0][1])) for point in approx]
                if len(polygon_points) >= 3:
                    obstacles.append(polygon_points)
            
            return obstacles, mask

        def update_hsv_from_clicks():
            """Compute new HSV bounds from collected clicks."""
            if len(clicks) == 0:
                return False
            
            clicks_np = np.array(clicks)
            lower = np.array([
                max(0, int(clicks_np[:, 0].min() - 10)),
                max(0, int(clicks_np[:, 1].min() - 50)),
                max(0, int(clicks_np[:, 2].min() - 50)),
            ])
            upper = np.array([
                min(180, int(clicks_np[:, 0].max() + 10)),
                min(255, int(clicks_np[:, 1].max() + 50)),
                min(255, int(clicks_np[:, 2].max() + 50)),
            ])
            
            self.HSV_COLOR_LIBRARY[self.OBSTACLE_COLOR_NAME] = {
                "lower": lower,
                "upper": upper
            }
            print(f"Updated HSV range: lower={lower}, upper={upper}")
            return True

        # Mouse callback for clicking
        click_pos = [None]  # Use list to allow modification in nested function
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                click_pos[0] = (x, y)

        cv2.namedWindow("Obstacle Calibration")
        cv2.setMouseCallback("Obstacle Calibration", mouse_callback)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            arena = self.warp_arena(frame)
            hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)
            
            # Handle click
            if click_pos[0] is not None:
                x, y = click_pos[0]
                if 0 <= y < hsv.shape[0] and 0 <= x < hsv.shape[1]:
                    hsv_val = hsv[y, x]
                    clicks.append(hsv_val)
                    print(f"Click #{len(clicks)} at ({x},{y}) → HSV={hsv_val}")
                    
                    # Update HSV settings after each click
                    if len(clicks) >= 1:
                        update_hsv_from_clicks()
                
                click_pos[0] = None

            # Detect obstacles with current settings
            obstacles, mask = detect_with_current_settings(hsv)
            
            # Create display: arena on left, mask on right
            mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            
            # Draw detected obstacles on arena
            display_arena = arena.copy()
            for polygon in obstacles:
                pts = np.array(polygon, np.int32).reshape((-1, 1, 2))
                cv2.polylines(display_arena, [pts], True, (0, 255, 0), 3)
                cx = int(sum(p[0] for p in polygon) / len(polygon))
                cy = int(sum(p[1] for p in polygon) / len(polygon))
                cv2.circle(display_arena, (cx, cy), 8, (0, 255, 0), -1)
            
            # Draw click points on arena
            for i, click_hsv in enumerate(clicks):
                # We don't have the position anymore, just show count
                pass
            
            # Add status text to arena
            status_color = (0, 255, 0) if obstacles else (0, 0, 255)
            cv2.putText(display_arena, f"Obstacles found: {len(obstacles)}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(display_arena, f"Clicks: {len(clicks)}/5", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Instructions
            if obstacles:
                cv2.putText(display_arena, "SPACE=Accept | R=Reset | S=Skip", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                cv2.putText(display_arena, "Click on obstacles to calibrate color", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Add label to mask view
            cv2.putText(mask_colored, "Detection Mask", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Combine views side by side
            combined = np.hstack([display_arena, mask_colored])
            cv2.imshow("Obstacle Calibration", combined)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # SPACE - accept
                if obstacles:
                    self.obstacles = obstacles
                    print(f"\n✓ Accepted {len(obstacles)} obstacle(s)")
                    cv2.destroyWindow("Obstacle Calibration")
                    return
                else:
                    print("No obstacles detected yet. Click to calibrate or press S to skip.")
            
            elif key == ord('r'):  # R - reset
                clicks = []
                # Reset to default blue
                self.HSV_COLOR_LIBRARY[self.OBSTACLE_COLOR_NAME] = {
                    "lower": np.array([100, 150, 50]),
                    "upper": np.array([130, 255, 255])
                }
                print("Reset to default settings.")
            
            elif key == ord('s'):  # S - skip
                print("\n⚠ Skipping obstacle detection (no obstacles set)")
                self.obstacles = []
                cv2.destroyWindow("Obstacle Calibration")
                return
            
            elif key == ord('q'):  # Q - quit
                cv2.destroyAllWindows()
                exit()

    def _initialize_goal(self):
        """
        Block until goal is detected or user skips.
        Allows click-to-calibrate with live mask feedback.
        """
        MIN_GOAL_AREA = 50
        clicks = []
        
        print("\n" + "="*50)
        print("GOAL CALIBRATION")
        print("="*50)
        print("Controls:")
        print("  LEFT-CLICK  → Sample goal color")
        print("  SPACE       → Accept current detection")
        print("  R           → Reset clicks and try again")
        print("  Q           → Quit program")
        print("="*50 + "\n")

        def detect_with_current_settings(hsv):
            """Try to detect goal with current HSV settings."""
            hsv_goal = self.HSV_COLOR_LIBRARY[self.GOAL_COLOR_NAME]
            
            if "lower1" in hsv_goal:
                mask = (cv2.inRange(hsv, hsv_goal["lower1"], hsv_goal["upper1"]) |
                        cv2.inRange(hsv, hsv_goal["lower2"], hsv_goal["upper2"]))
            else:
                mask = cv2.inRange(hsv, hsv_goal["lower"], hsv_goal["upper"])
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter by area
            valid_contours = [c for c in contours if cv2.contourArea(c) > MIN_GOAL_AREA]
            
            goal_pos = None
            if valid_contours:
                c = max(valid_contours, key=cv2.contourArea)
                (cx, cy), _ = cv2.minEnclosingCircle(c)
                goal_pos = (int(cx), int(cy))
            
            return goal_pos, mask

        def update_hsv_from_clicks():
            """Compute new HSV bounds from collected clicks."""
            if len(clicks) == 0:
                return False
            
            clicks_np = np.array(clicks)
            lower = np.array([
                max(0, int(clicks_np[:, 0].min() - 10)),
                max(0, int(clicks_np[:, 1].min() - 50)),
                max(0, int(clicks_np[:, 2].min() - 50)),
            ])
            upper = np.array([
                min(180, int(clicks_np[:, 0].max() + 10)),
                min(255, int(clicks_np[:, 1].max() + 50)),
                min(255, int(clicks_np[:, 2].max() + 50)),
            ])
            
            self.HSV_COLOR_LIBRARY[self.GOAL_COLOR_NAME] = {
                "lower": lower,
                "upper": upper
            }
            print(f"Updated HSV range: lower={lower}, upper={upper}")
            return True

        # Mouse callback for clicking
        click_pos = [None]
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                click_pos[0] = (x, y)

        cv2.namedWindow("Goal Calibration")
        cv2.setMouseCallback("Goal Calibration", mouse_callback)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            arena = self.warp_arena(frame)
            hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)
            
            # Handle click
            if click_pos[0] is not None:
                x, y = click_pos[0]
                if 0 <= y < hsv.shape[0] and 0 <= x < hsv.shape[1]:
                    hsv_val = hsv[y, x]
                    clicks.append(hsv_val)
                    print(f"Click #{len(clicks)} at ({x},{y}) → HSV={hsv_val}")
                    
                    # Update HSV settings after each click
                    if len(clicks) >= 1:
                        update_hsv_from_clicks()
                
                click_pos[0] = None

            # Detect goal with current settings
            goal_pos, mask = detect_with_current_settings(hsv)
            
            # Create display: arena on left, mask on right
            mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            
            # Draw detected goal on arena
            display_arena = arena.copy()
            if goal_pos:
                cv2.circle(display_arena, goal_pos, 15, (0, 255, 0), 3)
                cv2.circle(display_arena, goal_pos, 8, (0, 255, 0), -1)
                cv2.putText(display_arena, "GOAL", (goal_pos[0] + 20, goal_pos[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Add status text to arena
            status_color = (0, 255, 0) if goal_pos else (0, 0, 255)
            status_text = f"Goal: ({goal_pos[0]}, {goal_pos[1]})" if goal_pos else "Goal: NOT FOUND"
            cv2.putText(display_arena, status_text, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(display_arena, f"Clicks: {len(clicks)}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Instructions
            if goal_pos:
                cv2.putText(display_arena, "SPACE=Accept | R=Reset", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                cv2.putText(display_arena, "Click on goal to calibrate color", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Add label to mask view
            cv2.putText(mask_colored, "Detection Mask", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Combine views side by side
            combined = np.hstack([display_arena, mask_colored])
            cv2.imshow("Goal Calibration", combined)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # SPACE - accept
                if goal_pos:
                    self.goal = goal_pos
                    print(f"\n✓ Goal accepted at {goal_pos}")
                    cv2.destroyWindow("Goal Calibration")
                    return
                else:
                    print("No goal detected yet. Click to calibrate.")
            
            elif key == ord('r'):  # R - reset
                clicks = []
                # Reset to default green
                self.HSV_COLOR_LIBRARY[self.GOAL_COLOR_NAME] = {
                    "lower": np.array([40, 40, 40]),
                    "upper": np.array([80, 255, 255])
                }
                print("Reset to default settings.")
            
            elif key == ord('q'):  # Q - quit
                cv2.destroyAllWindows()
                exit()

    # ---------------------------------------------------------
    # UTILS
    # ---------------------------------------------------------
    def img_to_world(self, pt):
        px = np.array([[[pt[0], pt[1]]]], dtype=np.float32)
        world = cv2.perspectiveTransform(px, self.H)
        return tuple(world[0][0])

    def warp_arena(self, frame):
        width = int(max(p[0] for p in self.world_points.values()))  # same res as world
        height = int(max(p[1] for p in self.world_points.values()))
        return cv2.warpPerspective(frame, self.H, (width, height))

    # ---------------------------------------------------------
    # OBSTACLE DETECTION
    # ---------------------------------------------------------
    def obstacle_detection(self, arena, hsv):
        """Detect obstacles using calibrated HSV settings."""
        hsv_obs = self.HSV_COLOR_LIBRARY[self.OBSTACLE_COLOR_NAME]
        MIN_OBSTACLE_AREA = 150

        # Build mask
        if "lower1" in hsv_obs:
            mask = (cv2.inRange(hsv, hsv_obs["lower1"], hsv_obs["upper1"]) |
                    cv2.inRange(hsv, hsv_obs["lower2"], hsv_obs["upper2"]))
        else:
            mask = cv2.inRange(hsv, hsv_obs["lower"], hsv_obs["upper"])

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        self.obstacles = []

        for c in contours:
            if cv2.contourArea(c) < MIN_OBSTACLE_AREA:
                continue

            # Approximate the contour to reduce the number of points
            epsilon = 0.02 * cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, epsilon, True)
            
            # Convert contour to list of tuples (x, y)
            polygon_points = [(int(point[0][0]), int(point[0][1])) for point in approx]
            
            # Only add if we have at least 3 points (minimum for a polygon)
            if len(polygon_points) >= 3:
                self.obstacles.append(polygon_points)

        # Draw detected obstacles
        for polygon in self.obstacles:
            pts = np.array(polygon, np.int32).reshape((-1, 1, 2))
            cv2.polylines(arena, [pts], True, (0, 0, 255), 2)
            cx = int(sum(p[0] for p in polygon) / len(polygon))
            cy = int(sum(p[1] for p in polygon) / len(polygon))
            cv2.circle(arena, (cx, cy), 5, (0, 0, 255), -1)

        return self.obstacles

    def goal_detection(self, arena, hsv):
        hsv_goal = self.HSV_COLOR_LIBRARY[self.GOAL_COLOR_NAME]

        if "lower2" in hsv_goal:
            mask = cv2.inRange(hsv, hsv_goal["lower1"], hsv_goal["upper1"]) | \
                   cv2.inRange(hsv, hsv_goal["lower2"], hsv_goal["upper2"])
        else:
            mask = cv2.inRange(hsv, hsv_goal["lower"], hsv_goal["upper"])

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        MIN_GOAL_AREA = 50

        # Filter by area
        valid_contours = [c for c in contours if cv2.contourArea(c) > MIN_GOAL_AREA]

        if not valid_contours:
            self.goal = None
            return None

        c = max(valid_contours, key=cv2.contourArea)
        (cx, cy), _ = cv2.minEnclosingCircle(c)
        self.goal = (int(cx), int(cy))

        # Draw
        cv2.circle(arena, self.goal, 12, (255, 0, 0), -1)

        return self.goal

    def draw_obstacles(self, arena):
        for polygon in self.obstacles:
            # Draw the polygon
            pts = np.array(polygon, np.int32).reshape((-1, 1, 2))
            cv2.polylines(arena, [pts], True, (0, 0, 255), 2)
            # Draw centroid for visualization
            cx = int(sum(p[0] for p in polygon) / len(polygon))
            cy = int(sum(p[1] for p in polygon) / len(polygon))
            cv2.circle(arena, (cx, cy), 5, (0, 0, 255), -1)

    # ---------------------------------------------------------
    # ROBOT DETECTION
    # ---------------------------------------------------------
    def detect_robot(self, frame, arena):
        """
        Detect robot markers on original frame (more accurate), 
        then transform to world coordinates and draw on arena.
        """
        # Detect on ORIGINAL frame for better accuracy
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)

        if ids is None:
            print("[VISION DEBUG] No ArUco markers detected at all → robot_pose = None")
            self.robot_pose = None  # Reset pose when detection fails
            return None

        ids_flat = ids.flatten()

        if self.robot_id not in ids_flat or 11 not in ids_flat:
            print(f"[VISION DEBUG] Robot markers not found. Detected IDs: {ids_flat} → robot_pose = None")
            self.robot_pose = None  # Reset pose when detection fails
            return None

        # Front marker (in original camera frame)
        idx_front = np.where(ids_flat == self.robot_id)[0][0]
        front_cam = np.mean(corners[idx_front][0], axis=0)

        # Back marker (in original camera frame)
        idx_back = np.where(ids_flat == 11)[0][0]
        back_cam = np.mean(corners[idx_back][0], axis=0)

        # Transform both markers to world coordinates
        front_world = self.img_to_world(front_cam)
        back_world = self.img_to_world(back_cam)

        wx, wy = front_world

        # Calculate heading using world coordinates
        dx = front_world[0] - back_world[0]
        dy = front_world[1] - back_world[1]
        # Add 180° to fix direction (robot was going opposite direction)
        heading_deg = (np.degrees(np.arctan2(dy, dx)) + 180) % 360

        # For drawing, convert world coords back to arena pixels
        front_arena = (int(front_world[0]), int(front_world[1]))
        back_arena = (int(back_world[0]), int(back_world[1]))

        # Draw robot on arena
        cv2.circle(arena, front_arena, 8, (0, 255, 0), -1)  # Green = front (marker 10)
        cv2.circle(arena, back_arena, 8, (255, 0, 0), -1)   # Blue = back (marker 11)

        # Draw arrow showing robot heading direction (pointing forward from back toward front)
        # Use the actual forward direction (back → front), not the modified heading_deg
        forward_angle = np.arctan2(dy, dx)  # Actual forward direction (without +180°)
        arrow_length = 60
        arrow_tip = (
            int(back_arena[0] + arrow_length * np.cos(forward_angle)),
            int(back_arena[1] + arrow_length * np.sin(forward_angle))
        )
        cv2.arrowedLine(arena, back_arena, arrow_tip, (0, 255, 255), 3)

        cv2.putText(arena, f"{heading_deg:.1f}°",
                    (front_arena[0] + 15, front_arena[1] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        self.robot_pose = (wx, wy, heading_deg)

        return self.robot_pose

    def set_global_path(self, path):
        """Set the global path for visualization."""
        self.global_path = path
    
    def set_current_waypoint(self, waypoint_idx):
        """Set the current target waypoint index."""
        self.current_waypoint_idx = waypoint_idx
    
    def draw_coordinate_axes(self, arena):
        """Draw coordinate axes on the arena to show the coordinate system."""
        height, width = arena.shape[:2]
        
        # Draw X-axis (horizontal) - red
        cv2.arrowedLine(arena, (50, 50), (250, 50), (0, 0, 255), 3, tipLength=0.1)
        cv2.putText(arena, "X+", (260, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Draw Y-axis (vertical) - green
        cv2.arrowedLine(arena, (50, 50), (50, 250), (0, 255, 0), 3, tipLength=0.1)
        cv2.putText(arena, "Y+", (55, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Add origin label
        cv2.circle(arena, (50, 50), 5, (255, 255, 255), -1)
        cv2.putText(arena, "(0,0)", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def draw_path(self, arena):
        """Draw the global path and current target on the arena."""
        if self.global_path is None or len(self.global_path) < 2:
            return
        
        # Draw the full path as connected line segments
        for i in range(len(self.global_path) - 1):
            pt1 = (int(self.global_path[i][0]), int(self.global_path[i][1]))
            pt2 = (int(self.global_path[i+1][0]), int(self.global_path[i+1][1]))
            cv2.line(arena, pt1, pt2, (0, 255, 255), 3)  # Yellow line
        
        # Draw all waypoints as small circles
        for i, waypoint in enumerate(self.global_path):
            pt = (int(waypoint[0]), int(waypoint[1]))
            cv2.circle(arena, pt, 5, (0, 200, 200), -1)
        
        # Highlight the current target waypoint
        if self.current_waypoint_idx is not None and self.current_waypoint_idx < len(self.global_path):
            target = self.global_path[self.current_waypoint_idx]
            target_pt = (int(target[0]), int(target[1]))
            
            # Draw larger circle for current target
            cv2.circle(arena, target_pt, 15, (255, 255, 0), 3)  # Cyan circle
            cv2.circle(arena, target_pt, 8, (255, 255, 0), -1)
            
            # Draw line from robot to target if robot is detected
            if self.robot_pose is not None:
                robot_pt = (int(self.robot_pose[0]), int(self.robot_pose[1]))
                cv2.line(arena, robot_pt, target_pt, (255, 0, 255), 2)  # Magenta line
                
                # Add text showing target waypoint number
                cv2.putText(arena, f"Target: WP{self.current_waypoint_idx}", 
                           (target_pt[0] + 20, target_pt[1] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    def draw_arena(self):
        """Unified display window."""
        if hasattr(self, "_latest_arena_display"):
            cv2.imshow("Arena View", self._latest_arena_display)
            cv2.waitKey(1)

    def update(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        # one single synchronized view
        arena = self.warp_arena(frame)
        hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)

        # run detectors
        self.obstacle_detection(arena, hsv)
        self.goal_detection(arena, hsv)
        self.detect_robot(frame, arena)  # Pass original frame for better marker detection
        
        # draw coordinate axes
        self.draw_coordinate_axes(arena)
        
        # draw path visualization
        self.draw_path(arena)

        # save final image
        self._latest_arena_display = arena.copy()

        # show unified output
        cv2.imshow("Arena View", self._latest_arena_display)
        cv2.waitKey(1)



