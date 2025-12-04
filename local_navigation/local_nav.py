# local_nav.py
import math
import asyncio


class LocalNavigator:

    def __init__(self, v_nominal=130, obst_gain=[6, 4, -2, -6, -8], k_angle=5):
        self.v_nominal = v_nominal
        self.obst_gain = obst_gain
        self.k_angle = k_angle
        self.initial_alignment_done = False
        self.committed_turn_direction = None  # 'left' or 'right' - locks turn direction during alignment
        
        # Navigation state
        self.current_waypoint_idx = 0
        self.waypoint_threshold = 150  # mm - distance to consider waypoint reached
        self.goal_threshold = 40     # mm - distance to consider goal reached

    # ---------------------------------------------------------
    # DISTANCE & GEOMETRY
    # ---------------------------------------------------------
    def distance_to_point(self, robot_pos, target_pos):
        """Calculate Euclidean distance between robot and a target point."""
        dx = target_pos[0] - robot_pos[0]
        dy = target_pos[1] - robot_pos[1]
        return math.sqrt(dx**2 + dy**2)

    def vector_to_point(self, robot_pos, target_pos):
        """Calculate vector from robot to target point."""
        dx = target_pos[0] - robot_pos[0]
        dy = target_pos[1] - robot_pos[1]
        return (dx, dy)

    # ---------------------------------------------------------
    # WAYPOINT MANAGEMENT
    # ---------------------------------------------------------
    def reset_waypoints(self):
        """Reset waypoint index to start of path."""
        self.current_waypoint_idx = 0

    def get_current_waypoint(self, path):
        """Get the current target waypoint from the path."""
        if not path or self.current_waypoint_idx >= len(path):
            return None
        return path[self.current_waypoint_idx]

    def update_waypoint(self, robot_pos, path):
        """
        Check if robot reached current waypoint and advance to next.
        Returns True if waypoint was advanced.
        """
        if not path or self.current_waypoint_idx >= len(path):
            return False
        
        current_target = path[self.current_waypoint_idx]
        dist = self.distance_to_point(robot_pos, current_target)
        
        if dist < self.waypoint_threshold:
            self.current_waypoint_idx += 1
            print(f"Waypoint {self.current_waypoint_idx - 1} reached! Moving to waypoint {self.current_waypoint_idx}")
            return True
        return False

    def is_goal_reached(self, robot_pos, goal_pos):
        """Check if robot has reached the final goal."""
        dist = self.distance_to_point(robot_pos, goal_pos)
        return dist < self.goal_threshold
    
    async def initial_align(self, node, robot_pose, path):
        """Rotate robot until aligned with the next waypoint to navigate to."""
        if not path or len(path) < 2:
            return True  # nothing to align to
        
        robot_pos = (robot_pose[0], robot_pose[1])
        # Note: robot_pose[2] has +180° offset from vision.py, so we subtract it back
        # to get the actual forward direction for correct angle error calculation
        heading_rad = math.radians(robot_pose[2]) - math.pi
        
        # Target is the next waypoint to navigate to
        # path[0] is typically the start position, so we align to path[1] initially
        # After that, align to current_waypoint_idx + 1 if available
        target_idx = max(1, self.current_waypoint_idx + 1)
        if target_idx >= len(path):
            target_idx = len(path) - 1
        target = path[target_idx]
        
        # Compute angle to target waypoint
        dx = target[0] - robot_pos[0]
        dy = target[1] - robot_pos[1]
        
        target_angle = math.atan2(dy, dx)
        
        # Angular error normalized to [-pi, pi]
        angle_error = (target_angle - heading_rad + math.pi) % (2 * math.pi) - math.pi
        
        print(f"[Initial Align] Target WP{target_idx}: ({target[0]:.1f}, {target[1]:.1f})")
        print(f"[Initial Align] Heading: {math.degrees(heading_rad):.1f}°, Target angle: {math.degrees(target_angle):.1f}°")
        print(f"[Initial Align] Angle error: {math.degrees(angle_error):.1f}°")
        
        # If nearly aligned (within 15 degrees) → stop & finish
        if abs(angle_error) < math.radians(15):
            await self.set_motors(node, 0,0)
            self.committed_turn_direction = None  # Reset for next alignment
            print("[Initial Align] Alignment complete.")
            return True

        # Otherwise turn in place
        TURN_SPEED = 120

        # Commit to a turn direction and stick with it to avoid oscillation
        # Only choose direction on first iteration, then keep it until aligned
        if self.committed_turn_direction is None:
            # Choose the shorter turn direction based on current error
            if angle_error > 0:
                self.committed_turn_direction = 'left'
            else:
                self.committed_turn_direction = 'right'
            print(f"[Initial Align] Committed to turning {self.committed_turn_direction}")
        
        # Execute the committed turn direction
        if self.committed_turn_direction == 'left':
            await self.set_motors(node, TURN_SPEED, -TURN_SPEED)
        else:
            await self.set_motors(node, -TURN_SPEED, TURN_SPEED)

        return False

    # ---------------------------------------------------------
    # ROBOT STATE CHECKS
    # ---------------------------------------------------------
    async def check_robot_lifted(self, node, client):
        """
        Check if robot is lifted (all ground sensors read very low values).
        Returns True if robot is lifted.
        
        Args:
            node: Thymio node
            client: TDMClient - needed to process messages and refresh sensor values
        """
        # Use client.sleep() to process incoming messages and refresh variable values
        # asyncio.sleep() does NOT process TDMClient messages!
        await client.sleep(0.05)
        
        ground_sensors = list(node.v.prox.ground.reflected[:2])
        # Robot is lifted if ALL ground sensors read below threshold
        # On ground: ~900+, lifted: near 0
        LIFTED_THRESHOLD = 100
        is_lifted = all(gs < LIFTED_THRESHOLD for gs in ground_sensors)
        if is_lifted:
            print(f"[Lift Check] Ground sensors: {ground_sensors} - LIFTED")
        return is_lifted

    async def wait_until_grounded(self, node, client, vision=None):
        """
        Stop robot when lifted, show blue LED, wait for hand in front of center sensor to resume.
        
        Args:
            node: Thymio node
            client: TDMClient - needed to process messages and refresh sensor values
            vision: Optional Vision object to keep display alive while waiting
        
        Returns:
            True if robot was lifted and placed back (path needs recomputation),
            False if robot was never lifted.
        """
        is_lifted = await self.check_robot_lifted(node, client)
        
        if not is_lifted:
            return False  # Robot on ground, nothing to do

        # Stop motors
        await self.set_motors(node,0,0)
        print(f"Robot lifted!")

        # Wait for hand in front of center sensor to resume
        while True:
            # Keep vision display alive while waiting
            if vision is not None:
                vision.update()
            
            # Use client.sleep() to process TDMClient messages and refresh sensor values
            await client.sleep(0.1) #REFRESH
        

            ground_sensors = list(node.v.prox.ground.reflected[:2])
            
            # Center sensor strongly activated = hand in front
            if ground_sensors[0] > 5 or ground_sensors[1] > 5:
                print("Ground detected. Resuming Navigation...")
                break

        # Reset navigation flags
        self.initial_alignment_done = False
        self.current_waypoint_idx = 0
        self.committed_turn_direction = None

        return True

    # ---------------------------------------------------------
    # MOTOR CONTROL
    # ---------------------------------------------------------

    async def set_motors(self, node, speed_left, speed_right):
        """Set motor speeds."""
        await node.set_variables({
            "motor.left.target": [int(speed_left)],
            "motor.right.target": [int(speed_right)]
        })

    # ---------------------------------------------------------
    # NAVIGATION COMPUTE
    # ---------------------------------------------------------
    async def compute(self, node, goal_vector, heading):
        """
        Compute motor speeds based on goal direction and obstacle avoidance.
        
        Args:
            node: Thymio node
            goal_vector: (dx, dy) vector pointing to target
            heading: Robot heading in radians
            
        Returns:
            (speed_left, speed_right) tuple
        """
        # Get proximity sensor values
        await node.wait_for_variables({"prox.horizontal"})
        obs = node.v.prox.horizontal[:5]

        # Calculate angle to goal
        goal_angle = math.atan2(goal_vector[1], goal_vector[0])

        # Angular error (normalized to [-pi, pi])
        angle_error = (goal_angle - heading + math.pi) % (2 * math.pi) - math.pi

        angle_error_degree = math.degrees(angle_error)
        if angle_error_degree < 0:
            angle_error_degree += 180
        else:
            angle_error_degree -= 180

        if (abs(angle_error_degree) < 15):
            print('trop petite erreur'+ str(angle_error_degree))
            # Petite erreur → correction normale
            gain = self.k_angle/5
        else:
            print('trop grande erreur'+ str(angle_error_degree))
            # Grande erreur → correction beaucoup plus forte
            gain = self.k_angle**3

        steering = gain * angle_error
        # Base speeds with steering
        speed_left = self.v_nominal - steering
        speed_right = self.v_nominal + steering

        # Obstacle avoidance adjustment
        for i in range(5):
            speed_left += self.obst_gain[i] * obs[i] // 10
            speed_right += self.obst_gain[i] * obs[4 - i] //10

        BOOST = 300   # tu peux ajuster la valeur selon ce qui marche bien
        print('---OBSTACLES VALUES RIGHT/LEFT-------')
        print(obs[0])
        print(obs[4])
        print('----------')
        # Sensor 0 → côté GAUCHE → boost moteur gauche
        if obs[0] > 1000:
            self.waypoint_threshold = 450
            speed_left += BOOST
            speed_right += 100

            print(f"BOOST LEFT +{BOOST} (sensor 0 = {obs[0]})")

        # Sensor 4 → côté DROIT → boost moteur droit
        if obs[4] > 1000:
            self.waypoint_threshold = 450
            speed_right += BOOST
            speed_left += 100
            print(f"BOOST RIGHT +{BOOST} (sensor 4 = {obs[4]})")

        # Clamp speeds to valid range
        speed_left = max(0, min(350, speed_left))
        speed_right = max(0, min(350, speed_right))
        print('-SPEED AFTER LOCAL AVOIDANCE-----')
        print(speed_left)
        print(speed_right)
        print('------')
        return int(speed_left), int(speed_right)

    async def navigate_step(self, node, robot_pose, path, goal_pos):
        """
        Perform one navigation step: update waypoint, compute speeds, set motors.
        
        Args:
            node: Thymio node
            robot_pose: (x, y, heading_deg) robot position and heading
            path: List of waypoints [(x, y), ...]
            goal_pos: Final goal position (x, y)
            
        Returns:
            'goal_reached' if at goal, 'navigating' otherwise
        """

        # --- INITIAL ALIGNMENT DONE ONCE ---
        if not self.initial_alignment_done:
            aligned = await self.initial_align(node, robot_pose, path)
            if aligned:
                self.initial_alignment_done = True
                # Skip waypoint 0 (starting position) - start navigating to waypoint 1
                self.current_waypoint_idx = 1
                print(f"Starting navigation from waypoint 1")
            else:
                return "aligning"


        robot_pos = (robot_pose[0], robot_pose[1])

        
        # Check if goal reached
        if self.is_goal_reached(robot_pos, goal_pos):
            await self.set_motors(node,0,0)
            print("Goal reached!")
            return 'goal_reached'
        

        # Update waypoint only AFTER initial alignment
        if self.initial_alignment_done:
            self.update_waypoint(robot_pos, path)
        
        # Get current target waypoint
        target = self.get_current_waypoint(path)
        if target is None:
            # Path complete but goal not reached - head directly to goal
            target = goal_pos
        
        # Calculate vector to target
        goal_vector = self.vector_to_point(robot_pos, target)
        dist_to_target = self.distance_to_point(robot_pos, target)
        
        # Debug output


        print(f"Robot: ({robot_pos[0]:.1f}, {robot_pos[1]:.1f}), Heading: {robot_pose[2]:.1f}°")
        print(f"Target WP{self.current_waypoint_idx}: ({target[0]:.1f}, {target[1]:.1f}), Dist: {dist_to_target:.1f}")
        
        # Compute and set motor speeds
        speed_left, speed_right = await self.compute(node, goal_vector, math.radians(robot_pose[2]))
        print(f"Motors: L={speed_left}, R={speed_right}\n")
        
        await self.set_motors(node, speed_left, speed_right)
        
        return 'navigating'
