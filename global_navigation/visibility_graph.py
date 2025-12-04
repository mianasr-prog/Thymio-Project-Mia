from tracemalloc import start
from shapely.geometry import Polygon, LineString
import matplotlib.pyplot as plt
import heapq, math, numpy as np


class PathPlanner:

    def __init__(self, obstacles_raw, start, goal, heading, world, robot_radius):
        self.obstacles_raw = obstacles_raw
        self.start = start
        self.goal = goal
        self.heading = heading
        self.robot_radius = robot_radius

        # ---- WORLD / ARENA SETUP ----
        self.world = world
        self.arena = Polygon([world[i] for i in sorted(world)])

        # ---------------------------------

        self.obstacles = [Polygon(o) for o in obstacles_raw] 
        self.inflated = [Polygon(o).buffer(robot_radius) for o in self.obstacles]

        inflated_coords = []
        for poly in self.inflated:
            inflated_coords.extend(list(poly.exterior.coords)[:-1])

        # include arena boundary corners as potential nodes
        arena_coords = list(self.arena.exterior.coords)[:-1]

        self.points = [start] + inflated_coords + arena_coords + [goal]


    @staticmethod
    def dist(a,b):
        return math.dist(a,b)


    def visible(self, a, b):
        seg = LineString([a, b])

        # --- WALL CHECK: must remain inside safe arena ---
        if not self.arena.contains(seg):
            return False

        # --- OBSTACLE CHECK ---
        if any(seg.crosses(o) or seg.within(o) for o in self.inflated):
            return False

        return True



    def build_visibility(self):
        graph = {i: [] for i in range(len(self.points))}
        edges = []

        for i in range(len(self.points)):
            for j in range(i+1, len(self.points)):
                if self.visible(self.points[i], self.points[j]):
                    d = self.dist(self.points[i], self.points[j])
                    graph[i].append((j, d))
                    graph[j].append((i, d))
                    edges.append((i,j,d))
        return graph, edges


    def astar(self, graph,edges):
        start, goal = 0, len(self.points)-1
        pq = [(0, start)]
        cost = {start: 0}
        parent = {start: None}

        visited_count = 0
        total_nodes = len(graph)

        def print_progress(current, total):
                bar_length = 40
                filled = int(bar_length * current / total)
                bar = "#" * filled + "-" * (bar_length - filled)
                print(f"\rA* Search: |{bar}| {current}/{total} nodes expanded", end="", flush=True)

        while pq:
            _, cur = heapq.heappop(pq)

            visited_count += 1
            print_progress(visited_count, total_nodes)

            if cur == goal:
                break

            for nxt, w in graph[cur]:
                new_cost = cost[cur] + w
                if nxt not in cost or new_cost < cost[nxt]:
                    cost[nxt] = new_cost
                    priority = new_cost + self.dist(self.points[nxt], self.points[goal])
                    heapq.heappush(pq, (priority, nxt))
                    parent[nxt] = cur

        print()  # clean line after bar

        # Try reconstructing path
        try:
            path = []
            node = goal
            while node is not None:
                path.append(self.points[node])
                node = parent[node]

            print(" Path found!")
            return path[::-1]

        except KeyError:
            print("\n No valid path found: goal is unreachable.")
            # ---- ALWAYS DRAW ARENA ----
            ax, ay = self.arena.exterior.xy
            plt.plot(ax, ay, 'blue', linewidth=3, label='Arena Boundary')

            ix, iy = self.arena.exterior.xy
            plt.plot(ix, iy, 'cyan', linestyle='--', linewidth=2, label='Safe Zone')

            # ---- DRAW OBSTACLES ----
            for poly in self.obstacles:
                x, y = poly.exterior.xy
                plt.fill(x, y, 'black')

            for poly in self.inflated:
                x, y = poly.exterior.xy
                plt.plot(x, y, 'gray', linestyle="--")

            # ---- DRAW START + GOAL ----
            plt.scatter(*self.goal, color='blue', s=200)
            plt.text(self.goal[0]+50, self.goal[1],'Goal',fontsize=12,fontweight='bold')

            plt.scatter(*self.start, color='green', s=200)
            plt.text(self.start[0]+50, self.start[1],'Start',fontsize=12,fontweight='bold')

            # Draw robot heading arrow
            theta = math.radians(self.heading)
            dx = math.cos(theta) * self.robot_radius
            dy = math.sin(theta) * self.robot_radius
            plt.quiver(self.start[0], self.start[1], dx, dy, angles='xy', scale_units='xy',
                    scale=1, color='red', width=0.0031)

                    # ---- STYLE & AXES ----
            plt.axis('equal')
            plt.gca().invert_yaxis()
            plt.xlabel('X (mm) - Left to Right', fontsize=14, fontweight='bold')
            plt.ylabel('Y (mm) - Top to Bottom', fontsize=14, fontweight='bold')
            plt.title('Global Path Planning', fontsize=16, fontweight='bold')
            plt.grid(True, alpha=0.3)

            # Interactive update
            plt.ion()
            plt.show(block=False)
            plt.pause(0.01)
            return None




    @staticmethod
    def relative_path(path):
        return [(path[i+1][0]-path[i][0], path[i+1][1]-path[i][1]) for i in range(len(path)-1)]


    def draw(self, edges, path):
        plt.figure(figsize=(20,12))

        # ---- ALWAYS DRAW ARENA ----
        ax, ay = self.arena.exterior.xy
        plt.plot(ax, ay, 'blue', linewidth=3, label='Arena Boundary')

        ix, iy = self.arena.exterior.xy
        plt.plot(ix, iy, 'cyan', linestyle='--', linewidth=2, label='Safe Zone')

        # ---- DRAW OBSTACLES ----
        for poly in self.obstacles:
            x, y = poly.exterior.xy
            plt.fill(x, y, 'black')

        for poly in self.inflated:
            x, y = poly.exterior.xy
            plt.plot(x, y, 'gray', linestyle="--")

        # ---- DRAW START + GOAL ----
        plt.scatter(*self.goal, color='blue', s=200)
        plt.text(self.goal[0]+50, self.goal[1],'Goal',fontsize=12,fontweight='bold')

        plt.scatter(*self.start, color='green', s=200)
        plt.text(self.start[0]+50, self.start[1],'Start',fontsize=12,fontweight='bold')

        # Draw robot heading arrow
        theta = math.radians(self.heading)
        dx = math.cos(theta) * self.robot_radius
        dy = math.sin(theta) * self.robot_radius
        plt.quiver(self.start[0], self.start[1], dx, dy, angles='xy', scale_units='xy',
                scale=1, color='red', width=0.0031)

        # ---- IF NO PATH → Display Notice ----
        if path is None:
            plt.text(self.start[0], self.start[1]-200,
                    '❌ NO PATH FOUND',
                    fontsize=30, color='red', fontweight='bold')
        else:
            # --- DRAW PATH ---
            px, py = zip(*path)
            plt.plot(px, py, 'orange', linewidth=3)

        # ---- STYLE & AXES ----
        plt.axis('equal')
        plt.gca().invert_yaxis()
        plt.xlabel('X (mm) - Left to Right', fontsize=14, fontweight='bold')
        plt.ylabel('Y (mm) - Top to Bottom', fontsize=14, fontweight='bold')
        plt.title('Global Path Planning', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)

        # Interactive update
        plt.ion()
        plt.show(block=False)
        plt.pause(0.001)




# ---------------------- DEMO ---------------------- #

# if __name__ == "__main__":
#     obstacles_raw = []  # ← keep your obstacle list here

#     planner = PathPlanner(
#         obstacles_raw,
#         start=(100,100),
#         goal=(500,500),
#         heading=-141.25,
#         world = {
#             0: (0, 0),
#             1: (1916, 0),
#             2: (1916, 1000),
#             3: (0, 1000)
#         },
#         robot_radius=70
#     )

#     graph, edges = planner.build_visibility()
#     path = planner.astar(graph)
#     path_rel = planner.relative_path(path)

#     planner.draw(edges, path)
