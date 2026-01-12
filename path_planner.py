"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""
            

import numpy as np
import heapq
from math import sqrt


class AStarPlanner3D:
    def __init__(self, env, resolution=0.5):
        self.env = env
        self.res = resolution

        self.x_size = int(env.env_width / resolution)
        self.y_size = int(env.env_length / resolution)
        self.z_size = int(env.env_height / resolution)

        # 26邻接方向
        self.motion = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    self.motion.append((dx, dy, dz))

    def pos_to_idx(self, pos):
        """连续坐标 → grid index"""
        return (
            int(pos[0] / self.res),
            int(pos[1] / self.res),
            int(pos[2] / self.res)
        )

    def idx_to_pos(self, idx):
        """grid index → 连续坐标（中心点）"""
        return (
            idx[0] * self.res + self.res / 2,
            idx[1] * self.res + self.res / 2,
            idx[2] * self.res + self.res / 2,
        )

    def heuristic(self, a, b):
        return sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)

    def is_valid(self, idx):
        x, y, z = idx

        # 越界检查
        if not (0 <= x < self.x_size and
                0 <= y < self.y_size and
                0 <= z < self.z_size):
            return False

        pos = self.idx_to_pos(idx)

        # 环境边界检测
        if self.env.is_outside(pos):
            return False

        # 障碍物检测
        if self.env.is_collide(pos):
            return False

        return True

    def get_neighbors(self, current):
        neighbors = []
        for dx, dy, dz in self.motion:
            nxt = (current[0] + dx, current[1] + dy, current[2] + dz)
            if self.is_valid(nxt):
                neighbors.append(nxt)
        return neighbors

    def distance(self, a, b):
        return sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)

    def reconstruct_path(self, came_from, current):
        path = []
        while current in came_from:
            path.append(self.idx_to_pos(current))
            current = came_from[current]
        path.append(self.idx_to_pos(current))
        path.reverse()
        return np.array(path)

    def plan(self, start, goal):
        start_idx = self.pos_to_idx(start)
        goal_idx = self.pos_to_idx(goal)

        open_set = []
        heapq.heappush(open_set, (0, start_idx))

        came_from = {}
        g_score = {start_idx: 0}
        f_score = {start_idx: self.heuristic(start_idx, goal_idx)}

        visited = set()

        while open_set:
            current = heapq.heappop(open_set)[1]
            if current == goal_idx:
                print("✅ A* Path Found!")
                return self.reconstruct_path(came_from, current)

            visited.add(current)

            for neighbor in self.get_neighbors(current):
                if neighbor in visited:
                    continue

                tentative_g = g_score[current] + self.distance(current, neighbor)

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self.heuristic(neighbor, goal_idx)
                    f_score[neighbor] = f
                    heapq.heappush(open_set, (f, neighbor))

        raise RuntimeError("❌ No collision-free path found. Try reducing resolution or obstacles.")










