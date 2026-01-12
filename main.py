from flight_environment import FlightEnvironment
from path_planner import AStarPlanner3D
from trajectory_generator import TrajectoryGenerator  # 使用修改后的
import numpy as np

env = FlightEnvironment(50)
start = (1, 2, 0)
goal = (18, 18, 3)
# path = [[0,0,0],[1,1,1],[2,2,2],[3,3,3]]
# env.plot_cylinders(path)

# # --------------------------------------------------------------------------------------------------- #
# # 调用路径规划算法
planner = AStarPlanner3D(env, resolution=0.5)
path = planner.plan(start, goal)

print(f"Path found with {len(path)} points")
print(f"Start: {start}")
print(f"Goal: {goal}")

env.plot_cylinders(path)

# --------------------------------------------------------------------------------------------------- #
# 调用轨迹规划算法
print("\n" + "="*60)
print("Generating smooth trajectory using quintic polynomials...")
print("="*60)

# 创建轨迹生成器（使用五次多项式，保持速度和加速度连续）
traj_gen = TrajectoryGenerator(
    path, 
    avg_velocity=1.5, 
    polynomial_order=5,
    smooth_factor=0.1  # 调整平滑程度
)

# 打印轨迹信息
traj_gen.print_summary()

# 绘制轨迹图（包含位置、速度、加速度、加加速度）
print("\nPlotting trajectory...")
traj_gen.plot_trajectory(show_velocity_acceleration=True)

# 绘制3D轨迹
print("Plotting 3D trajectory...")
traj_gen.plot_3d_trajectory()

# --------------------------------------------------------------------------------------------------- #
print("\nTrajectory generation completed!")