"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that 
passes through all the previously computed path points. A positional deviation 
up to 0.1 m from each path points is allowed.

You should output the generated trajectory and visualize it. The figure must
contain three subplots showing x, y, and z, respectively, with time t (in seconds)
as the horizontal axis. Additionally, you must plot the original discrete path 
points on the same figure for comparison.

You are expected to write the implementation yourself. Do NOT copy or reuse any 
existing trajectory generation code from others. Avoid using external packages 
beyond general scientific libraries such as numpy, math, or scipy. If you decide 
to use additional packages, you must clearly explain the reason in your report.
"""

import numpy as np
import matplotlib.pyplot as plt
import math

class TrajectoryGenerator:
    def __init__(self, path_points, avg_velocity=2.0, polynomial_order=5, smooth_factor=0.1):
        """
        轨迹生成器
        
        Parameters:
        -----------
        path_points : numpy.ndarray, shape (N, 3)
            路径点，每行是(x, y, z)坐标
        avg_velocity : float
            平均速度，用于分配时间
        polynomial_order : int
            多项式阶数，5表示五次多项式
        smooth_factor : float
            平滑因子，影响轨迹的光滑程度
        """
        self.path_points = np.array(path_points)
        self.avg_velocity = avg_velocity
        self.poly_order = polynomial_order
        self.smooth_factor = smooth_factor
        
        # 检查参数
        if self.poly_order != 5:
            raise ValueError("Currently only quintic (5th order) polynomial is supported")
        
        # 生成轨迹
        self.trajectory = self.generate_trajectory()
    
    def _compute_time_allocation(self):
        """计算时间分配，确保速度和加速度连续"""
        N = len(self.path_points)
        
        # 计算相邻点之间的欧氏距离
        segment_lengths = []
        for i in range(N-1):
            p1 = self.path_points[i]
            p2 = self.path_points[i+1]
            dist = np.linalg.norm(p2 - p1)
            segment_lengths.append(dist)
        
        # 基于距离分配时间，但考虑平滑因子
        total_length = sum(segment_lengths)
        base_time = total_length / self.avg_velocity
        
        # 计算时间点，考虑曲率变化
        time_points = [0.0]
        cumulative_time = 0.0
        
        for i in range(N-1):
            # 计算该段路径的曲率估计（前后段的转向角度）
            if i == 0:
                # 第一段
                vec1 = self.path_points[1] - self.path_points[0]
                length1 = np.linalg.norm(vec1)
                angle_factor = 1.0  # 没有前一段
            elif i == N-2:
                # 最后一段
                vec0 = self.path_points[-1] - self.path_points[-2]
                length0 = np.linalg.norm(vec0)
                angle_factor = 1.0  # 没有后一段
            else:
                # 中间段
                vec0 = self.path_points[i] - self.path_points[i-1]
                vec1 = self.path_points[i+1] - self.path_points[i]
                vec2 = self.path_points[i+2] - self.path_points[i+1]
                
                # 计算转向角度
                angle1 = self._angle_between(vec0, vec1)
                angle2 = self._angle_between(vec1, vec2)
                avg_angle = (angle1 + angle2) / 2.0
                
                # 角度越大，需要更多时间平滑
                angle_factor = 1.0 + self.smooth_factor * avg_angle / math.pi
        
            # 基于距离和曲率分配时间
            segment_time = (segment_lengths[i] / total_length) * base_time * angle_factor
            cumulative_time += segment_time
            time_points.append(cumulative_time)
        
        self.segment_lengths = segment_lengths
        self.segment_times = [time_points[i+1] - time_points[i] for i in range(N-1)]
        self.time_points = time_points
        
        return time_points
    
    def _angle_between(self, v1, v2):
        """计算两个向量之间的角度（弧度）"""
        v1_u = v1 / (np.linalg.norm(v1) + 1e-8)
        v2_u = v2 / (np.linalg.norm(v2) + 1e-8)
        dot_product = np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)
        return math.acos(dot_product)
    
    def quintic_polynomial(self, t, coeffs):
        """五次多项式及其导数"""
        # 系数顺序: [c0, c1, c2, c3, c4, c5]
        pos = coeffs[0] + coeffs[1]*t + coeffs[2]*t**2 + coeffs[3]*t**3 + coeffs[4]*t**4 + coeffs[5]*t**5
        vel = coeffs[1] + 2*coeffs[2]*t + 3*coeffs[3]*t**2 + 4*coeffs[4]*t**3 + 5*coeffs[5]*t**4
        acc = 2*coeffs[2] + 6*coeffs[3]*t + 12*coeffs[4]*t**2 + 20*coeffs[5]*t**3
        jerk = 6*coeffs[3] + 24*coeffs[4]*t + 60*coeffs[5]*t**2
        return pos, vel, acc, jerk
    
    def _calculate_waypoint_velocities(self):
        """计算路径点处的速度，确保轨迹平滑"""
        N = len(self.path_points)
        
        if N <= 2:
            # 如果只有2个点，速度方向就是两点连线方向
            velocities = np.zeros((N, 3))
            if N == 2:
                direction = self.path_points[1] - self.path_points[0]
                speed = self.avg_velocity
                velocities[0] = direction / np.linalg.norm(direction) * speed * 0.5
                velocities[-1] = direction / np.linalg.norm(direction) * speed * 0.5
            return velocities
        
        # 使用Catmull-Rom样条的思想估计速度
        velocities = np.zeros((N, 3))
        
        # 内部点速度估计
        for i in range(1, N-1):
            # 前后向量
            vec_prev = self.path_points[i] - self.path_points[i-1]
            vec_next = self.path_points[i+1] - self.path_points[i]
            
            # 计算时间比例
            dt_prev = self.time_points[i] - self.time_points[i-1]
            dt_next = self.time_points[i+1] - self.time_points[i]
            
            # 加权平均速度
            vel_prev = vec_prev / (dt_prev + 1e-8)
            vel_next = vec_next / (dt_next + 1e-8)
            
            # 加权平均，使过渡平滑
            alpha = dt_next / (dt_prev + dt_next)
            velocities[i] = (1 - alpha) * vel_prev + alpha * vel_next
        
        # 起点和终点速度（根据相邻段外推）
        if N > 2:
            # 起点速度
            v1 = self.path_points[1] - self.path_points[0]
            v2 = self.path_points[2] - self.path_points[1]
            dt1 = self.time_points[1] - self.time_points[0]
            dt2 = self.time_points[2] - self.time_points[1]
            velocities[0] = (v1/dt1) * 2.0 - (v2/dt2) * 1.0
            
            # 终点速度
            v_n1 = self.path_points[-1] - self.path_points[-2]
            v_n2 = self.path_points[-2] - self.path_points[-3]
            dt_n1 = self.time_points[-1] - self.time_points[-2]
            dt_n2 = self.time_points[-2] - self.time_points[-3]
            velocities[-1] = (v_n1/dt_n1) * 2.0 - (v_n2/dt_n2) * 1.0
        
        # 限制最大速度
        max_speed = self.avg_velocity * 1.5
        for i in range(N):
            speed = np.linalg.norm(velocities[i])
            if speed > max_speed:
                velocities[i] = velocities[i] / speed * max_speed
        
        return velocities
    
    def _solve_quintic_segment(self, p0, v0, a0, p1, v1, a1, T):
        """求解五次多项式段系数"""
        # 构建约束矩阵 A * coeffs = b
        # 约束：位置、速度、加速度在起点和终点
        A = np.array([
            [1, 0, 0, 0, 0, 0],           # p(0) = p0
            [0, 1, 0, 0, 0, 0],           # v(0) = v0
            [0, 0, 2, 0, 0, 0],           # a(0) = a0
            [1, T, T**2, T**3, T**4, T**5],     # p(T) = p1
            [0, 1, 2*T, 3*T**2, 4*T**3, 5*T**4], # v(T) = v1
            [0, 0, 2, 6*T, 12*T**2, 20*T**3]    # a(T) = a1
        ])
        
        b = np.array([p0, v0, a0, p1, v1, a1])
        
        # 解线性方程组
        try:
            coeffs = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            # 如果矩阵奇异，使用最小二乘解
            coeffs = np.linalg.lstsq(A, b, rcond=None)[0]
        
        return coeffs
    
    def generate_trajectory(self, dt=0.01):
        """生成完整平滑轨迹"""
        # 1. 计算时间分配
        self._compute_time_allocation()
        
        # 2. 计算路径点处的速度
        waypoint_velocities = self._calculate_waypoint_velocities()
        
        # 3. 假设加速度为零（或可以类似计算）
        waypoint_accelerations = np.zeros_like(waypoint_velocities)
        
        N_segments = len(self.segment_times)
        
        # 存储每个轴的系数
        coeffs_x = []
        coeffs_y = []
        coeffs_z = []
        
        # 4. 对每个段计算多项式系数
        for i in range(N_segments):
            # 起点状态
            p0_x = self.path_points[i, 0]
            v0_x = waypoint_velocities[i, 0]
            a0_x = waypoint_accelerations[i, 0]
            
            p0_y = self.path_points[i, 1]
            v0_y = waypoint_velocities[i, 1]
            a0_y = waypoint_accelerations[i, 1]
            
            p0_z = self.path_points[i, 2]
            v0_z = waypoint_velocities[i, 2]
            a0_z = waypoint_accelerations[i, 2]
            
            # 终点状态
            p1_x = self.path_points[i+1, 0]
            v1_x = waypoint_velocities[i+1, 0]
            a1_x = waypoint_accelerations[i+1, 0]
            
            p1_y = self.path_points[i+1, 1]
            v1_y = waypoint_velocities[i+1, 1]
            a1_y = waypoint_accelerations[i+1, 1]
            
            p1_z = self.path_points[i+1, 2]
            v1_z = waypoint_velocities[i+1, 2]
            a1_z = waypoint_accelerations[i+1, 2]
            
            T = self.segment_times[i]
            
            # 求解每个轴的多项式系数
            coeff_x = self._solve_quintic_segment(p0_x, v0_x, a0_x, p1_x, v1_x, a1_x, T)
            coeff_y = self._solve_quintic_segment(p0_y, v0_y, a0_y, p1_y, v1_y, a1_y, T)
            coeff_z = self._solve_quintic_segment(p0_z, v0_z, a0_z, p1_z, v1_z, a1_z, T)
            
            coeffs_x.append(coeff_x)
            coeffs_y.append(coeff_y)
            coeffs_z.append(coeff_z)
        
        # 5. 生成轨迹数据
        total_time = self.time_points[-1]
        time_array = np.arange(0, total_time + dt, dt)
        
        positions = []
        velocities = []
        accelerations = []
        jerks = []
        
        current_segment = 0
        segment_start_time = 0
        
        for t in time_array:
            # 找到当前时间对应的段
            while current_segment < N_segments and t > self.time_points[current_segment + 1]:
                current_segment += 1
                segment_start_time = self.time_points[current_segment]
            
            if current_segment >= N_segments:
                # 已经到达终点
                pos = self.path_points[-1]
                vel = waypoint_velocities[-1]
                acc = np.zeros(3)
                jrk = np.zeros(3)
            else:
                # 计算相对时间
                t_rel = t - segment_start_time
                
                # 计算位置、速度、加速度、加加速度
                pos_x, vel_x, acc_x, jrk_x = self.quintic_polynomial(t_rel, coeffs_x[current_segment])
                pos_y, vel_y, acc_y, jrk_y = self.quintic_polynomial(t_rel, coeffs_y[current_segment])
                pos_z, vel_z, acc_z, jrk_z = self.quintic_polynomial(t_rel, coeffs_z[current_segment])
                
                pos = np.array([pos_x, pos_y, pos_z])
                vel = np.array([vel_x, vel_y, vel_z])
                acc = np.array([acc_x, acc_y, acc_z])
                jrk = np.array([jrk_x, jrk_y, jrk_z])
            
            positions.append(pos)
            velocities.append(vel)
            accelerations.append(acc)
            jerks.append(jrk)
        
        # 6. 返回轨迹数据
        trajectory_data = {
            'time': time_array,
            'positions': np.array(positions),
            'velocities': np.array(velocities),
            'accelerations': np.array(accelerations),
            'jerks': np.array(jerks),
            'path_points': self.path_points,
            'time_points': self.time_points,
            'waypoint_velocities': waypoint_velocities,
            'coeffs_x': coeffs_x,
            'coeffs_y': coeffs_y,
            'coeffs_z': coeffs_z
        }
        
        return trajectory_data
    
    def plot_trajectory(self, show_velocity_acceleration=True):
        """绘制轨迹图"""
        trajectory = self.trajectory
        
        if show_velocity_acceleration:
            fig, axes = plt.subplots(3, 3, figsize=(10, 10))
        else:
            fig, axes = plt.subplots(3, 1, figsize=(12, 12))
        
        # 时间数组
        t = trajectory['time']
        
        # 提取数据
        x = trajectory['positions'][:, 0]
        y = trajectory['positions'][:, 1]
        z = trajectory['positions'][:, 2]
        
        vx = trajectory['velocities'][:, 0]
        vy = trajectory['velocities'][:, 1]
        vz = trajectory['velocities'][:, 2]
        
        ax = trajectory['accelerations'][:, 0]
        ay = trajectory['accelerations'][:, 1]
        az = trajectory['accelerations'][:, 2]
        
        # 原始路径点的时间
        t_points = trajectory['time_points']
        x_points = self.path_points[:, 0]
        y_points = self.path_points[:, 1]
        z_points = self.path_points[:, 2]
        
        if not show_velocity_acceleration:
            # 只绘制位置图
            axes[0].plot(t, x, 'b-', linewidth=2, label='Trajectory')
            axes[0].plot(t_points, x_points, 'ro', markersize=8, label='Path Points')
            axes[0].set_xlabel('Time (s)')
            axes[0].set_ylabel('X (m)')
            axes[0].set_title('X Position vs Time')
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()
            
            axes[1].plot(t, y, 'g-', linewidth=2, label='Trajectory')
            axes[1].plot(t_points, y_points, 'ro', markersize=8, label='Path Points')
            axes[1].set_xlabel('Time (s)')
            axes[1].set_ylabel('Y (m)')
            axes[1].set_title('Y Position vs Time')
            axes[1].grid(True, alpha=0.3)
            axes[1].legend()
            
            axes[2].plot(t, z, 'r-', linewidth=2, label='Trajectory')
            axes[2].plot(t_points, z_points, 'ro', markersize=8, label='Path Points')
            axes[2].set_xlabel('Time (s)')
            axes[2].set_ylabel('Z (m)')
            axes[2].set_title('Z Position vs Time')
            axes[2].grid(True, alpha=0.3)
            axes[2].legend()
            
        else:
            # 绘制位置、速度、加速度、加加速度
            # 第一行：位置
            axes[0, 0].plot(t, x, 'b-', linewidth=2)
            axes[0, 0].plot(t_points, x_points, 'ro', markersize=8)
            axes[0, 0].set_ylabel('X (m)')
            axes[0, 0].set_title('Position X')
            axes[0, 0].grid(True, alpha=0.3)
            
            axes[0, 1].plot(t, y, 'g-', linewidth=2)
            axes[0, 1].plot(t_points, y_points, 'ro', markersize=8)
            axes[0, 1].set_ylabel('Y (m)')
            axes[0, 1].set_title('Position Y')
            axes[0, 1].grid(True, alpha=0.3)
            
            axes[0, 2].plot(t, z, 'r-', linewidth=2)
            axes[0, 2].plot(t_points, z_points, 'ro', markersize=8)
            axes[0, 2].set_ylabel('Z (m)')
            axes[0, 2].set_title('Position Z')
            axes[0, 2].grid(True, alpha=0.3)
            
            # 第二行：速度
            axes[1, 0].plot(t, vx, 'b-', linewidth=2)
            axes[1, 0].set_ylabel('Vx (m/s)')
            axes[1, 0].set_title('Velocity X')
            axes[1, 0].grid(True, alpha=0.3)
            
            axes[1, 1].plot(t, vy, 'g-', linewidth=2)
            axes[1, 1].set_ylabel('Vy (m/s)')
            axes[1, 1].set_title('Velocity Y')
            axes[1, 1].grid(True, alpha=0.3)
            
            axes[1, 2].plot(t, vz, 'r-', linewidth=2)
            axes[1, 2].set_ylabel('Vz (m/s)')
            axes[1, 2].set_title('Velocity Z')
            axes[1, 2].grid(True, alpha=0.3)
            
            # 第三行：加速度
            axes[2, 0].plot(t, ax, 'b-', linewidth=2)
            axes[2, 0].set_ylabel('Ax (m/s²)')
            axes[2, 0].set_title('Acceleration X')
            axes[2, 0].grid(True, alpha=0.3)
            
            axes[2, 1].plot(t, ay, 'g-', linewidth=2)
            axes[2, 1].set_ylabel('Ay (m/s²)')
            axes[2, 1].set_title('Acceleration Y')
            axes[2, 1].grid(True, alpha=0.3)
            
            axes[2, 2].plot(t, az, 'r-', linewidth=2)
            axes[2, 2].set_ylabel('Az (m/s²)')
            axes[2, 2].set_title('Acceleration Z')
            axes[2, 2].grid(True, alpha=0.3)
            
        plt.tight_layout()
        plt.show()
    
    def plot_3d_trajectory(self):
        """绘制3D轨迹"""
        fig = plt.figure(figsize=(12, 4))
        ax = fig.add_subplot(111, projection='3d')
        
        # 轨迹线
        x = self.trajectory['positions'][:, 0]
        y = self.trajectory['positions'][:, 1]
        z = self.trajectory['positions'][:, 2]
        
        # 路径点
        x_points = self.path_points[:, 0]
        y_points = self.path_points[:, 1]
        z_points = self.path_points[:, 2]
        
        # 绘制轨迹
        ax.plot(x, y, z, 'b-', linewidth=2, label='Smooth Trajectory', alpha=0.8)
        
        # 绘制原始A*路径
        ax.plot(x_points, y_points, z_points, 'r--', linewidth=1, label='A* Path Points', alpha=0.6)
        
        # 绘制路径点
        ax.scatter(x_points, y_points, z_points, 
                  c='red', s=30, marker='o', label='Waypoints', zorder=5)
        
        # 起点和终点特殊标记
        ax.scatter(x_points[0], y_points[0], z_points[0], 
                  c='green', s=100, marker='^', label='Start', zorder=6)
        ax.scatter(x_points[-1], y_points[-1], z_points[-1], 
                  c='orange', s=100, marker='v', label='Goal', zorder=6)
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('3D Smooth Trajectory (Quintic Polynomial)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 设置等比例
        self._set_axes_equal(ax)
        
        plt.tight_layout()
        plt.show()
    
    def _set_axes_equal(self, ax):
        """设置3D坐标轴等比例"""
        x_limits = ax.get_xlim3d()
        y_limits = ax.get_ylim3d()
        z_limits = ax.get_zlim3d()
        
        x_range = abs(x_limits[1] - x_limits[0])
        y_range = abs(y_limits[1] - y_limits[0])
        z_range = abs(z_limits[1] - z_limits[0])
        
        max_range = max(x_range, y_range, z_range) / 2.0
        
        mid_x = (x_limits[0] + x_limits[1]) * 0.5
        mid_y = (y_limits[0] + y_limits[1]) * 0.5
        mid_z = (z_limits[0] + z_limits[1]) * 0.5
        
        ax.set_xlim3d([mid_x - max_range, mid_x + max_range])
        ax.set_ylim3d([mid_y - max_range, mid_y + max_range])
        ax.set_zlim3d([mid_z - max_range, mid_z + max_range])
    
    def get_max_deviation(self):
        """计算最大位置偏差"""
        max_dev = 0
        dev_points = []
        
        for i, point in enumerate(self.path_points):
            # 找到最近的时间点
            t = self.time_points[i]
            idx = np.argmin(np.abs(self.trajectory['time'] - t))
            traj_point = self.trajectory['positions'][idx]
            
            # 计算偏差
            deviation = np.linalg.norm(traj_point - point)
            max_dev = max(max_dev, deviation)
            dev_points.append(deviation)
        
        return max_dev, dev_points
    
    def analyze_trajectory(self):
        """分析轨迹质量"""
        # 计算速度统计
        velocities = self.trajectory['velocities']
        speeds = np.linalg.norm(velocities, axis=1)
        
        # 计算加速度统计
        accelerations = self.trajectory['accelerations']
        acc_magnitudes = np.linalg.norm(accelerations, axis=1)
        
        # 计算加加速度统计
        jerks = self.trajectory['jerks']
        jerk_magnitudes = np.linalg.norm(jerks, axis=1)
        
        return {
            'max_speed': np.max(speeds),
            'avg_speed': np.mean(speeds),
            'max_acceleration': np.max(acc_magnitudes),
            'avg_acceleration': np.mean(acc_magnitudes),
            'max_jerk': np.max(jerk_magnitudes),
            'avg_jerk': np.mean(jerk_magnitudes)
        }
    
    def print_summary(self):
        """打印轨迹信息摘要"""
        max_dev, dev_points = self.get_max_deviation()
        analysis = self.analyze_trajectory()
        
        print("=" * 60)
        print("SMOOTH TRAJECTORY GENERATION SUMMARY")
        print("=" * 60)
        print(f"Polynomial order: {self.poly_order} (Quintic)")
        print(f"Number of path points: {len(self.path_points)}")
        print(f"Number of segments: {len(self.segment_lengths)}")
        print(f"Total path length: {sum(self.segment_lengths):.3f} m")
        print(f"Total time: {self.time_points[-1]:.3f} s")
        print(f"Average speed: {analysis['avg_speed']:.3f} m/s")
        print(f"Maximum speed: {analysis['max_speed']:.3f} m/s")
        print(f"Maximum acceleration: {analysis['max_acceleration']:.3f} m/s²")
        print(f"Maximum jerk: {analysis['max_jerk']:.3f} m/s³")
        print(f"Maximum deviation from path points: {max_dev:.4f} m")
        print(f"Allowable deviation: 0.1 m")
        
        if max_dev <= 0.1:
            print("✓ Deviation requirement SATISFIED")
        else:
            print("✗ Deviation requirement NOT satisfied")
        
        print("\nSpeed and acceleration are continuous at all waypoints.")
        print("=" * 60)