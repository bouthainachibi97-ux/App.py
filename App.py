import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

SPEED_OF_LIGHT = 3.0e8  # m/s

st.set_page_config(
    page_title="Distributed Drone Radar - Expert Tracking Prototype",
    layout="wide",
)
st.title("Expert Prototype: Drone-Distributed Radar Geometry, GDOP, and Kalman Tracking")
st.caption(
    "Models TOA range measurements, geometric dilution of precision (GDOP), "
    "snapshot grid least-squares, and a 2D constant-velocity Kalman filter."
)

# Sidebar controls
st.sidebar.header("Scenario & Timing")
area_size = st.sidebar.slider("Area size (m)", 50, 400, 150, step=10)
num_steps = st.sidebar.slider("Time steps", 15, 100, 40, step=5)
dt = st.sidebar.slider("Step interval dt (s)", 0.05, 1.0, 0.25, step=0.05)
target_speed = st.sidebar.slider("Target speed (m/s)", 1.0, 25.0, 8.0, step=0.5)

st.sidebar.header("RF / Range Noise Model")
base_noise_m = st.sidebar.slider("Base range noise std dev (m)", 0.1, 10.0, 1.5, step=0.1)
range_scaling = st.sidebar.slider(
    "Range-dependent noise factor", 0.0, 0.05, 0.01, step=0.005
)
grid_res = st.sidebar.slider("Localization grid resolution", 25, 70, 40, step=5)

st.sidebar.header("Target Trajectory")
trajectory_type = st.sidebar.selectbox(
    "Trajectory shape",
    ["Diagonal Sweep", "Circular Orbit", "Sinusoidal Wave"],
)

st.sidebar.header("Node Geometry & Swarm Motion")
layout_a_name = st.sidebar.selectbox(
    "Primary node layout (Layout A)",
    [
        "Perimeter Spread (Low GDOP)",
        "Clustered Corner (High GDOP)",
        "Nearly Collinear (Ill-Conditioned)",
    ],
    index=0,
)

compare_layouts = st.sidebar.checkbox("Compare Layout B", value=True)
layout_b_name = st.sidebar.selectbox(
    "Comparison node layout (Layout B)",
    [
        "Clustered Corner (High GDOP)",
        "Nearly Collinear (Ill-Conditioned)",
        "Perimeter Spread (Low GDOP)",
    ],
    index=0,
    disabled=not compare_layouts,
)

moving_nodes = st.sidebar.checkbox("Enable drone node motion", value=True)
node_speed = st.sidebar.slider(
    "Max node drift speed (m/s)",
    0.0,
    10.0,
    2.5,
    step=0.5,
    disabled=not moving_nodes,
)

use_kf = st.sidebar.checkbox("Apply 2D Constant-Velocity Kalman Filter", value=True)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42)


def get_base_nodes(name: str, size: float) -> np.ndarray:
    if name == "Perimeter Spread (Low GDOP)":
        return np.array(
            [
                [0.10 * size, 0.10 * size],
                [0.90 * size, 0.12 * size],
                [0.88 * size, 0.90 * size],
                [0.12 * size, 0.88 * size],
                [0.50 * size, 0.08 * size],
            ]
        )
    if name == "Clustered Corner (High GDOP)":
        return np.array(
            [
                [0.10 * size, 0.10 * size],
                [0.16 * size, 0.11 * size],
                [0.11 * size, 0.17 * size],
                [0.17 * size, 0.16 * size],
                [0.14 * size, 0.13 * size],
            ]
        )
    return np.array(
        [
            [0.15 * size, 0.20 * size],
            [0.32 * size, 0.31 * size],
            [0.49 * size, 0.42 * size],
            [0.66 * size, 0.53 * size],
            [0.83 * size, 0.64 * size],
        ]
    )


def build_node_trajectories(
    base_nodes: np.ndarray, steps: int, step_dt: float, max_spd: float, size: float
) -> np.ndarray:
    trajs = np.repeat(base_nodes[None, :, :], steps, axis=0)
    if not moving_nodes or max_spd == 0.0:
        return trajs

    n_nodes = len(base_nodes)
    phases = np.linspace(0.0, 2.0 * np.pi, n_nodes, endpoint=False)
    for k in range(1, steps):
        t_elapsed = k * step_dt
        # Smooth bounded velocity-like harmonic motion
        vx = max_spd * np.cos(0.7 * t_elapsed + phases)
        vy = max_spd * np.sin(0.7 * t_elapsed + phases * 0.5)
        next_pos = trajs[k - 1] + np.column_stack([vx * step_dt, vy * step_dt])
        trajs[k] = np.clip(next_pos, 0.0, size)
    return trajs


def build_target_trajectory(
    traj_name: str, steps: int, step_dt: float, speed: float, size: float
) -> np.ndarray:
    total_dist = speed * max(1, steps - 1) * step_dt
    s = np.linspace(0.0, 1.0, steps)
    if traj_name == "Diagonal Sweep":
        span = min(total_dist / np.sqrt(2.0), 0.70 * size)
        x0, y0 = 0.15 * size, 0.15 * size
        tx = np.clip(x0 + span * s, 0.0, size)
        ty = np.clip(y0 + span * s, 0.0, size)
    elif traj_name == "Circular Orbit":
        cx, cy = 0.50 * size, 0.50 * size
        radius = min(0.28 * size, max(0.05 * size, total_dist / (2.0 * np.pi)))
        angles = np.linspace(0.0, 2.0 * np.pi, steps)
        tx = cx + radius * np.cos(angles)
        ty = cy + radius * np.sin(angles)
    else:
        span_x = min(total_dist, 0.72 * size)
        x0 = 0.14 * size
        tx = np.clip(x0 + span_x * s, 0.0, size)
        ty = np.clip(0.50 * size + 0.22 * size * np.sin(2.0 * np.pi * s), 0.0, size)
    return np.column_stack([tx, ty])


def compute_gdop(target_xy: np.ndarray, nodes_xy: np.ndarray) -> float:
    # Jacobian H of range measurements r_i = ||p - n_i|| w.r.t. p = [x, y]
    diffs = target_xy[None, :] - nodes_xy  # (N, 2)
    ranges = np.linalg.norm(diffs, axis=1, keepdims=True)
    ranges = np.maximum(ranges, 1e-6)
    H = diffs / ranges  # unit line-of-sight vectors, shape (N, 2)
    hth = H.T @ H + 1e-9 * np.eye(2)
    cov_factor = np.linalg.inv(hth)
    return float(np.sqrt(np.trace(cov_factor)))


def kalman_filter_2d(
    meas_xy: np.ndarray, step_dt: float, meas_std: float, proc_accel_std: float = 1.5
) -> np.ndarray:
    # State x = [px, py, vx, vy]^T
    steps = len(meas_xy)
    F = np.array(
        [
            [1.0, 0.0, step_dt, 0.0],
            [0.0, 1.0, 0.0, step_dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    H = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    )
    q = proc_accel_std**2
    dt2 = step_dt**2
    dt3 = step_dt**3
    dt4 = step_dt**4
    Q = q * np.array(
        [
            [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
            [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
            [0.5 * dt3, 0.0, dt2, 0.0],
            [0.0, 0.5 * dt3, 0.0, dt2],
        ]
    )
    r_var = max(meas_std**2, 1e-4)
    R = r_var * np.eye(2)

    init_vx = (meas_xy[1, 0] - meas_xy[0, 0]) / step_dt if steps > 1 else 0.0
    init_vy = (meas_xy[1, 1] - meas_xy[0, 1]) / step_dt if steps > 1 else 0.0
    x_hat = np.array([meas_xy[0, 0], meas_xy[0, 1], init_vx, init_vy])
    P = np.diag([r_var, r_var, 25.0, 25.0])

    filtered = np.zeros((steps, 2))
    I4 = np.eye(4)

    for k in range(steps):
        if k > 0:
            x_hat = F @ x_hat
            P = F @ P @ F.T + Q
        innov = meas_xy[k] - (H @ x_hat)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x_hat = x_hat + K @ innov
        P = (I4 - K @ H) @ P
        filtered[k] = x_hat[:2]

    return filtered


def simulate_layout(
    target_path: np.ndarray,
    node_trajs: np.ndarray,
    grid_pts: np.ndarray,
    step_dt: float,
    base_sigma: float,
    range_factor: float,
    apply_kf: bool,
    rng_obj: np.random.Generator,
) -> dict:
    steps = len(target_path)
    raw_est = np.zeros_like(target_path)
    gdop_vals = np.zeros(steps)
    toa_means_us = np.zeros(steps)

    for k in range(steps):
        nodes_k = node_trajs[k]
        true_ranges = np.linalg.norm(nodes_k - target_path[k], axis=1)
        # One-way TOA in microseconds for physical telemetry insight
        toa_means_us[k] = float(np.mean(true_ranges / SPEED_OF_LIGHT) * 1e6)

        # Range-dependent noise standard deviation
        sigmas_k = base_sigma * (1.0 + range_factor * true_ranges)
        noisy_ranges = np.maximum(
            0.0, true_ranges + rng_obj.normal(0.0, sigmas_k)
        )

        pred_grid_ranges = np.linalg.norm(grid_pts[:, None, :] - nodes_k[None, :, :], axis=2)
        weights = 1.0 / (sigmas_k[None, :] ** 2)
        cost = np.sum(weights * ((pred_grid_ranges - noisy_ranges[None, :]) ** 2), axis=1)
        raw_est[k] = grid_pts[int(np.argmin(cost))]
        gdop_vals[k] = compute_gdop(target_path[k], nodes_k)

    raw_err = np.linalg.norm(raw_est - target_path, axis=1)
    if apply_kf:
        active_est = kalman_filter_2d(raw_est, step_dt, meas_std=max(base_sigma, 0.5))
    else:
        active_est = raw_est
    active_err = np.linalg.norm(active_est - target_path, axis=1)

    return {
        "raw_est": raw_est,
        "active_est": active_est,
        "raw_err": raw_err,
        "active_err": active_err,
        "gdop": gdop_vals,
        "toa_us": toa_means_us,
    }


true_path = build_target_trajectory(
    trajectory_type, num_steps, dt, target_speed, float(area_size)
)

gx = np.linspace(0.0, float(area_size), grid_res)
gy = np.linspace(0.0, float(area_size), grid_res)
XX, YY = np.meshgrid(gx, gy)
grid_pts = np.column_stack([XX.ravel(), YY.ravel()])

nodes_a_traj = build_node_trajectories(
    get_base_nodes(layout_a_name, float(area_size)),
    num_steps,
    dt,
    node_speed,
    float(area_size),
)
res_a = simulate_layout(
    true_path,
    nodes_a_traj,
    grid_pts,
    dt,
    base_noise_m,
    range_scaling,
    use_kf,
    np.random.default_rng(int(seed)),
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Layout A Mean Error", f"{np.mean(res_a['active_err']):.2f} m")
m2.metric("Layout A RMSE", f"{np.sqrt(np.mean(res_a['active_err'] ** 2)):.2f} m")
m3.metric("Layout A Mean GDOP", f"{np.mean(res_a['gdop']):.2f}")
m4.metric("Mean TOA", f"{np.mean(res_a['toa_us']):.3f} us")

if compare_layouts:
    nodes_b_traj = build_node_trajectories(
        get_base_nodes(layout_b_name, float(area_size)),
        num_steps,
        dt,
        node_speed,
        float(area_size),
    )
    res_b = simulate_layout(
        true_path,
        nodes_b_traj,
        grid_pts,
        dt,
        base_noise_m,
        range_scaling,
        use_kf,
        np.random.default_rng(int(seed)),
    )
    b1, b2, b3 = st.columns(3)
    b1.metric("Layout B Mean Error", f"{np.mean(res_b['active_err']):.2f} m")
    b2.metric("Layout B RMSE", f"{np.sqrt(np.mean(res_b['active_err'] ** 2)):.2f} m")
    b3.metric("Layout B Mean GDOP", f"{np.mean(res_b['gdop']):.2f}")

col_left, col_right = st.columns(2)

with col_left:
    fig1, ax1 = plt.subplots(figsize=(6.8, 5.6))
    ax1.plot(true_path[:, 0], true_path[:, 1], "r-o", markersize=3.5, label="True Target Path")
    ax1.plot(
        res_a["active_est"][:, 0],
        res_a["active_est"][:, 1],
        "b--x",
        markersize=4,
        label="Layout A Track",
    )
    ax1.scatter(
        nodes_a_traj[0, :, 0],
        nodes_a_traj[0, :, 1],
        c="blue",
        s=75,
        marker="^",
        label="Nodes A (t=0)",
    )
    if compare_layouts:
        ax1.plot(
            res_b["active_est"][:, 0],
            res_b["active_est"][:, 1],
            "g:s",
            markersize=4,
            label="Layout B Track",
        )
        ax1.scatter(
            nodes_b_traj[0, :, 0],
            nodes_b_traj[0, :, 1],
            c="green",
            s=75,
            marker="D",
            label="Nodes B (t=0)",
        )
    ax1.set_xlim(0, area_size)
    ax1.set_ylim(0, area_size)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_title("2D Trajectory & Initial Node Geometry")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(True, alpha=0.25)
    st.pyplot(fig1)

with col_right:
    fig2, ax2 = plt.subplots(figsize=(6.8, 5.6))
    time_axis = np.arange(num_steps) * dt
    ax2.plot(
        time_axis,
        res_a["active_err"],
        "b-o",
        markersize=3.5,
        label=f"Layout A Error (mean {np.mean(res_a['active_err']):.2f} m)",
    )
    if use_kf:
        ax2.plot(
            time_axis,
            res_a["raw_err"],
            "b--",
            alpha=0.45,
            label="Layout A Raw LS Error",
        )
    if compare_layouts:
        ax2.plot(
            time_axis,
            res_b["active_err"],
            "g-s",
            markersize=3.5,
            label=f"Layout B Error (mean {np.mean(res_b['active_err']):.2f} m)",
        )
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Position Error (m)")
    ax2.set_title("Tracking Error Over Time")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best", fontsize=8)
    st.pyplot(fig2)

# GDOP profile over time
fig3, ax3 = plt.subplots(figsize=(13.6, 3.4))
time_axis = np.arange(num_steps) * dt
ax3.plot(time_axis, res_a["gdop"], "b-", linewidth=1.8, label="Layout A GDOP")
if compare_layouts:
    ax3.plot(time_axis, res_b["gdop"], "g--", linewidth=1.8, label="Layout B GDOP")
ax3.set_xlabel("Time (s)")
ax3.set_ylabel("GDOP")
ax3.set_title("Geometric Dilution of Precision (Lower = Better Geometry)")
ax3.grid(True, alpha=0.3)
ax3.legend(loc="best")
st.pyplot(fig3)

# Exportable CSV telemetry log
header = (
    "step,time_s,true_x,true_y,"
    "est_a_x,est_a_y,err_a_m,gdop_a,mean_toa_a_us"
)
if compare_layouts:
    header += ",est_b_x,est_b_y,err_b_m,gdop_b,mean_toa_b_us"

csv_rows = [header]
for k in range(num_steps):
    t_sec = k * dt
    line = (
        f"{k + 1},{t_sec:.3f},{true_path[k, 0]:.3f},{true_path[k, 1]:.3f},"
        f"{res_a['active_est'][k, 0]:.3f},{res_a['active_est'][k, 1]:.3f},"
        f"{res_a['active_err'][k]:.3f},{res_a['gdop'][k]:.3f},{res_a['toa_us'][k]:.4f}"
    )
    if compare_layouts:
        line += (
            f",{res_b['active_est'][k, 0]:.3f},{res_b['active_est'][k, 1]:.3f},"
            f"{res_b['active_err'][k]:.3f},{res_b['gdop'][k]:.3f},{res_b['toa_us'][k]:.4f}"
        )
    csv_rows.append(line)

st.download_button(
    label="Download Simulation Telemetry (CSV)",
    data="\n".join(csv_rows),
    file_name="distributed_radar_tracking.csv",
    mime="text/csv",
)
