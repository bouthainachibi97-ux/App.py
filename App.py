import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

st.set_page_config(page_title="Distributed Radar - Target Tracking", layout="wide")
st.title("Preliminary Simulation: Moving Target Tracking and Error Over Time")
st.caption(
    "Tests how antenna node geometry and distance measurement noise affect tracking accuracy along a trajectory."
)

# Sidebar controls
st.sidebar.header("Scene and Time Settings")
area_size = st.sidebar.slider("Area size (m)", 50, 300, 100, step=10)
num_steps = st.sidebar.slider("Time steps", 10, 80, 30, step=5)
noise_std = st.sidebar.slider(
    "Distance noise std dev (m)", 0.0, 10.0, 2.0, step=0.5
)
grid_res = st.sidebar.slider("Search grid resolution", 20, 70, 35, step=5)

st.sidebar.header("Target Trajectory")
trajectory_type = st.sidebar.selectbox(
    "Select trajectory",
    [
        "Diagonal Line",
        "Circular Path",
        "Sinusoidal Path",
    ],
)

st.sidebar.header("Node Geometry")
preset = st.sidebar.selectbox(
    "Select node layout",
    [
        "Spread Around Area (Good Geometry)",
        "Clustered in One Corner",
        "Nearly Collinear",
    ],
)

if preset == "Spread Around Area (Good Geometry)":
    nodes = np.array(
        [
            [0.10 * area_size, 0.10 * area_size],
            [0.90 * area_size, 0.15 * area_size],
            [0.85 * area_size, 0.90 * area_size],
            [0.15 * area_size, 0.85 * area_size],
        ]
    )
elif preset == "Clustered in One Corner":
    nodes = np.array(
        [
            [0.10 * area_size, 0.10 * area_size],
            [0.18 * area_size, 0.12 * area_size],
            [0.12 * area_size, 0.20 * area_size],
            [0.20 * area_size, 0.19 * area_size],
        ]
    )
else:
    nodes = np.array(
        [
            [0.15 * area_size, 0.20 * area_size],
            [0.35 * area_size, 0.34 * area_size],
            [0.55 * area_size, 0.48 * area_size],
            [0.75 * area_size, 0.62 * area_size],
        ]
    )

seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42)
rng = np.random.default_rng(int(seed))

# Generate true target trajectory over time
t_vals = np.linspace(0.0, 1.0, num_steps)
if trajectory_type == "Diagonal Line":
    tx = area_size * (0.15 + 0.70 * t_vals)
    ty = area_size * (0.20 + 0.65 * t_vals)
elif trajectory_type == "Circular Path":
    cx, cy = 0.50 * area_size, 0.50 * area_size
    radius = 0.25 * area_size
    angles = np.linspace(0.0, 2.0 * np.pi, num_steps)
    tx = cx + radius * np.cos(angles)
    ty = cy + radius * np.sin(angles)
else:
    tx = area_size * (0.15 + 0.70 * t_vals)
    ty = area_size * (0.50 + 0.25 * np.sin(2.0 * np.pi * t_vals))

true_path = np.column_stack([tx, ty])

# Prepare search grid
gx = np.linspace(0, area_size, grid_res)
gy = np.linspace(0, area_size, grid_res)
XX, YY = np.meshgrid(gx, gy)
grid_pts = np.column_stack([XX.ravel(), YY.ravel()])  # (N_grid, 2)
pred_dists_grid = np.linalg.norm(grid_pts[:, None, :] - nodes[None, :, :], axis=2)  # (N_grid, N_nodes)

# Simulate measurement and localization at each time step
est_path = np.zeros_like(true_path)
tracking_errors = np.zeros(num_steps)

for k in range(num_steps):
    true_dists_k = np.linalg.norm(nodes - true_path[k], axis=1)
    noisy_dists_k = np.maximum(0.0, true_dists_k + rng.normal(0.0, noise_std, size=len(nodes)))
    cost_k = np.sum((pred_dists_grid - noisy_dists_k[None, :]) ** 2, axis=1)
    best_idx = int(np.argmin(cost_k))
    est_path[k] = grid_pts[best_idx]
    tracking_errors[k] = float(np.linalg.norm(est_path[k] - true_path[k]))

mean_err = float(np.mean(tracking_errors))
max_err = float(np.max(tracking_errors))
final_err = float(tracking_errors[-1])

# Summary metrics
c1, c2, c3 = st.columns(3)
c1.metric("Mean Tracking Error", f"{mean_err:.2f} m")
c2.metric("Max Tracking Error", f"{max_err:.2f} m")
c3.metric("Final Step Error", f"{final_err:.2f} m")

# Side-by-side plots: 2D trajectory + tracking error over time
left_col, right_col = st.columns(2)

with left_col:
    fig1, ax1 = plt.subplots(figsize=(6.5, 5.5))
    ax1.plot(true_path[:, 0], true_path[:, 1], "r-o", markersize=4, label="True Path")
    ax1.plot(est_path[:, 0], est_path[:, 1], "c--x", markersize=5, label="Estimated Path")
    ax1.scatter(nodes[:, 0], nodes[:, 1], c="black", s=95, marker="^", label="Sensor Nodes")
    for idx, (nx, ny) in enumerate(nodes, start=1):
        ax1.annotate(f"N{idx}", (nx, ny), textcoords="offset points", xytext=(6, 6), fontweight="bold")
    ax1.set_xlim(0, area_size)
    ax1.set_ylim(0, area_size)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_title("True vs. Estimated Trajectory")
    ax1.legend(loc="best")
    st.pyplot(fig1)

with right_col:
    fig2, ax2 = plt.subplots(figsize=(6.5, 5.5))
    steps = np.arange(1, num_steps + 1)
    ax2.plot(steps, tracking_errors, "b-o", markersize=4, label="Step Tracking Error")
    ax2.axhline(mean_err, color="orange", linestyle="--", label=f"Mean ({mean_err:.2f} m)")
    ax2.set_xlabel("Time Step")
    ax2.set_ylabel("Tracking Error (m)")
    ax2.set_title("Tracking Error Over Time")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")
    st.pyplot(fig2)
