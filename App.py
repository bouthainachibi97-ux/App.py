import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

SPEED_OF_LIGHT = 3.0e8  # m/s
BOLTZMANN_K = 1.380649e-23  # J/K

st.set_page_config(
    page_title="Distributed Radar - Dual-Band & SNR Analysis",
    layout="wide",
)
st.title("Distributed Drone Radar: Low vs. High Frequency & SNR Impact")
st.caption(
    "Compares a lower RF band and a higher RF band through free-space path loss (FSPL), "
    "received SNR, range noise, and 2D target tracking error."
)

# Sidebar controls
st.sidebar.header("Scenario & Trajectory")
area_size = st.sidebar.slider("Area size (m)", 50, 400, 150, step=10)
num_steps = st.sidebar.slider("Time steps", 15, 100, 40, step=5)
dt = st.sidebar.slider("Step interval dt (s)", 0.05, 1.0, 0.25, step=0.05)
target_speed = st.sidebar.slider("Target speed (m/s)", 1.0, 25.0, 8.0, step=0.5)
trajectory_type = st.sidebar.selectbox(
    "Trajectory shape",
    ["Diagonal Sweep", "Circular Orbit", "Sinusoidal Wave"],
)

st.sidebar.header("Dual-Band RF & SNR Settings")
tx_power_dbm = st.sidebar.slider("Transmit power per node (dBm)", 0.0, 40.0, 20.0, step=1.0)
low_freq_ghz = st.sidebar.slider("Low frequency band (GHz)", 0.5, 5.0, 1.2, step=0.1)
high_freq_ghz = st.sidebar.slider("High frequency band (GHz)", 5.5, 30.0, 10.0, step=0.5)
noise_floor_dbm = st.sidebar.slider("Receiver noise floor (dBm)", -130.0, -70.0, -100.0, step=2.0)
ref_noise_std_m = st.sidebar.slider(
    "Range noise std at 20 dB SNR (m)", 0.1, 10.0, 1.5, step=0.1
)
grid_res = st.sidebar.slider("Localization grid resolution", 25, 65, 35, step=5)

st.sidebar.header("Node Geometry")
layout_name = st.sidebar.selectbox(
    "Node layout",
    [
        "Perimeter Spread",
        "Clustered Corner",
        "Nearly Collinear",
    ],
    index=0,
)
moving_nodes = st.sidebar.checkbox("Enable drone node motion", value=True)
node_speed = st.sidebar.slider(
    "Max node drift speed (m/s)",
    0.0,
    10.0,
    2.0,
    step=0.5,
    disabled=not moving_nodes,
)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42)


def get_base_nodes(name: str, size: float) -> np.ndarray:
    if name == "Perimeter Spread":
        return np.array(
            [
                [0.10 * size, 0.10 * size],
                [0.90 * size, 0.12 * size],
                [0.88 * size, 0.90 * size],
                [0.12 * size, 0.88 * size],
                [0.50 * size, 0.08 * size],
            ]
        )
    if name == "Clustered Corner":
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
        vx = max_spd * np.cos(0.7 * t_elapsed + phases)
        vy = max_spd * np.sin(0.7 * t_elapsed + phases * 0.5)
        trajs[k] = np.clip(
            trajs[k - 1] + np.column_stack([vx * step_dt, vy * step_dt]), 0.0, size
        )
    return trajs


def build_target_trajectory(
    traj_name: str, steps: int, step_dt: float, speed: float, size: float
) -> np.ndarray:
    total_dist = speed * max(1, steps - 1) * step_dt
    s = np.linspace(0.0, 1.0, steps)
    if traj_name == "Diagonal Sweep":
        span = min(total_dist / np.sqrt(2.0), 0.70 * size)
        tx = np.clip(0.15 * size + span * s, 0.0, size)
        ty = np.clip(0.15 * size + span * s, 0.0, size)
    elif traj_name == "Circular Orbit":
        cx, cy = 0.50 * size, 0.50 * size
        radius = min(0.28 * size, max(0.05 * size, total_dist / (2.0 * np.pi)))
        angles = np.linspace(0.0, 2.0 * np.pi, steps)
        tx = cx + radius * np.cos(angles)
        ty = cy + radius * np.sin(angles)
    else:
        span_x = min(total_dist, 0.72 * size)
        tx = np.clip(0.14 * size + span_x * s, 0.0, size)
        ty = np.clip(0.50 * size + 0.22 * size * np.sin(2.0 * np.pi * s), 0.0, size)
    return np.column_stack([tx, ty])


def compute_snr_db_and_sigma(
    ranges_m: np.ndarray,
    freq_hz: float,
    tx_dbm: float,
    noise_dbm: float,
    ref_sigma_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    # Two-way / round-trip range loss factor scaled to keep values tractable in simulation
    safe_r = np.maximum(ranges_m, 1.0)
    wavelength = SPEED_OF_LIGHT / freq_hz
    # Free-space attenuation proportional to (4*pi*r / lambda)^2
    fspl_linear = ((4.0 * np.pi * safe_r) / wavelength) ** 2
    fspl_db = 10.0 * np.log10(fspl_linear)
    rx_power_dbm = tx_dbm - fspl_db
    snr_db = rx_power_dbm - noise_dbm
    snr_linear = np.maximum(10.0 ** (snr_db / 10.0), 1e-3)
    # Reference SNR = 20 dB (linear = 100)
    ref_snr_linear = 100.0
    sigma_m = np.clip(
        ref_sigma_m * np.sqrt(ref_snr_linear / snr_linear), 0.05, 50.0
    )
    return snr_db, sigma_m


def simulate_band(
    target_path: np.ndarray,
    node_trajs: np.ndarray,
    grid_pts: np.ndarray,
    freq_ghz: float,
    tx_dbm: float,
    noise_dbm: float,
    ref_sigma_m: float,
    rng_obj: np.random.Generator,
) -> dict:
    steps = len(target_path)
    freq_hz = freq_ghz * 1e9
    est_path = np.zeros_like(target_path)
    errors = np.zeros(steps)
    mean_snr_db = np.zeros(steps)
    mean_sigma_m = np.zeros(steps)

    for k in range(steps):
        nodes_k = node_trajs[k]
        true_ranges = np.linalg.norm(nodes_k - target_path[k], axis=1)
        snr_db_k, sigmas_k = compute_snr_db_and_sigma(
            true_ranges, freq_hz, tx_dbm, noise_dbm, ref_sigma_m
        )
        mean_snr_db[k] = float(np.mean(snr_db_k))
        mean_sigma_m[k] = float(np.mean(sigmas_k))

        noisy_ranges = np.maximum(
            0.0, true_ranges + rng_obj.normal(0.0, sigmas_k)
        )
        pred_ranges = np.linalg.norm(
            grid_pts[:, None, :] - nodes_k[None, :, :], axis=2
        )
        weights = 1.0 / (sigmas_k[None, :] ** 2)
        cost = np.sum(weights * ((pred_ranges - noisy_ranges[None, :]) ** 2), axis=1)
        est_path[k] = grid_pts[int(np.argmin(cost))]
        errors[k] = float(np.linalg.norm(est_path[k] - target_path[k]))

    return {
        "est_path": est_path,
        "errors": errors,
        "mean_snr_db": mean_snr_db,
        "mean_sigma_m": mean_sigma_m,
    }


true_path = build_target_trajectory(
    trajectory_type, num_steps, dt, target_speed, float(area_size)
)
node_trajs = build_node_trajectories(
    get_base_nodes(layout_name, float(area_size)),
    num_steps,
    dt,
    node_speed,
    float(area_size),
)

gx = np.linspace(0.0, float(area_size), grid_res)
gy = np.linspace(0.0, float(area_size), grid_res)
XX, YY = np.meshgrid(gx, gy)
grid_pts = np.column_stack([XX.ravel(), YY.ravel()])

low_res = simulate_band(
    true_path,
    node_trajs,
    grid_pts,
    low_freq_ghz,
    tx_power_dbm,
    noise_floor_dbm,
    ref_noise_std_m,
    np.random.default_rng(int(seed)),
)
high_res = simulate_band(
    true_path,
    node_trajs,
    grid_pts,
    high_freq_ghz,
    tx_power_dbm,
    noise_floor_dbm,
    ref_noise_std_m,
    np.random.default_rng(int(seed) + 1),
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Low Band ({low_freq_ghz} GHz) Mean Err", f"{np.mean(low_res['errors']):.2f} m")
c2.metric(f"Low Band Mean SNR", f"{np.mean(low_res['mean_snr_db']):.1f} dB")
c3.metric(f"High Band ({high_freq_ghz} GHz) Mean Err", f"{np.mean(high_res['errors']):.2f} m")
c4.metric(f"High Band Mean SNR", f"{np.mean(high_res['mean_snr_db']):.1f} dB")

col1, col2 = st.columns(2)
time_axis = np.arange(num_steps) * dt

with col1:
    fig1, ax1 = plt.subplots(figsize=(6.8, 5.2))
    ax1.plot(true_path[:, 0], true_path[:, 1], "r-o", markersize=3.5, label="True Path")
    ax1.plot(
        low_res["est_path"][:, 0],
        low_res["est_path"][:, 1],
        "b--x",
        markersize=4,
        label=f"Low Band ({low_freq_ghz} GHz)",
    )
    ax1.plot(
        high_res["est_path"][:, 0],
        high_res["est_path"][:, 1],
        "m:s",
        markersize=4,
        label=f"High Band ({high_freq_ghz} GHz)",
    )
    ax1.scatter(
        node_trajs[0, :, 0],
        node_trajs[0, :, 1],
        c="black",
        s=80,
        marker="^",
        label="Nodes (t=0)",
    )
    ax1.set_xlim(0, area_size)
    ax1.set_ylim(0, area_size)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_title("Estimated Trajectories Across Frequency Bands")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(True, alpha=0.25)
    st.pyplot(fig1)

with col2:
    fig2, ax2 = plt.subplots(figsize=(6.8, 5.2))
    ax2.plot(
        time_axis,
        low_res["errors"],
        "b-o",
        markersize=3.5,
        label=f"Low Band Error (mean {np.mean(low_res['errors']):.2f} m)",
    )
    ax2.plot(
        time_axis,
        high_res["errors"],
        "m-s",
        markersize=3.5,
        label=f"High Band Error (mean {np.mean(high_res['errors']):.2f} m)",
    )
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Tracking Error (m)")
    ax2.set_title("Tracking Error Over Time")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best", fontsize=8)
    st.pyplot(fig2)

fig3, ax3 = plt.subplots(figsize=(13.6, 3.3))
ax3.plot(time_axis, low_res["mean_snr_db"], "b-", label=f"Low Band Mean SNR ({low_freq_ghz} GHz)")
ax3.plot(time_axis, high_res["mean_snr_db"], "m--", label=f"High Band Mean SNR ({high_freq_ghz} GHz)")
ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Mean SNR (dB)")
ax3.set_title("Mean SNR Across Active Nodes Over Time")
ax3.grid(True, alpha=0.3)
ax3.legend(loc="best")
st.pyplot(fig3)
