import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

try:
    from scipy.optimize import least_squares

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

SPEED_OF_LIGHT = 3.0e8  # m/s
BOLTZMANN_K = 1.380649e-23  # J/K

st.set_page_config(
    page_title="Distributed Radar - Dual-Band & Fusion Analysis",
    layout="wide",
)
st.title("Distributed Drone Radar: Radar Equation, Bandwidth & Dual-Band Fusion")
st.caption(
    "Compares Low-Band, High-Band, and Weighted Dual-Band Fusion using two-way radar "
    "range loss (r^4), thermal noise from bandwidth, coarse grid + least_squares, and 2D tracking error."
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

st.sidebar.header("Dual-Band Radar & SNR Settings")
tx_power_dbm = st.sidebar.slider("Transmit power per node (dBm)", 0.0, 45.0, 25.0, step=1.0)
antenna_gain_dbi = st.sidebar.slider("Node antenna gain (dBi)", 0.0, 20.0, 6.0, step=0.5)
rcs_m2 = st.sidebar.slider("Target RCS (m^2)", 0.05, 10.0, 1.0, step=0.05)
noise_figure_db = st.sidebar.slider("Receiver noise figure (dB)", 1.0, 15.0, 5.0, step=0.5)
temp_k = st.sidebar.slider("System noise temp (K)", 200.0, 500.0, 290.0, step=10.0)

low_freq_ghz = st.sidebar.slider("Low frequency band (GHz)", 0.5, 5.0, 1.2, step=0.1)
low_bw_mhz = st.sidebar.slider("Low band bandwidth (MHz)", 5.0, 200.0, 25.0, step=5.0)

high_freq_ghz = st.sidebar.slider("High frequency band (GHz)", 5.5, 30.0, 10.0, step=0.5)
high_bw_mhz = st.sidebar.slider("High band bandwidth (MHz)", 50.0, 1500.0, 500.0, step=25.0)

range_scale = st.sidebar.slider(
    "Range noise calibration factor", 0.2, 5.0, 1.0, step=0.1
)
grid_res = st.sidebar.slider("Localization grid resolution", 20, 60, 30, step=5)

st.sidebar.header("Node Geometry")
layout_name = st.sidebar.selectbox(
    "Node layout",
    ["Perimeter Spread", "Clustered Corner", "Nearly Collinear"],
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


def compute_radar_snr_and_sigma(
    ranges_m: np.ndarray,
    freq_ghz: float,
    bw_mhz: float,
    tx_dbm: float,
    gain_dbi: float,
    rcs: float,
    nf_db: float,
    t_kelvin: float,
    sigma_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    # Monostatic/effective two-way radar equation: Pr = (Pt * G^2 * lambda^2 * sigma) / ((4*pi)^3 * r^4)
    safe_r = np.maximum(ranges_m, 1.0)
    freq_hz = freq_ghz * 1e9
    bw_hz = bw_mhz * 1e6
    wavelength = SPEED_OF_LIGHT / freq_hz

    pt_w = 10.0 ** ((tx_dbm - 30.0) / 10.0)
    gain_lin = 10.0 ** (gain_dbi / 10.0)
    nf_lin = 10.0 ** (nf_db / 10.0)

    pr_w = (pt_w * (gain_lin**2) * (wavelength**2) * rcs) / (
        ((4.0 * np.pi) ** 3) * (safe_r**4)
    )
    noise_w = BOLTZMANN_K * t_kelvin * bw_hz * nf_lin

    snr_lin = np.maximum(pr_w / noise_w, 1e-6)
    snr_db = 10.0 * np.log10(snr_lin)

    # Bandwidth-aware range noise model: scales inversely with BW and sqrt(SNR)
    ref_bw_hz = 100e6
    base_res_m = (SPEED_OF_LIGHT / (2.0 * bw_hz)) * (bw_hz / ref_bw_hz) ** 0.35
    sigma_m = np.clip(
        sigma_factor * base_res_m / np.sqrt(np.maximum(snr_lin, 1e-2)),
        0.05,
        80.0,
    )
    return snr_db, sigma_m


def solve_weighted_position(
    nodes_k: np.ndarray,
    ranges_meas: np.ndarray,
    sigmas: np.ndarray,
    grid_pts: np.ndarray,
    bounds_max: float,
) -> np.ndarray:
    weights = 1.0 / (sigmas**2)
    pred_grid = np.linalg.norm(grid_pts[:, None, :] - nodes_k[None, :, :], axis=2)
    cost_grid = np.sum(weights[None, :] * ((pred_grid - ranges_meas[None, :]) ** 2), axis=1)
    init_xy = grid_pts[int(np.argmin(cost_grid))]

    if not HAS_SCIPY:
        return init_xy

    inv_sigma = 1.0 / sigmas

    def residuals(xy: np.ndarray) -> np.ndarray:
        dists = np.linalg.norm(nodes_k - xy, axis=1)
        return inv_sigma * (dists - ranges_meas)

    res = least_squares(
        residuals,
        x0=init_xy,
        bounds=([0.0, 0.0], [bounds_max, bounds_max]),
        max_nfev=80,
    )
    return res.x


def simulate_dual_band_and_fusion(
    target_path: np.ndarray,
    node_trajs: np.ndarray,
    grid_pts: np.ndarray,
    bounds_max: float,
    rng_obj: np.random.Generator,
) -> dict:
    steps = len(target_path)

    def init_track() -> dict:
        return {
            "est_path": np.zeros_like(target_path),
            "errors": np.zeros(steps),
            "mean_snr_db": np.zeros(steps),
            "mean_sigma_m": np.zeros(steps),
        }

    low_out = init_track()
    high_out = init_track()
    fusion_out = init_track()

    for k in range(steps):
        nodes_k = node_trajs[k]
        true_ranges = np.linalg.norm(nodes_k - target_path[k], axis=1)

        snr_l, sig_l = compute_radar_snr_and_sigma(
            true_ranges,
            low_freq_ghz,
            low_bw_mhz,
            tx_power_dbm,
            antenna_gain_dbi,
            rcs_m2,
            noise_figure_db,
            temp_k,
            range_scale,
        )
        snr_h, sig_h = compute_radar_snr_and_sigma(
            true_ranges,
            high_freq_ghz,
            high_bw_mhz,
            tx_power_dbm,
            antenna_gain_dbi,
            rcs_m2,
            noise_figure_db,
            temp_k,
            range_scale,
        )

        meas_l = np.maximum(0.0, true_ranges + rng_obj.normal(0.0, sig_l))
        meas_h = np.maximum(0.0, true_ranges + rng_obj.normal(0.0, sig_h))

        est_l = solve_weighted_position(nodes_k, meas_l, sig_l, grid_pts, bounds_max)
        est_h = solve_weighted_position(nodes_k, meas_h, sig_h, grid_pts, bounds_max)

        # Dual-Band Fusion: stack both bands weighted by their respective sigmas
        nodes_fus = np.vstack([nodes_k, nodes_k])
        meas_fus = np.concatenate([meas_l, meas_h])
        sig_fus = np.concatenate([sig_l, sig_h])
        est_fus = solve_weighted_position(nodes_fus, meas_fus, sig_fus, grid_pts, bounds_max)

        for out, est, snr_arr, sig_arr in [
            (low_out, est_l, snr_l, sig_l),
            (high_out, est_h, snr_h, sig_h),
            (fusion_out, est_fus, 0.5 * (snr_l + snr_h), np.minimum(sig_l, sig_h)),
        ]:
            out["est_path"][k] = est
            out["errors"][k] = float(np.linalg.norm(est - target_path[k]))
            out["mean_snr_db"][k] = float(np.mean(snr_arr))
            out["mean_sigma_m"][k] = float(np.mean(sig_arr))

    return {"low": low_out, "high": high_out, "fusion": fusion_out}


if not HAS_SCIPY:
    st.warning("`scipy` is not installed; falling back to coarse grid localization only.")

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

results = simulate_dual_band_and_fusion(
    true_path,
    node_trajs,
    grid_pts,
    float(area_size),
    np.random.default_rng(int(seed)),
)
low_res = results["low"]
high_res = results["high"]
fus_res = results["fusion"]

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Low ({low_freq_ghz} GHz) Err", f"{np.mean(low_res['errors']):.2f} m")
c2.metric(f"High ({high_freq_ghz} GHz) Err", f"{np.mean(high_res['errors']):.2f} m")
c3.metric("Dual-Band Fusion Err", f"{np.mean(fus_res['errors']):.2f} m")
c4.metric(
    "SNR Gap (Low - High)",
    f"{np.mean(low_res['mean_snr_db'] - high_res['mean_snr_db']):.1f} dB",
)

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
        label=f"Low ({low_freq_ghz} GHz)",
    )
    ax1.plot(
        high_res["est_path"][:, 0],
        high_res["est_path"][:, 1],
        "m:s",
        markersize=4,
        label=f"High ({high_freq_ghz} GHz)",
    )
    ax1.plot(
        fus_res["est_path"][:, 0],
        fus_res["est_path"][:, 1],
        "g-^",
        markersize=4,
        label="Dual-Band Fusion",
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
    ax1.set_title("Estimated Trajectories: Low, High & Fusion")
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
        label=f"Low Error (mean {np.mean(low_res['errors']):.2f} m)",
    )
    ax2.plot(
        time_axis,
        high_res["errors"],
        "m-s",
        markersize=3.5,
        label=f"High Error (mean {np.mean(high_res['errors']):.2f} m)",
    )
    ax2.plot(
        time_axis,
        fus_res["errors"],
        "g-^",
        markersize=3.5,
        label=f"Fusion Error (mean {np.mean(fus_res['errors']):.2f} m)",
    )
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Tracking Error (m)")
    ax2.set_title("Tracking Error Over Time")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best", fontsize=8)
    st.pyplot(fig2)

fig3, ax3 = plt.subplots(figsize=(13.6, 3.3))
ax3.plot(time_axis, low_res["mean_snr_db"], "b-", label=f"Low Band SNR ({low_freq_ghz} GHz)")
ax3.plot(time_axis, high_res["mean_snr_db"], "m--", label=f"High Band SNR ({high_freq_ghz} GHz)")
ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Mean SNR (dB)")
ax3.set_title("Mean Radar SNR Across Active Nodes Over Time")
ax3.grid(True, alpha=0.3)
ax3.legend(loc="best")
st.pyplot(fig3)
