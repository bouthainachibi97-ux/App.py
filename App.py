import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

st.set_page_config(page_title="محاكاة رادار موزع على عقد", layout="wide")
st.title("محاكاة مبدئية: أثر توزيع مواقع العقد على دقة التحديد (2D)")
st.caption(
    "نموذج مبسّط يوضح كيف يغيّر توزيع عقد الهوائيات خطأ تقدير موقع هدف عند وجود ضوضاء في القياس."
)

# الشريط الجانبي للتحكم بالمتغيرات
st.sidebar.header("إعدادات المشهد")
area_size = st.sidebar.slider("حجم المنطقة (متر)", 50, 300, 100, step=10)
noise_std = st.sidebar.slider(
    "انحراف الضوضاء في قياس المسافة (متر)", 0.0, 10.0, 2.0, step=0.5
)
grid_res = st.sidebar.slider("دقة شبكة البحث (عدد النقاط)", 25, 100, 50, step=5)

st.sidebar.header("موقع الهدف الحقيقي")
target_x = st.sidebar.slider("Target X (متر)", 0.0, float(area_size), area_size * 0.6)
target_y = st.sidebar.slider("Target Y (متر)", 0.0, float(area_size), area_size * 0.65)

st.sidebar.header("توزيع العقد (Node Geometry)")
preset = st.sidebar.selectbox(
    "اختر نمط توزيع العقد",
    [
        "توزيع متباعد حول المنطقة (Good Geometry)",
        "توزيع متقارب في زاوية واحدة (Clustered)",
        "توزيع شبه خطي (Nearly Collinear)",
    ],
)

if preset == "توزيع متباعد حول المنطقة (Good Geometry)":
    nodes = np.array(
        [
            [0.10 * area_size, 0.10 * area_size],
            [0.90 * area_size, 0.15 * area_size],
            [0.85 * area_size, 0.90 * area_size],
            [0.15 * area_size, 0.85 * area_size],
        ]
    )
elif preset == "توزيع متقارب في زاوية واحدة (Clustered)":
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

seed = st.sidebar.number_input("بذرة العشوائية (Random Seed)", min_value=0, max_value=9999, value=42)
rng = np.random.default_rng(int(seed))

# حساب المسافات الحقيقية والقياسات المشوّشة
true_dists = np.linalg.norm(nodes - np.array([target_x, target_y]), axis=1)
noisy_dists = np.maximum(0.0, true_dists + rng.normal(0.0, noise_std, size=len(nodes)))

# تقدير الموقع عبر شبكة نقاط (Least-Squares Grid Search)
gx = np.linspace(0, area_size, grid_res)
gy = np.linspace(0, area_size, grid_res)
XX, YY = np.meshgrid(gx, gy)
grid_pts = np.column_stack([XX.ravel(), YY.ravel()])  # (N_grid, 2)

# مصفوفة مسافات كل نقطة شبكة إلى كل عقدة: (N_grid, N_nodes)
diffs = grid_pts[:, None, :] - nodes[None, :, :]
pred_dists = np.linalg.norm(diffs, axis=2)
cost = np.sum((pred_dists - noisy_dists[None, :]) ** 2, axis=1)

best_idx = int(np.argmin(cost))
est_x, est_y = grid_pts[best_idx]
loc_error = float(np.hypot(est_x - target_x, est_y - target_y))

# عرض المؤشرات
col1, col2, col3 = st.columns(3)
col1.metric("الموقع التقديري (X, Y)", f"({est_x:.1f}, {est_y:.1f}) m")
col2.metric("الموقع الحقيقي (X, Y)", f"({target_x:.1f}, {target_y:.1f}) m")
col3.metric("خطأ التحديد (Localization Error)", f"{loc_error:.2f} m")

# الرسم البياني
fig, ax = plt.subplots(figsize=(7, 6))
cost_grid = cost.reshape(grid_res, grid_res)
im = ax.contourf(XX, YY, cost_grid, levels=25, cmap="viridis_r", alpha=0.85)
plt.colorbar(im, ax=ax, label="قيمة دالة الخطأ (Cost - أقل أفضل)")

ax.scatter(nodes[:, 0], nodes[:, 1], c="white", edgecolors="black", s=90, marker="^", label="عقد الهوائيات")
for idx, (nx, ny) in enumerate(nodes, start=1):
    ax.annotate(f"N{idx}", (nx, ny), textcoords="offset points", xytext=(6, 6), color="white", fontweight="bold")

ax.scatter([target_x], [target_y], c="red", s=110, marker="o", label="الهدف الحقيقي")
ax.scatter([est_x], [est_y], c="cyan", edgecolors="black", s=120, marker="X", label="الموقع التقديري")

ax.set_xlim(0, area_size)
ax.set_ylim(0, area_size)
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("خريطة التقدير ومواقع العقد")
ax.legend(loc="upper right")
st.pyplot(fig)
