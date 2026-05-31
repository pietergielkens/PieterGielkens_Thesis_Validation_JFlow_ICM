import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt
import os
print("RUNNING:", os.path.abspath(__file__))
import csv

# =====================
# 1. Metric functions
# =====================

def RMSE(obs, sim):
    return np.sqrt(np.nanmean((obs - sim) ** 2))

def nRMSE(obs, sim):
    return RMSE(obs, sim) / np.nanmean(obs)

def rRMSE(obs, sim):
    # Only where obs != 0 (extra safeguard)
    mask = obs != 0
    obs_f = obs[mask]
    sim_f = sim[mask]
    return np.sqrt(np.nanmean(((obs_f - sim_f) / obs_f) ** 2))

def rBIAS(obs, sim):
    return (sim - obs).sum() / obs.sum()

def NSE(obs, sim):
    num = np.nansum((obs - sim) ** 2)
    den = np.nansum((obs - np.nanmean(obs)) ** 2)
    return 1 - num / den

def kge(obs, sim):
    pcc = np.corrcoef(sim, obs)[0, 1]
    alpha = (np.nanstd(sim) / np.nanmean(sim)) / (np.nanstd(obs) / np.nanmean(obs))
    beta = np.nanmean(sim) / np.nanmean(obs)
    return 1 - np.sqrt((pcc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

# =====================
# 2. Parameters
# =====================

# Flood threshold [m] – only cells with depth >= this in BOTH maps are used
FLOOD_THRESHOLD = 0.1   # 10 cm

# Max depth cutoffs [m] to remove extreme/spiky values (apply to BOTH continuous + binary)
MAX_DEPTH_JFLOW = 1.0
MAX_DEPTH_ICM   = 1.0

scenario = "T1000"   # options e.g. "T0010", "T0100", "T1000"
year_tag = "current_2016"
city = "BruggeCenter"

# derived names
scenario_tag = f"{scenario}_{year_tag}"              # e.g. "T0100_current_2016"
base_dir = r"C:\MasterThesis\Brugge\flood_validation"

# Scenario folder name
scenario_folder = f"flood_validation_{scenario_tag}"
scenario_dir = os.path.join(base_dir, scenario_folder)

# === INPUT FILES ===
# ICM model result for Brugge (reference grid)
icm_path = os.path.join(scenario_dir,f"ICM_raster2m_{scenario_tag}.tif")

# Government JFlow T100 depth raster for Brugge (in cm initially)
jflow_path = os.path.join(scenario_dir,f"JFlow_{scenario_tag}_{city}.tif")

# === OUTPUT FILE ===
scatter_output = os.path.join(scenario_dir,f"scatter_{scenario}_{city}_common_flooded.png")
susp_csv_path = os.path.join(scenario_dir, f"suspicious_scatter_points_{scenario}.csv")


# Suspicious-point export thresholds [m] (independent from MAX cutoffs)
SUSP_THRESHOLD_ICM   = 2.0
SUSP_THRESHOLD_JFLOW = 2.0

print("ICM:", icm_path)
print("JFlow:", jflow_path)
print("Scatter:", scatter_output)
print(f"Suspicious scatterplot points exported to: {susp_csv_path}")


# =====================
# 3. Load ICM raster (reference grid)
# =====================

with rasterio.open(icm_path) as src_icm:
    icm = src_icm.read(1).astype(float)
    icm_nodata = src_icm.nodata
    icm_crs = src_icm.crs
    icm_transform = src_icm.transform
    #icm_profile = src_icm.profile

print("ICM shape:", icm.shape)
print("ICM CRS:", icm_crs)

# =====================
# 4. Load JFlow raster (source to reproject)
# =====================

with rasterio.open(jflow_path) as src_jf:
    jflow = src_jf.read(1).astype(float)
    jflow_nodata = src_jf.nodata
    jflow_crs = src_jf.crs
    jflow_transform = src_jf.transform

print("JFlow raster shape:", jflow.shape)
print("JFlow CRS:", jflow_crs)

# =====================
# 5. Reproject JFlow raster to ICM grid
# =====================

jflow_on_icm = np.full(icm.shape, np.nan, dtype=float)

src_nodata = jflow_nodata if jflow_nodata is not None else -9999.0

jflow_reproj_src = jflow.copy()
jflow_reproj_src[np.isnan(jflow_reproj_src)] = src_nodata

reproject(
    source=jflow_reproj_src,
    destination=jflow_on_icm,
    src_transform=jflow_transform,
    src_crs=jflow_crs,
    src_nodata=src_nodata,
    dst_transform=icm_transform,
    dst_crs=icm_crs,
    dst_nodata=src_nodata,
    resampling=Resampling.bilinear,
)

jflow_on_icm[jflow_on_icm == src_nodata] = np.nan

# Convert JFlow depths from cm to m
jflow_on_icm = jflow_on_icm / 100.0

print("Reprojected JFlow raster shape (should match ICM):", jflow_on_icm.shape)

# =====================
# 6. Handle nodata and basic cleaning
# =====================

if icm_nodata is not None:
    icm[icm == icm_nodata] = np.nan

icm[icm < 0] = np.nan
jflow_on_icm[jflow_on_icm < 0] = np.nan

# =====================
# 7. Flatten and build masks
# =====================


# -----------------------------
# A) FULL EXTENT (no overlap)
# -----------------------------

# ICM full extent
icm_total_cells = int(icm.size)
icm_valid_mask_full = ~np.isnan(icm)
icm_valid_cells = int(np.sum(icm_valid_mask_full))

icm_gt0  = int(np.sum(icm_valid_mask_full & (icm > 0.0)))
icm_min  = int(np.sum(icm_valid_mask_full & (icm >= FLOOD_THRESHOLD)))
icm_minmax = int(np.sum(icm_valid_mask_full & (icm >= FLOOD_THRESHOLD) & (icm <= MAX_DEPTH_ICM)))

print("\n--- ICM full-extent depth presence (no flood threshold, no overlap) ---")
print(f"Total cells (full raster)\t\t\t\t: {icm_total_cells}")
print(f"Valid cells (non-NaN)\t\t\t\t\t: {icm_valid_cells}")
print(f"Cells with ICM depth > 0.0 m\t\t\t\t: {icm_gt0}")
print(f"Cells with ICM depth > {FLOOD_THRESHOLD:.2f} m (min filter)\t\t: {icm_min}")
print(f"Cells with ICM depth > {FLOOD_THRESHOLD:.2f} m AND depth < {MAX_DEPTH_ICM:.1f} m (max filter)\t: {icm_minmax}")

# JFlow full extent (on ICM grid after reprojection)
jf_total_cells = int(jflow_on_icm.size)
jf_valid_mask_full = ~np.isnan(jflow_on_icm)
jf_valid_cells = int(np.sum(jf_valid_mask_full))

jf_gt0  = int(np.sum(jf_valid_mask_full & (jflow_on_icm > 0.0)))
jf_min  = int(np.sum(jf_valid_mask_full & (jflow_on_icm >= FLOOD_THRESHOLD)))
jf_minmax = int(np.sum(jf_valid_mask_full & (jflow_on_icm >= FLOOD_THRESHOLD) & (jflow_on_icm <= MAX_DEPTH_JFLOW)))

print("\n--- JFlow full-extent depth presence (no flood threshold, no overlap) ---")
print(f"Total cells (full raster)\t\t\t\t: {jf_total_cells}")
print(f"Valid cells (non-NaN)\t\t\t\t\t: {jf_valid_cells}")
print(f"Cells with JFlow depth > 0.0 m\t\t\t\t: {jf_gt0}")
print(f"Cells with JFlow depth > {FLOOD_THRESHOLD:.2f} m (min filter)\t\t: {jf_min}")
print(f"Cells with JFlow depth > {FLOOD_THRESHOLD:.2f} m AND depth < {MAX_DEPTH_JFLOW:.1f} m (max filter)\t: {jf_minmax}")


# -----------------------------
# B) VALID OVERLAP AFTER MIN+MAX THRESHOLDS
# -----------------------------
# Build flattened arrays and overlap masks (if not already built)
obs = jflow_on_icm.ravel()
sim = icm.ravel()

valid_mask = (~np.isnan(obs)) & (~np.isnan(sim))
valid_indices = np.flatnonzero(valid_mask)
obs_v = obs[valid_mask]
sim_v = sim[valid_mask]

# Apply BOTH max cutoffs on the overlap (evaluation window)
max_mask = (obs_v <= MAX_DEPTH_JFLOW) & (sim_v <= MAX_DEPTH_ICM)
window_indices = valid_indices[max_mask]
obs_w = obs_v[max_mask]
sim_w = sim_v[max_mask]

# Apply MIN threshold on the overlap window
obs_bin = obs_w >= FLOOD_THRESHOLD
sim_bin = sim_w >= FLOOD_THRESHOLD

# =====================
# 8. Continuous validation set (common flooded cells)
# =====================

# Common flooded cells (>= threshold in both) within the evaluation window
common_flood_mask = obs_bin & sim_bin
obs_flood = obs_w[common_flood_mask]
sim_flood = sim_w[common_flood_mask]

print("\n-- Implemented thresholds min and max: --")
print(f"Flood threshold        : {FLOOD_THRESHOLD} m")
print(f"Max depth JFlow (obs)  : {MAX_DEPTH_JFLOW:.3f} m")
print(f"Max depth ICM (sim)    : {MAX_DEPTH_ICM:.3f} m")

print("\n-- Valid overlap cells AFTER implementing thresholds min and max: --")
print("Common-flooded pixels:", obs_flood.size)

if obs_flood.size == 0:
    raise RuntimeError(
        "No pixels satisfy common-flooded condition after cutoffs. "
        "Reduce FLOOD_THRESHOLD or increase MAX_DEPTH values, or check units."
    )

print("\n=== Basic stats on common flooded cells ===")
print(f"OBS (JFlow) - min: {np.nanmin(obs_flood):.4f}, max: {np.nanmax(obs_flood):.4f}, mean: {np.nanmean(obs_flood):.4f}")
print(f"SIM (ICM)   - min: {np.nanmin(sim_flood):.4f}, max: {np.nanmax(sim_flood):.4f}, mean: {np.nanmean(sim_flood):.4f}")


# =====================
# 9. Continuous metrics (on common flooded cells)
# =====================

rmse_val = RMSE(obs_flood, sim_flood)
nrmse_val = nRMSE(obs_flood, sim_flood)
rrmse_val = rRMSE(obs_flood, sim_flood)   # already only on flooded pixels
rbias_val = rBIAS(obs_flood, sim_flood)
nse_val = NSE(obs_flood, sim_flood)
kge_val = kge(obs_flood, sim_flood)

print(f"\n=== Continuous Validation Results ({city}, {scenario}) ===")
print("Only cells flooded in BOTH maps (depth >= threshold, within depth window)")
print(f"RMSE   : {rmse_val:.4f} m")
print(f"nRMSE  : {nrmse_val:.4f} [-]")
print(f"rRMSE  : {rrmse_val:.4f} [-]")
print(f"rBIAS  : {rbias_val:.4f} [-]")
print(f"NSE    : {nse_val:.4f} [-]")
print(f"KGE    : {kge_val:.4f} [-]")

# =====================
# 10. Binary extent metrics (within evaluation window)
# =====================


TP = np.sum(sim_bin & obs_bin)
FP = np.sum(sim_bin & ~obs_bin)
FN = np.sum(~sim_bin & obs_bin)
TN = np.sum(~sim_bin & ~obs_bin)

def safe_div(num, den):
    return num / den if den != 0 else np.nan

precision = safe_div(TP, TP + FP)
recall    = safe_div(TP, TP + FN)
f1_score  = safe_div(2 * precision * recall, precision + recall) if not np.isnan(precision) and not np.isnan(recall) else np.nan
csi       = safe_div(TP, TP + FP + FN)
bias_ext  = safe_div(TP + FP, TP + FN)   # extent bias

# Cell area from transform (abs because y-scale is usually negative)
cell_area = abs(icm_transform.a * icm_transform.e)  # should be 4 m² for 2x2 m cells
A_obs = (TP + FN) * cell_area
A_mod = (TP + FP) * cell_area
diff_area = A_mod - A_obs
diff_area_ha = diff_area / 10000.0

print(f"\n=== Binary Extent Validation ({city}, {scenario}) ===")
print(f"Flood threshold: {FLOOD_THRESHOLD:.3f} m (within max-depth cutoffs)")
print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")
print(f"Precision : {precision:.4f} [-]")
print(f"Recall    : {recall:.4f} [-]")
print(f"F1-score  : {f1_score:.4f} [-]")
print(f"CSI       : {csi:.4f} [-]")
print(f"Extent BIAS : {bias_ext:.4f} [-]  (>1 overprediction, <1 underprediction)")
print(f"Observed flooded area    : {A_obs:.1f} m² ({A_obs/10000.0:.2f} ha)")
print(f"Model flooded area       : {A_mod:.1f} m² ({A_mod/10000.0:.2f} ha)")
print(f"Area difference (mod-obs): {diff_area:.1f} m² ({diff_area_ha:.2f} ha)")

# =====================
# 11 & 12. Combined Cluster & Suspicious Point Analysis
# =====================

# 1. Setup Thresholds
C0_ERR = (0.0, 0.2)  # Offset from 1:1 line [m]
C1_ERR = (0.2, 0.4)  # Offset from 1:1 line [m]
C2_ERR = (0.4, 1.5)  # Larger offset from 1:1 line [m]
# (Note: SUSP_THRESHOLD_ICM/JFLOW are already defined in Section 2)

# 2. Identify Points
# Get original flat indices for all common flooded points
scatter_indices = window_indices[common_flood_mask]
diff_flood = np.abs(sim_flood - obs_flood)

# Prepare lists for export
export_data = []

# Prepare Plotting Colors
plot_colors = np.full(obs_flood.shape, 'tab:blue', dtype=object)

for i, idx in enumerate(scatter_indices):
    depth_icm = sim_flood[i]
    depth_jflow = obs_flood[i]
    err = diff_flood[i]

    point_type = None
    color = 'tab:blue'

    # Check for Clusters (Difference-based)
    if C0_ERR[0] <= err < C0_ERR[1]:
        point_type = "Cluster_0"
        color = 'tab:blue'
    elif C1_ERR[0] <= err < C1_ERR[1]:
        point_type = "Cluster_1"
        color = 'orange'
    elif err >= C2_ERR[0]:
        point_type = "Cluster_2"
        color = 'red'

    # Check for Suspicious (Absolute depth-based)
    # We prioritize labeling it as 'Suspicious' if it hits both
    if depth_icm > SUSP_THRESHOLD_ICM or depth_jflow > SUSP_THRESHOLD_JFLOW:
        point_type = "Suspicious"
        color = 'purple'

    # Update plotting color
    plot_colors[i] = color

    # If it's anything interesting, add to export list
    if point_type:
        r, c = np.unravel_index(idx, icm.shape)
        x, y = rasterio.transform.xy(icm_transform, r, c)
        export_data.append([x, y, depth_icm, depth_jflow, err, point_type])

# 3. Plotting
plt.figure(figsize=(8, 8))
plt.scatter(obs_flood, sim_flood, c=plot_colors, s=10, alpha=0.4, edgecolors='none')

# Visualizing the lines: y = x, y = x + b, y = x - b
max_val = max(np.nanmax(obs_flood), np.nanmax(sim_flood))
x_line = np.linspace(0, max_val, 100)

# Create the lines and store the handles for the legend
line1, = plt.plot(x_line, x_line, 'k--', alpha=0.8, label="1-1 line")
line2, = plt.plot(x_line, x_line + C0_ERR[1], 'tab:blue', linestyle=':', alpha=0.5, label="Threshold C0/C1")
plt.plot(x_line, x_line - C0_ERR[1], 'tab:blue', linestyle=':', alpha=0.5) # No label to avoid duplicate
line3, = plt.plot(x_line, x_line + C1_ERR[1], 'orange', linestyle=':', alpha=0.5, label="Threshold C1/C2")
plt.plot(x_line, x_line - C1_ERR[1], 'orange', linestyle=':', alpha=0.5)

# Create "Dummy" points for the legend categories
p0 = plt.scatter([], [], c='tab:blue', s=20, label='Points C0')
p1 = plt.scatter([], [], c='orange', s=20, label='Points C1')
p2 = plt.scatter([], [], c='red', s=20, label='Points C2')
ps = plt.scatter([], [], c='purple', s=20, label='Suspicious Points')

# Define EXACT Legend Order
plt.legend(handles=[line1, line2, line3, p0, p1, p2, ps], loc='upper left', fontsize='small')


"""
plt.plot(x_line, x_line, 'k--', alpha=0.6, label="1:1 Line")
plt.plot(x_line, x_line + C0_ERR[1], 'tab:blue', linestyle=':', alpha=0.3)
plt.plot(x_line, x_line - C0_ERR[1], 'tab:blue', linestyle=':', alpha=0.3)
plt.plot(x_line, x_line + C1_ERR[1], 'orange', linestyle=':', alpha=0.5)
plt.plot(x_line, x_line - C1_ERR[1], 'orange', linestyle=':', alpha=0.5)
plt.plot(x_line, x_line + C2_ERR[0], 'red', linestyle=':', alpha=0.5)
plt.plot(x_line, x_line - C2_ERR[0], 'red', linestyle=':', alpha=0.5)
"""

plt.xlabel("JFlow depth [m]")
plt.ylabel("ICM depth [m]")
#plt.title(f"Diagnostic Scatter: {city}\nPurple=Suspicious, Red/Orange=Clusters")
plt.title(f"Diagnostic Scatter: {city} {scenario} – Common flooded cells\n({FLOOD_THRESHOLD:.2f}, N={obs_flood.size})")
plt.xlim(0.0, max_val)
plt.ylim(0.0, max_val)
#plt.legend(['1:1 Line', 'C0 Threshold', 'C1 Threshold', 'C2 Threshold'])
plt.grid(True, alpha=0.2)
plt.savefig(scatter_output, dpi=300)
plt.show()

# 4. Export to CSV
diagnostic_csv_path = os.path.join(scenario_dir, f"diagnostic_points_{scenario}.csv")
with open(diagnostic_csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["x", "y", "icm_m", "jflow_m", "abs_diff_m", "point_type"])
    writer.writerows(export_data)

print(f"Exported {len(export_data)} points to: {diagnostic_csv_path}")

