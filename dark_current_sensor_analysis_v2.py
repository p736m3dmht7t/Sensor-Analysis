###
# dark_current_sensor_analysis_v2.py
# John Phillips
# john.d.phillips@comcast.net
# 2026-12-06  (v2 of dark_current_sensor_analysis.py, 2026-05-15)
#
# Changes from v1:
#   - Exposures below 1.0 s are no longer used anywhere. The ASI183MM Pro
#     firmware reads the chip differently below 1.0 s (0-0.999968 s give one
#     consistent result, >= 1.0 s another), so mixing them distorts the fits.
#     TIMES still lists every folder in the library; only exposures at or above
#     READOUT_MODE_MIN_S are loaded. The dark-rate fit, bias (now the t = 0
#     intercept of the >= 1 s data), gain fit and table all use >= 1 s only.
#   - Gain fit: the old "bias-corrected signal > 0.1 ADU" filter, which was
#     there to drop the 0 s points, is removed so the 1 s and 2 s points count.
#   - New output dark_current_table_<date>.csv: MEASURED dark current per
#     exposure (e-/pixel) for each sensor temperature and exposure, for use when
#     writing a dark current FITS keyword (e.g. DARKCUR, which AstroImageJ can
#     read as "dark current per exposure [e-/pix]"). No FITS files are touched.
#         DC_e(T, t) = gain(T)^2 * ( mean[var(Diff)/2](t) - RN_ref(T) )
#     var(Diff)/2 is in ADU^2; times gain^2 (e-/ADU)^2 gives e-^2, which for
#     Poisson dark signal equals dark electrons per pixel. RN_ref is the read-
#     noise variance of the >= 1 s readout: the t = 0 intercept of a weighted
#     straight line through mean[var(Diff)/2] at 1-10 s (RN_FIT_MAX_S), where
#     dark current is tiny and linear. That line only sets the read-noise level;
#     each table value is a measured variance minus that level. The table has a
#     1-sigma column that includes the reference's uncertainty. Values are
#     written as measured (short exposures can come out slightly negative).
#   - Console prints the measured table per temperature and flags negative
#     values and values under 2 sigma.
#   - Stats footer boxes are spaced evenly for however many temperatures are in
#     TEMPS (the -20.00c box was placed off the page), and comments/messages no
#     longer say "two/both temperatures".
###

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import sigmaclip
from scipy.odr import ODR, Model, RealData
from datetime import datetime
from tqdm import tqdm
import warnings
import csv

warnings.filterwarnings("ignore")

# ====================== CONFIG ======================
CAMERA_DESCRIPTION = "ZWO ASI183MM Pro S/N 262d950d2d010900 - Dark Current Characterization"
ROOT_DIR = Path(r"D:/Astrophotography/Dark Library")
TEMPS = ["0.00c", "-10.00c", "-20.00c"]
TIMES = ["0.00s", "1.00s", "2.00s", "5.00s", "10.00s", "20.00s", "50.00s", "100.00s", "200.00s", "500.00s"]
SIGMA = 3.0
SIGMA_LOW = 3.0          # low-side clip (keep tight to reject cosmic rays / cold pixels)
SIGMA_HIGH = 5.0         # high-side clip (loose, to preserve hot-pixel fat right tail)
SATURATION_ADU = 65504   # pixels at or above this are considered saturated
ITERS = 5
# The ASI183MM Pro firmware uses a different readout below 1.0 s, so only
# exposures at or above READOUT_MODE_MIN_S are loaded and analyzed.
READOUT_MODE_MIN_S = 1.0
ANALYSIS_TIMES = [t for t in TIMES if float(t[:-1]) >= READOUT_MODE_MIN_S]
# Read noise (in the >= 1 s readout) is the t = 0 intercept of a weighted line
# through mean[var(Diff)/2] for exposures READOUT_MODE_MIN_S..RN_FIT_MAX_S.
RN_FIT_MAX_S = 10.0

# Date for filename
today_str = datetime.now().strftime("%Y-%m-%d")
OUTPUT_PNG = f"dark_library_analysis_{today_str}.png"
OUTPUT_DC_TABLE = f"dark_current_table_{today_str}.csv"
# ===================================================

def load_fits(file_path):
    with fits.open(file_path) as hdul:
        data = hdul[0].data.astype(np.float64)
    return data

def process_pair(d1, d2):
    # Saturation mask — drop the pixel from BOTH frames if either is saturated,
    # so S and Diff stay paired pixel-for-pixel.
    sat_mask = (d1 < SATURATION_ADU) & (d2 < SATURATION_ADU)
    d1v = d1[sat_mask]
    d2v = d2[sat_mask]

    S = (d1v + d2v) / 2.0
    Diff = d1v - d2v

    # Asymmetric sigma-clipped mean on full frame for S
    clipped_S = sigma_clip(S, sigma_lower=SIGMA_LOW, sigma_upper=SIGMA_HIGH, maxiters=None, masked=True, copy=False)
    mean_S = np.ma.mean(clipped_S)

    # Asymmetric sigma-clipped variance on full frame for Diff
    # Note: Diff is symmetric around 0, so symmetric clipping is fine here.
    clipped_Diff = sigma_clip(Diff, sigma=SIGMA_HIGH, maxiters=None, masked=True, copy=False)
    var_Diff = np.ma.var(clipped_Diff, ddof=1)

    return mean_S, var_Diff

def weighted_linear_fit(x, y, yerr):
    """Weighted linear fit with ODR for proper error propagation"""
    def linear_func(p, x):
        return p[0] * x + p[1]

    model = Model(linear_func)
    data = RealData(x, y, sx=None, sy=yerr)
    odr = ODR(data, model, beta0=[1.0, 0.0])
    output = odr.run()
    return output.beta[0], output.beta[1], output.sd_beta[0], output.sd_beta[1], output.res_var

# ====================== MAIN ANALYSIS ======================
results = {}
signal_data = {}   # For combined plotting
variance_data = {} # For combined plotting
measured_dc = {}   # Measured dark current per exposure, for the CSV table

total_pairs = len(TEMPS) * len(ANALYSIS_TIMES) * 50
print(f"Starting analysis — {len(TEMPS)} temperatures × {len(ANALYSIS_TIMES)} exposures (>= {READOUT_MODE_MIN_S:g} s) × 50 pairs = {total_pairs} pairs total\n")

with tqdm(total=total_pairs, desc="Processing image pairs", unit="pair",
          bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:

    for temp in TEMPS:
        print(f"\nProcessing temperature: {temp}")
        mean_S_dict = {}
        var_Diff_dict = {}
        t_values = []

        for t_str in ANALYSIS_TIMES:
            t = float(t_str[:-1])
            t_values.append(t)
            folder = ROOT_DIR / temp / "DARK" / "Dark" / t_str
            fits_files = sorted(list(folder.glob("*.fits")))
            if len(fits_files) != 100:
                raise ValueError(f"Expected 100 files in {folder}, got {len(fits_files)}")

            mean_list = []
            var_list = []

            for i in range(0, 100, 2):
                d1 = load_fits(fits_files[i])
                d2 = load_fits(fits_files[i+1])
                mean_S, var_Diff = process_pair(d1, d2)
                mean_list.append(mean_S)
                var_list.append(var_Diff)
                pbar.update(1)

            mean_S_dict[t] = np.array(mean_list)
            var_Diff_dict[t] = np.array(var_list)

            print(f"  {t:6.2f}s : mean_S = {np.mean(mean_list):.2f} ± {np.std(mean_list)/np.sqrt(50):.4f} ADU")

        # === Dark Current Fit ===
        times_arr = np.array(t_values)
        mean_means = np.array([np.mean(mean_S_dict[t]) for t in t_values])
        sem_means = np.array([np.std(mean_S_dict[t])/np.sqrt(50) for t in t_values])

        slope_dc, bias, slope_err, bias_err, chi2_dc = weighted_linear_fit(times_arr, mean_means, sem_means)

        print(f"\nDark Current Fit ({temp}):")
        print(f"  Dark rate = {slope_dc:.5f} ± {slope_err:.5f} ADU/s/pixel")
        print(f"  Bias      = {bias:.3f} ± {bias_err:.3f} ADU  (t = 0 intercept of >= {READOUT_MODE_MIN_S:g} s data)")

        # Store for plotting (now includes uncertainties for on-plot stats)
        signal_data[temp] = {
            'times': times_arr,
            'means': mean_means,
            'sem': sem_means,
            'slope': slope_dc,
            'slope_err': slope_err,
            'bias': bias,
            'bias_err': bias_err,
        }

        # === Gain & Read Noise Fit ===
        bias_corrected = []
        var_norm = []
        var_norm_err = []

        for t in t_values:
            m50 = mean_S_dict[t]
            v50 = var_Diff_dict[t]
            bc = m50 - bias
            vn = v50 / 2.0

            bias_corrected.extend(bc)
            var_norm.extend(vn)

            # FIXED: repeat the scalar error for all 50 points of this exposure
            sem_var_norm = np.std(v50) / (2.0 * np.sqrt(50))
            var_norm_err.extend([sem_var_norm] * len(v50))

        bc_arr = np.array(bias_corrected)
        vn_arr = np.array(var_norm)
        vn_err = np.array(var_norm_err)

        slope_gain, rn_var, sg_err, rn_err, chi2_gain = weighted_linear_fit(
            bc_arr, vn_arr, vn_err)

        gain = 1.0 / slope_gain
        gain_err = sg_err / (slope_gain ** 2)
        read_noise_adu = np.sqrt(rn_var) if rn_var > 0 else 0.0
        read_noise_adu_err = rn_err / (2 * read_noise_adu) if read_noise_adu > 0 else 0.0
        read_noise_e = read_noise_adu * gain
        # Propagated error on read noise in electrons (treats rn_adu and gain as
        # independent — they're correlated via the PTC fit, so this slightly
        # over-estimates σ. Acceptable for display.)
        if read_noise_adu > 0 and gain > 0:
            read_noise_e_err = read_noise_e * np.sqrt(
                (read_noise_adu_err / read_noise_adu) ** 2 +
                (gain_err / gain) ** 2
            )
        else:
            read_noise_e_err = 0.0

        print(f"Gain & Read Noise Fit ({temp}):")
        print(f"  Gain          = {gain:.4f} ± {gain_err:.4f} e-/ADU")
        print(f"  Read Noise    = {read_noise_adu:.4f} ± {read_noise_adu_err:.4f} ADU rms")
        print(f"                = {read_noise_e:.3f} ± {read_noise_e_err:.3f} e- rms")

        # Store for variance plot (now includes uncertainties for on-plot stats)
        variance_data[temp] = {
            'bc': bc_arr,
            'vn': vn_arr,
            'vn_err': vn_err,
            'slope': slope_gain,
            'rn_var': rn_var,
            'gain': gain,
            'gain_err': gain_err,
            'rn_adu': read_noise_adu,
            'rn_adu_err': read_noise_adu_err,
            'rn_e': read_noise_e,
            'rn_e_err': read_noise_e_err,
        }

        # === Measured dark current per exposure (from frame-pair difference variance) ===
        long_t = list(t_values)   # already >= READOUT_MODE_MIN_S
        rn_fit_t = [t for t in long_t if t <= RN_FIT_MAX_S]
        if len(rn_fit_t) < 2:
            raise ValueError(f"Need at least 2 exposures between {READOUT_MODE_MIN_S}s and "
                             f"{RN_FIT_MAX_S}s to find the read-noise reference.")
        vn_mean = {}
        vn_sem = {}
        for t in long_t:
            vn_all = var_Diff_dict[t] / 2.0
            vn_mean[t] = np.mean(vn_all)
            vn_sem[t] = np.std(vn_all, ddof=1) / np.sqrt(len(vn_all))
        _, vn_ref, _, vn_ref_err, _ = weighted_linear_fit(
            np.array(rn_fit_t),
            np.array([vn_mean[t] for t in rn_fit_t]),
            np.array([vn_sem[t] for t in rn_fit_t]))
        print(f"Read-noise reference ({temp}, >= {READOUT_MODE_MIN_S:g} s readout): "
              f"var(Diff)/2 = {vn_ref:.3f} ± {vn_ref_err:.3f} ADU^2 "
              f"(RN = {np.sqrt(max(vn_ref, 0)) * gain:.3f} e- rms)")
        measured = []
        for t in long_t:
            dc_e = gain ** 2 * (vn_mean[t] - vn_ref)
            dc_e_err = gain ** 2 * np.sqrt(vn_sem[t] ** 2 + vn_ref_err ** 2)
            measured.append((t, dc_e, dc_e_err))
        measured_dc[temp] = measured

        print(f"Measured dark current per exposure ({temp}), from var(Diff)/2 minus read-noise reference:")
        for t, dc_e, dc_e_err in measured:
            flag = ""
            if dc_e < 0:
                flag = "  <-- NEGATIVE (below read-noise reference)"
            elif abs(dc_e) < 2 * dc_e_err:
                flag = "  <-- less than 2 sigma, not significant"
            print(f"  {t:6.2f}s : {dc_e:9.4f} ± {dc_e_err:.4f} e-/pixel{flag}")

# ====================== COMBINED PLOTS ======================
# Taller figure leaves room for the stats footer underneath the plots.
fig, axs = plt.subplots(1, 2, figsize=(16, 9))

# Left: Signal vs Time (all temperatures)
colors = {'0.00c': 'tab:red','-10.00c': 'tab:blue', '-20.00c': 'tab:orange'}
for temp in TEMPS:
    d = signal_data[temp]
    axs[0].errorbar(d['times'], d['means'], yerr=d['sem'], fmt='o',
                    color=colors[temp], label=f'{temp} data', capsize=3)
    axs[0].plot(d['times'], d['slope'] * d['times'] + d['bias'],
                color=colors[temp], linestyle='-',
                label=f'{temp} fit: {d["slope"]:.5f} ADU/s')

axs[0].set_title("Mean Signal vs Exposure Time")
axs[0].set_xlabel("Exposure Time (seconds)")
axs[0].set_ylabel("Sigma-clipped Mean Signal (ADU/pixel)")
axs[0].legend(title="Temperature")
axs[0].grid(True)

# Right: Variance vs Bias-Corrected Signal
for temp in TEMPS:
    d = variance_data[temp]
    axs[1].errorbar(d['bc'], d['vn'], yerr=d['vn_err'], fmt='o', ms=3, alpha=0.6,
                    color=colors[temp], label=f'{temp} data', capsize=2)
    xfit = np.linspace(0, d['bc'].max(), 200)
    axs[1].plot(xfit, d['slope'] * xfit + d['rn_var'],
                color=colors[temp], linestyle='-',
                label=f'{temp} fit: gain = {d["gain"]:.4f} e-/ADU')

axs[1].set_title("Normalized Variance vs Bias-Corrected Signal")
axs[1].set_xlabel("Bias-Corrected Mean Signal (ADU/pixel)")
axs[1].set_ylabel("Normalized Variance  (var(Diff)/2)  (ADU²)")
axs[1].legend(title="Temperature")
axs[1].grid(True)

# Overall title
fig.suptitle(f"{CAMERA_DESCRIPTION}\nDark Current, Gain & Read Noise Analysis - {today_str}",
             fontsize=14, fontweight='bold')

# Make room for the stats footer (below the plots)
plt.tight_layout(rect=[0, 0.20, 1, 0.94])

# ====================== ON-PLOT STATS FOOTER ======================
# One box per temperature, spaced evenly side by side under the plots.
_n_temps = len(TEMPS)
_box_step = 0.96 / _n_temps
col_x = {temp: 0.02 + i * _box_step for i, temp in enumerate(TEMPS)}

for temp in TEMPS:
    ds = signal_data[temp]
    dv = variance_data[temp]

    # Convert dark current to electrons (independent-product error)
    dark_e = ds['slope'] * dv['gain']
    if ds['slope'] != 0 and dv['gain'] != 0:
        dark_e_err = abs(dark_e) * np.sqrt(
            (ds['slope_err'] / ds['slope']) ** 2 +
            (dv['gain_err'] / dv['gain']) ** 2
        )
    else:
        dark_e_err = 0.0

    txt = (
        f"  Sensor temp : {temp}\n"
        f"  Dark current: {ds['slope']:.5f} ± {ds['slope_err']:.5f} ADU/s/pixel\n"
        f"              : {dark_e:.5f} ± {dark_e_err:.5f} e-/s/pixel\n"
        f"  Bias level  : {ds['bias']:.3f} ± {ds['bias_err']:.3f} ADU\n"
        f"  Gain        : {dv['gain']:.4f} ± {dv['gain_err']:.4f} e-/ADU\n"
        f"  Read noise  : {dv['rn_adu']:.4f} ± {dv['rn_adu_err']:.4f} ADU rms\n"
        f"              : {dv['rn_e']:.3f} ± {dv['rn_e_err']:.3f} e- rms"
    )
    fig.text(
        col_x[temp], 0.02, txt,
        family='monospace', fontsize=10,
        verticalalignment='bottom', horizontalalignment='left',
        color=colors[temp],
        bbox=dict(boxstyle='round,pad=0.6',
                  facecolor='#f8f8f8',
                  edgecolor=colors[temp],
                  linewidth=1.2),
    )

plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
print(f"\nCombined analysis plot saved as: {OUTPUT_PNG}")
plt.close()

# ====================== DARK CURRENT TABLE (for FITS keyword) ======================
# Measured dark current accumulated in one exposure, in electrons per pixel,
# from the frame-pair difference variance (see header for the formula). No
# model fit of dark current vs time is used. The gain is the PTC-fit gain for
# that temperature. A separate script can look up a science frame's sensor
# temperature and exposure time here and write the value into the FITS header.
# This script does not touch any FITS files.
def temp_label_to_celsius(label):
    """'-10.00c' -> -10.0"""
    return float(label.rstrip('cC'))

with open(OUTPUT_DC_TABLE, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['sensor_temp_C', 'exposure_s', 'dark_current_e_per_pixel',
                     'dark_current_err_e_per_pixel'])
    for temp in TEMPS:
        for t, dc_e, dc_e_err in measured_dc[temp]:
            writer.writerow([f"{temp_label_to_celsius(temp):.2f}",
                             f"{t:.2f}",
                             f"{dc_e:.6f}",
                             f"{dc_e_err:.6f}"])
print(f"Dark current table saved as: {OUTPUT_DC_TABLE}")

print(f"\nAnalysis complete for {len(TEMPS)} temperatures: {', '.join(TEMPS)}.")
