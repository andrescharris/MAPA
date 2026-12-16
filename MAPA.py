"""
MAPA (Python version of the MATLAB GUI MAPA_2024_1)
Step 1: read the JRES data set, tilt, symmetrize, projections and mean JRES plot.
Step 2: View panel (zoom / pan, 2D and 1D) and contour levels with the mouse wheel (as COCOA-POD).
Step 3: Peak picking panel: peaks of every p-JRES (threshold), reference = spectrum with the
        most peaks (reference_Callback), tolerance per peak.
Step 4: multiplicity of the F1 trace of every reference peak (hoye_MAPA.m and its functions).
Step 5: select a peak in the table: its F1 trace, with a check / X on each F1 peak (ax4 in MATLAB),
        and a small arrow on that peak in the p-JRES.
Step 6: tolerance of every reference peak drawn on the p-JRES as |---| (Tolerance_Callback).
Step 7: trace comparison (Approve_trace, correlation only): for every spectrum, the peaks inside
        the tolerance of each reference peak are compared with it through their 45 degree F1
        traces (NOT tilted data, Pearson = corr_cov.m).
Step 8: concatenated F1 traces of the assigned peaks (bitmap jet + 1D), to check the alignment.
Step 9: everything inside the main window: Display p-JRES / F1 traces, and the assignment table
        (reference peaks x spectra, delta of the assigned peak, colour = status); double click a
        cell to change the assigned peak by hand (swapped automatically if already used).
Step 10: right click a reference peak (assignment or peak table): delete it from every spectrum,
        the table and the concatenated traces (or restore it).
Step 12: the View panel (Pan, Box / H / V zoom, Reset, X / Y steps) works on the view shown
        (p-JRES, F1 traces or 1D rebuilt), and Save fig. (width in cm and dpi, as COCOA-POD).
Step 11: 1D rebuilt (Exportdata_Callback): for every spectrum, the F1 trace of each assigned peak
        is put CENTRED on the F2 index of its reference peak (a zero row of length F2 per
        reference peak) and the rows are summed -> aligned 1H spectrum. Display '1D rebuilt'
        (1D on top, bitmap below) and Export: 1D rebuilt and concatenated F1 traces as
        tab-separated .csv, the format read by the STOCSY 1D app.

Same logic as MAPA_2024_1.m (load_JRES_Callback) and its functions
nmrRead2D.m, jres_tilt.m, jresSymmetrize.m and findClosest.m.

Two versions of the data are kept, as in MATLAB:
  - raw   (not tilted, not symmetrized): the 45 degree traces are taken from here
  - tilt  (tilted + symmetrized):         projections, peak picking and the figure
"""
import os
import sys

import numpy as np
import pyqtgraph as pg
import contourpy
from scipy.signal import find_peaks
from PyQt6.QtCore import Qt, QRectF, QRect, QPoint, QSizeF, QMarginsF
from PyQt6.QtGui import (QTransform, QColor, QBrush, QFont, QPen, QFontMetrics, QImage, QPainter,
                         QPdfWriter, QPageSize, QRegion)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QComboBox, QLabel, QFileDialog, QMessageBox, QGraphicsRectItem,
    QLineEdit, QSplitter, QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView,
    QStackedWidget, QRadioButton, QButtonGroup, QMenu, QStyledItemDelegate, QStyle,
    QStyleOptionViewItem, QDialog, QFormLayout, QDoubleSpinBox, QDialogButtonBox,
)

pg.setConfigOption("background", "w")
pg.setConfigOption("foreground", "k")
pg.setConfigOptions(antialias=True)

# -------- Settings (same values as MAPA_2024_1.m) --------
N_ZERO_PAD = 100                 # zeros added on each side of F2 ("ADD zeros in data 14/12/2023")
RESOLUTION_TOLERANCE = 0.0004    # F1 and F2 resolutions differ (ppm): ask to interpolate
F1_LIMIT = 0.025                 # YLim of the 2D plot (ppm)
MEAN_GRAY = (128, 128, 128)      # 'Color', [0.5 0.5 0.5]
BOX_WIDTH = 1

# -------- Peak picking (reference_Callback) --------
DEFAULT_THRESHOLD = 2.0          # "noise" box: HeightFilter of mspeaks (p-JRES normalised to 100);
                                 # the baseline noise of the projections is about 1
DEFAULT_TOLERANCE = 3            # 'Tolerance' box: points in F2 around each reference peak
REFERENCE_PEN = dict(color=(0, 0, 255), width=1, style=Qt.PenStyle.DashLine)   # blue '--'
PEAK_COLOR = (200, 0, 255)       # [0.785 0 1] circles on the reference peaks
HOYE_THRESHOLD = 10              # hoye_MAPA(..., 10): F1 trace peaks above 10 % of its maximum
HOYE_MAX_PEAKS = 16              # permn([0 1], n) has 2^n rows: more F1 peaks -> 'multiplet'
CHECK_MARK = "\u2714"            # char(10004)
TRACE_BLUE = (0, 0, 255)         # F1 trace of the reference, 'Color', [0 0 1]
ARROW_COLOR = (230, 90, 0)       # small arrow on the selected peak (p-JRES)
TOLERANCE_TICK = 0.8             # half height of the |  | ends of the tolerance bars (intensity)

# -------- Trace comparison (Approve_trace_Callback) --------
DEFAULT_CORR_THRESHOLD = 0.8     # 'corr_filter' box: a match needs r >= this value
CORR_TIE = 0.02                  # r closer than this = "same" correlation -> closest in F2 wins
LOW_THRESHOLD_FLOOR = 1.5        # lowest intensity threshold when a window has no peak (noise ~1)
LOW_THRESHOLD_STEP = 0.8         # the threshold is multiplied by this at each step down
ASSIGN_TABLE_WIDTH = 800         # width of the assignment table (F1 traces view), pixels
# status of every (spectrum, reference peak), worst one shown in the bitmap
ST_REF, ST_MATCH, ST_RECOVERED, ST_TIE, ST_NO_PEAK, ST_LOW_CORR, ST_DELETED = range(7)
STATUS_NAMES = ["reference", "match", "recovered (lower threshold)", "tie (closest in F2)",
                "no peak (reference position)", "r below threshold", "deleted peak"]
STATUS_COLORS = [(200, 200, 200), (40, 170, 60), (255, 140, 0), (40, 110, 230),
                 (240, 210, 0), (220, 30, 30), (130, 80, 170)]

# jresSymmetrize.m, odd number of F1 points: the centre row (J = 0) is replaced by
# the row just before it, s(n1half, :). Probably it should be s(n1half + 1, :).
# False = same as MATLAB (to compare results). True = keep the real J = 0 row.
FIX_SYMMETRIZE_CENTER = False

INTERPOLATION_QUESTION = (
    'The resolution of F1 and F2 are different; the data must be interpolated to tilt them. '
    'If you agree, press "Yes"; otherwise, press "No," and the data will be tilted without '
    'interpolation. It is recommended to review the 2D spectrum with interpolation ("Yes") '
    'and without interpolation ("No") to evaluate the quality of the traces')


# =====================================================================
#  Core functions (no interface): ports of the MATLAB functions
# =====================================================================
def matlab_round(x):
    """MATLAB round: halves away from zero (numpy rounds halves to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def find_closest(v1, v2):
    """findClosest.m: for each value of v1, the index of the closest value in v2
    (the first one if there is a tie, as MATLAB min)."""
    v1 = np.atleast_1d(np.asarray(v1, dtype=float))
    v2 = np.asarray(v2, dtype=float)
    return np.argmin(np.abs(v1[None, :] - v2[:, None]), axis=0)


def detect_delimiter(line):
    for delimiter in ("\t", ";", ","):
        if delimiter in line:
            return delimiter
    return None                     # spaces


def nmr_read_2d(path):
    """nmrRead2D.m: first row = f2, then each row = f1 value + intensities.
    Empty fields are 0, as dlmread."""
    import pandas as pd
    with open(path, "r") as file:
        first_line = file.readline().strip()
    delimiter = detect_delimiter(first_line)
    rows = pd.read_csv(path, header=None, skiprows=1, sep=delimiter if delimiter else r"\s+",
                       engine="c" if delimiter else "python")
    rows = np.nan_to_num(rows.to_numpy(dtype=float))
    first = [float(v) if v.strip() else 0.0
             for v in (first_line.split(delimiter) if delimiter else first_line.split())]
    n_cols = rows.shape[1]
    first = (first + [0.0] * n_cols)[:n_cols]     # dlmread pads the shorter rows with 0
    f2 = np.array(first[:n_cols - 1])              # raw(1, 1:(end - 1))
    f1 = rows[:, 0]                                # raw(2:end, 1)
    intensity = rows[:, 1:]                        # raw(2:end, 2:end)
    return f1, f2, intensity


def load_csv_set(paths, progress=None):
    """CSV branch of load_JRES_Callback: f1 rebuilt around 0, last F1 row deleted,
    F2 made even. Returns f1, f2, cube (F1 x F2 x samples)."""
    f1_file, f2, first = nmr_read_2d(paths[0])
    res_f1 = abs(f1_file[0] - f1_file[1])
    res_f2 = abs(f2[0] - f2[1])
    n1 = len(f1_file)
    f1 = ((-n1 / 2) + 1) * res_f1 + res_f1 * np.arange(n1 - 1)   # n1 - 1 points centred at 0

    odd_f2 = len(f2) % 2 == 1
    if odd_f2:
        f2 = np.append(f2, f2[-1] + res_f2)

    cube = np.zeros((len(f1), len(f2), len(paths)), dtype=np.float32)
    for i, path in enumerate(paths):
        intensity = first if i == 0 else nmr_read_2d(path)[2]
        if odd_f2:                                            # copy the last column
            intensity = np.hstack([intensity, intensity[:, -1:]])
        cube[:, :, i] = intensity[:len(f1), :]                # delete the last F1 row
        if progress:
            progress(i + 1, len(paths))
    return f1, f2, cube


def load_mat(path):
    """MAT branch: variables jres_data (F1 x F2 x samples), jres_f1, jres_f2.
    Other names are also accepted (the biggest 3D array and the vectors f1, f2)."""
    try:
        from scipy.io import loadmat
        variables = {k: np.asarray(v) for k, v in loadmat(path).items()
                     if not k.startswith("__")}
    except Exception as error:
        try:
            import h5py
        except ImportError:
            raise OSError("Could not read the .mat file. If it is MATLAB v7.3, "
                          f"install h5py:  pip install h5py\n\n{error}")
        with h5py.File(path, "r") as h:
            variables = {k: np.array(h[k]).T for k in h.keys() if isinstance(h[k], h5py.Dataset)}

    numeric = {k: v for k, v in variables.items()
               if np.issubdtype(v.dtype, np.number) and v.size > 1}
    cubes = {k: v for k, v in numeric.items() if v.ndim == 3}
    vectors = {k: np.real(v).ravel().astype(float) for k, v in numeric.items()
               if v.ndim <= 2 and min(v.shape) == 1}
    if not cubes:
        raise ValueError("No 3D array in the file. Variables: " + ", ".join(numeric))
    cube = np.real(cubes["jres_data"] if "jres_data" in cubes
                   else cubes[max(cubes, key=lambda k: cubes[k].size)])

    def vector(tag):
        if f"jres_{tag}" in vectors:
            return vectors[f"jres_{tag}"]
        names = [k for k in vectors if tag in k.lower()]
        if not names:
            raise ValueError(f"No {tag} vector in the file. Variables: " + ", ".join(numeric))
        return vectors[names[0]]

    f1, f2 = vector("f1"), vector("f2")
    if cube.shape[0] != len(f1) or cube.shape[1] != len(f2):
        # put the cube in the order F1 x F2 x samples
        ax_f1 = next(d for d in range(3) if cube.shape[d] == len(f1))
        ax_f2 = next(d for d in range(3) if cube.shape[d] == len(f2) and d != ax_f1)
        ax_s = ({0, 1, 2} - {ax_f1, ax_f2}).pop()
        cube = np.transpose(cube, (ax_f1, ax_f2, ax_s))
    return f1, f2, np.ascontiguousarray(cube, dtype=np.float32)


def pad_f2(f2, cube, n=N_ZERO_PAD):
    """'ADD zeros in data 14/12/2023': n points (zeros) on each side of F2."""
    res_f2 = abs(f2[0] - f2[1])
    f2 = np.concatenate([f2[0] - res_f2 * np.arange(n, 0, -1), f2,
                         f2[-1] + res_f2 * np.arange(1, n + 1)])
    zeros = np.zeros((cube.shape[0], n, cube.shape[2]), dtype=cube.dtype)
    return f2, np.concatenate([zeros, cube, zeros], axis=1)


def needs_interpolation(f1, f2):
    """True if the F1 and F2 resolutions (ppm) differ more than the tolerance."""
    res_f1, res_f2 = abs(f1[0] - f1[1]), abs(f2[0] - f2[1])
    return abs(res_f1 - res_f2) > RESOLUTION_TOLERANCE


def jres_tilt(f2, f1, spint):
    """jres_tilt.m: each F1 row shifted (circshift) by round((f1 - f1(1)) / df2) points,
    corrected so that the centre row is not moved. Works on 2D or 3D (F1 x F2 x ...)."""
    df2 = f2[1] - f2[0]
    nshift = matlab_round((np.asarray(f1) - f1[0]) / df2).astype(int)
    nshift -= nshift[int(matlab_round(len(f1) / 2)) - 1]        # nshift(round(length(f1)/2))
    tilt = np.empty_like(spint)
    for row, shift in enumerate(nshift):
        tilt[row] = np.roll(spint[row], shift, axis=0)
    return tilt


def jres_tilt_interp(f2, f1, spint):
    """interp2(f2mat, f1mat, spint, f2mat - f1mat, f1mat): each F1 row read at f2 - f1,
    linear interpolation, NaN outside the spectrum (as interp2). 2D or 3D."""
    f2 = np.asarray(f2, dtype=float)
    order = np.argsort(f2)                       # np.interp needs an increasing axis
    f2_sorted = f2[order]
    tilt = np.empty(spint.shape, dtype=np.float32)
    for row, f1_value in enumerate(f1):
        values = spint[row][order]
        query = f2 - f1_value
        if values.ndim == 1:
            tilt[row] = np.interp(query, f2_sorted, values, left=np.nan, right=np.nan)
        else:
            for s in range(values.shape[1]):
                tilt[row, :, s] = np.interp(query, f2_sorted, values[:, s],
                                            left=np.nan, right=np.nan)
    return tilt


def jres_symmetrize(s, fix_center=FIX_SYMMETRIZE_CENTER):
    """jresSymmetrize.m: each point = min(point, mirror point across the centre of F1).
    NaN are ignored as MATLAB min (np.fmin). 2D or 3D (F1 x F2 x ...)."""
    n1 = s.shape[0]
    n1half = n1 // 2
    if n1 % 2 == 1:
        top = s[:n1half]                                   # s(1:n1half, :)        J < 0
        bottom = s[n1half + 1:n1][::-1]                    # flipud(s(n1half+2:n1, :))  J > 0
        half = np.fmin(top, bottom)
        center = s[n1half] if fix_center else s[n1half - 1]  # MATLAB: s(n1half, :)
        return np.concatenate([half, center[None], half[::-1]], axis=0)
    top = s[:n1half]
    bottom = s[n1half:][::-1]
    half = np.fmin(top, bottom)
    return np.concatenate([half, half[::-1]], axis=0)


def closest_index(values, axis):
    """findClosest for a sorted axis (fast): index of the closest point of axis for each value;
    on a tie the lower index, as MATLAB min."""
    axis = np.asarray(axis, dtype=float)
    values = np.atleast_1d(np.asarray(values, dtype=float))
    descending = axis[0] > axis[-1]
    a = axis[::-1] if descending else axis
    pos = np.clip(np.searchsorted(a, values), 1, len(a) - 1)
    left, right = a[pos - 1], a[pos]
    index = np.where(np.abs(values - left) <= np.abs(right - values), pos - 1, pos)
    if descending:      # lower index of the original axis on a tie
        tie = np.abs(values - left) == np.abs(right - values)
        index = np.where(tie, pos, index)
        index = len(a) - 1 - index
    return index


def trace_45(raw_spectrum, f1, f2, delta):
    """45 degree trace of the NOT tilted spectrum (F1 x F2) at the chemical shift delta:
    for each F1 point, the F2 column closest to delta - f1 (MAPA: 'f2_no_tilt_index')."""
    columns = closest_index(delta - np.asarray(f1), f2)
    return raw_spectrum[np.arange(len(f1)), columns]


def pearson(a, b):
    """corr_cov.m: covariance (n - 1) / (std(A) std(B)) = Pearson correlation. NaN if flat."""
    a = np.nan_to_num(np.asarray(a, dtype=float))
    b = np.nan_to_num(np.asarray(b, dtype=float))
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    if sa == 0 or sb == 0:
        return np.nan
    return float(np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1) / (sa * sb))


def normalised(trace):
    """trace / max(trace), as MATLAB (the correlation does not change with it)."""
    top = np.nanmax(trace)
    return trace / top if top else trace


def cell_status(result, s, k):
    """Status of one (spectrum, reference peak), same priority as compare_traces."""
    if s == result["reference"]:
        return ST_REF
    if result["deleted"][k]:
        return ST_DELETED
    if not result["corr"][s, k] >= result["corr_threshold"]:
        return ST_LOW_CORR
    if result["no_peak"][s, k]:
        return ST_NO_PEAK
    if result["tie"][s, k]:
        return ST_TIE
    if result["recovered"][s, k]:
        return ST_RECOVERED
    return ST_MATCH


def reference_trace(data, result, k):
    raw = data["raw"][:, :, result["reference"]]
    return normalised(trace_45(raw, data["f1"], data["f2"], data["f2"][result["ref_peaks"][k]]))


def cell_correlation(data, result, s, k, index):
    """r between the reference trace of peak k and the 45 degree trace of spectrum s at index."""
    trace = normalised(trace_45(data["raw"][:, :, s], data["f1"], data["f2"], data["f2"][index]))
    return pearson(reference_trace(data, result, k), trace)


def reassign(data, result, s, k, index=None):
    """Manual change: spectrum s, reference peak k gets the peak at F2 index `index`
    (None = no peak: the reference position). If that peak was assigned to another reference
    peak of the same spectrum, the two are swapped (a peak is used only once).
    Returns the reference peaks that changed."""
    ref_peaks = result["ref_peaks"]

    def set_cell(kk, idx, no_peak):
        result["assigned"][s, kk] = idx
        result["no_peak"][s, kk] = no_peak
        result["recovered"][s, kk] = False
        result["tie"][s, kk] = False
        result["manual"][s, kk] = True
        result["corr"][s, kk] = cell_correlation(data, result, s, kk, idx)
        result["status"][s, kk] = cell_status(result, s, kk)

    if index is None:
        set_cell(k, int(ref_peaks[k]), True)
        return [k]
    old_index, old_no_peak = int(result["assigned"][s, k]), bool(result["no_peak"][s, k])
    changed = [k]
    for kk in range(len(ref_peaks)):
        if kk != k and result["assigned"][s, kk] == index and not result["no_peak"][s, kk]:
            if old_no_peak:                       # k had no peak: kk is left without a peak
                set_cell(kk, int(ref_peaks[kk]), True)
            else:                                 # swap
                set_cell(kk, old_index, False)
            changed.append(kk)
    set_cell(k, int(index), False)
    return changed


def candidate_peaks(data, result, s, k, floor=LOW_THRESHOLD_FLOOR):
    """Peaks of spectrum s that can be chosen by hand for reference peak k: true local maxima
    of its p-JRES above the floor, within a wide window (4 x tolerance, at least 15 points).
    Returns [(F2 index, r, reference peak that uses it or None)], closest first."""
    ref_index, tol = int(result["ref_peaks"][k]), int(result["tolerances"][k])
    width = max(4 * tol, 15)
    y = np.nan_to_num(data["proj"][s])
    maxima, props = find_peaks(y, height=floor)
    near = maxima[np.abs(maxima - ref_index) <= width]
    near = near[np.argsort(np.abs(near - ref_index), kind="stable")]
    users = {int(result["assigned"][s, kk]): kk for kk in range(len(result["ref_peaks"]))
             if not result["no_peak"][s, kk]}
    return [(int(i), cell_correlation(data, result, s, k, int(i)), users.get(int(i)))
            for i in near]


def concatenated_traces(data, assigned, order):
    """45 degree F1 traces (NOT tilted, intensity) of the assigned peak of every reference peak,
    one after the other in `order` (reference peak numbers): spectra x (n F1 * n peaks)."""
    f1, f2, raw = data["f1"], data["f2"], data["raw"]
    n_spectra = assigned.shape[0]
    out = np.empty((n_spectra, len(f1) * len(order)), dtype=np.float32)
    for s in range(n_spectra):
        for position, k in enumerate(order):
            out[s, position * len(f1):(position + 1) * len(f1)] = trace_45(
                raw[:, :, s], f1, f2, f2[assigned[s, k]])
    return out


def rebuilt_spectra(data, assigned, ref_peaks, order):
    """1D rebuilt (Exportdata_Callback of MAPA_2024_1.m): for every spectrum, the 45 degree F1
    trace of the peak assigned to each reference peak in `order` is placed CENTRED on the F2
    index of that reference peak, and all of them are summed: spectra x n F2.
    A trace that would go past the ends of F2 is cut (MATLAB would stop with an index error;
    the 100 zeros added to each side of F2 normally avoid it)."""
    f1, f2, raw = data["f1"], data["f2"], data["raw"]
    n1, n2 = len(f1), len(f2)
    half = (n1 - 1) // 2                      # (length(jres_f1) - 1) / 2
    n_spectra = assigned.shape[0]
    out = np.zeros((n_spectra, n2), dtype=np.float64)
    for s in range(n_spectra):
        out[s] = rebuilt_row(raw[:, :, s], f1, f2, assigned[s], ref_peaks, order, half)
    return out


def rebuilt_row(raw_spectrum, f1, f2, assigned_row, ref_peaks, order, half=None):
    """One spectrum of the 1D rebuilt (see rebuilt_spectra)."""
    n1, n2 = len(f1), len(f2)
    if half is None:
        half = (n1 - 1) // 2
    row = np.zeros(n2, dtype=np.float64)
    for k in order:
        trace = trace_45(raw_spectrum, f1, f2, f2[assigned_row[k]])
        start = int(ref_peaks[k]) - half              # index_f - (length(jres_f1) - 1) / 2
        lo, hi = max(start, 0), min(start + n1, n2)   # cut at the ends of F2
        if hi > lo:
            row[lo:hi] += trace[lo - start:hi - start]
    return row


def write_stocsy_csv(path, x, spectra, x_name):
    """Tab-separated file read by the STOCSY 1D app (as a MestReNova export): first column = x,
    then one column per spectrum. spectra: n spectra x n points."""
    header = "\t".join([x_name] + [f"Spectrum {s + 1}" for s in range(spectra.shape[0])])
    table = np.column_stack([np.asarray(x, dtype=float), np.asarray(spectra, dtype=float).T])
    np.savetxt(path, table, delimiter="\t", header=header, comments="", fmt="%.8g")


def jet_lut(n=256):
    """MATLAB jet colormap (dark blue - blue - cyan - yellow - red - dark red), as RGB 0-255."""
    x = np.linspace(0, 1, n)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.column_stack([r, g, b]) * 255).astype(np.ubyte)


def compare_traces(data, reference, ref_peaks, tolerances, threshold,
                   corr_threshold=DEFAULT_CORR_THRESHOLD, corr_tie=CORR_TIE,
                   floor=LOW_THRESHOLD_FLOOR, step=LOW_THRESHOLD_STEP, skip=(), progress=None):
    """Trace comparison of every spectrum with the reference (correlation only).

    For each spectrum and each reference peak k (F2 index ref_peaks[k], tolerance tol[k]):
      1. peaks of the spectrum p-JRES above `threshold` with |index - ref index| <= tol
         (+-tol points, the same window as the |---| bars);
      2. none: the threshold goes down (x step) only in that window, until a true local
         maximum appears or the floor is reached ('recovered');
      3. 45 degree F1 trace (NOT tilted spectrum) of every candidate, Pearson r with the
         45 degree F1 trace of the reference peak;
      4. assignment: highest r first; r within corr_tie of the best -> the closest in F2 wins
         ('tie'); a spectrum peak already assigned cannot be used again;
      5. no candidate left: the reference F2 index is used ('no peak'), its trace compared too;
      6. r below corr_threshold -> 'r below threshold'.
    Reference peaks in `skip` (deleted by the user) are not compared and use no peak.
    Returns arrays (spectra x reference peaks): assigned F2 index, r, status, and the flags."""
    f1, f2, raw, proj = data["f1"], data["f2"], data["raw"], data["proj"]
    n_spectra, n_peaks = proj.shape[0], len(ref_peaks)
    ref_peaks = np.asarray(ref_peaks)
    tolerances = np.asarray(tolerances)
    shape = (n_spectra, n_peaks)
    assigned = np.full(shape, -1, dtype=int)
    corr = np.full(shape, np.nan)
    status = np.full(shape, ST_MATCH, dtype=int)
    recovered = np.zeros(shape, dtype=bool)
    tie = np.zeros(shape, dtype=bool)
    no_peak = np.zeros(shape, dtype=bool)

    ref_traces = [normalised(trace_45(raw[:, :, reference], f1, f2, f2[i])) for i in ref_peaks]
    assigned[reference] = ref_peaks
    corr[reference] = 1.0
    status[reference] = ST_REF

    for s in range(n_spectra):
        if s == reference:
            continue
        y = np.nan_to_num(proj[s])
        maxima, props = find_peaks(y, height=-np.inf)        # every true local maximum
        heights = props["peak_heights"]
        normal = maxima[heights > threshold]                 # peaks at the normal threshold
        traces = {}

        def trace_of(index):
            if index not in traces:
                traces[index] = normalised(trace_45(raw[:, :, s], f1, f2, f2[index]))
            return traces[index]

        # candidates of every reference peak: (r, distance, spectrum index, recovered?)
        pairs = []
        for k, (ref_index, tol) in enumerate(zip(ref_peaks, tolerances)):
            if k in skip:
                continue
            inside = normal[np.abs(normal - ref_index) <= tol]
            was_recovered = False
            if len(inside) == 0:                             # lower the threshold here only
                in_window = np.abs(maxima - ref_index) <= tol
                level = threshold * step
                while level >= floor and len(inside) == 0:
                    inside = maxima[in_window & (heights > level)]
                    level *= step
                was_recovered = len(inside) > 0
            for index in inside:
                r = pearson(ref_traces[k], trace_of(index))
                pairs.append((k, int(index), -np.inf if np.isnan(r) else r,
                              abs(int(index) - int(ref_index)), was_recovered))

        # greedy assignment: best r first, near-equal r -> closest in F2; no peak used twice
        used_k, used_index = set(), set()
        remaining = list(pairs)
        while remaining:
            best = max(p[2] for p in remaining)
            near = [p for p in remaining if p[2] >= best - corr_tie]
            k, index, r, dist, rec = min(near, key=lambda p: (p[3], -p[2]))
            rivals = [p for p in remaining if p[0] == k and p[1] != index
                      and abs(p[2] - r) < corr_tie]
            assigned[s, k] = index
            corr[s, k] = r if np.isfinite(r) else np.nan
            recovered[s, k] = rec
            tie[s, k] = bool(rivals)
            used_k.add(k)
            used_index.add(index)
            remaining = [p for p in remaining if p[0] not in used_k and p[1] not in used_index]

        # reference peaks with no peak: trace at the reference F2 position of this spectrum
        for k, ref_index in enumerate(ref_peaks):
            if k in skip:
                assigned[s, k] = ref_index
                continue
            if assigned[s, k] < 0:
                assigned[s, k] = ref_index
                corr[s, k] = pearson(ref_traces[k], trace_of(int(ref_index)))
                no_peak[s, k] = True
        if progress:
            progress(s + 1, n_spectra)

    other = np.arange(n_spectra) != reference
    status[other] = ST_MATCH                                 # worst status wins (order below)
    status[recovered] = ST_RECOVERED
    status[tie] = ST_TIE
    status[no_peak] = ST_NO_PEAK
    low = ~(corr >= corr_threshold)                          # NaN counts as low
    status[low & other[:, None]] = ST_LOW_CORR
    deleted = np.zeros(n_peaks, dtype=bool)
    deleted[list(skip)] = True
    status[:, deleted] = ST_DELETED
    status[reference] = ST_REF
    return {"assigned": assigned, "corr": corr, "status": status, "recovered": recovered,
            "tie": tie, "no_peak": no_peak, "manual": np.zeros(shape, dtype=bool),
            "deleted": deleted, "skipped": deleted.copy(),
            "reference": reference,
            "ref_peaks": ref_peaks.copy(), "tolerances": tolerances.copy(),
            "corr_threshold": corr_threshold}


def prepare_dataset(f1, f2, cube, interpolate):
    """After reading: zeros, tilt (+ interpolation or not), symmetrize, projections.
    Returns a dict with everything MAPA uses next."""
    f2, cube = pad_f2(np.asarray(f2, dtype=float), cube)
    f1 = np.asarray(f1, dtype=float)
    tilt = jres_tilt_interp(f2, f1, cube) if interpolate else jres_tilt(f2, f1, cube)
    tilt = jres_symmetrize(tilt)

    proj = np.sum(tilt, axis=0, dtype=np.float64).T        # samples x F2 (sum over F1)
    with np.errstate(invalid="ignore", divide="ignore"):
        proj = proj / np.nanmax(proj, axis=1, keepdims=True) * 100
    return {
        "f1": f1, "f2": f2,
        "raw": cube,                                       # D3_array_Jres
        "tilt": tilt,                                      # D3_array_Jres_tilt
        "proj": proj,                                      # D2_array_Jres (0-100)
        "proj_raw": np.sum(cube, axis=0, dtype=np.float64).T,   # D2_array_Jres_nt
        "mean_jres": np.sum(tilt, axis=2, dtype=np.float64),    # mean_jres (it is a sum)
        "interpolated": interpolate,
    }


def pick_peaks(f2, intensity, threshold):
    """Peaks of one p-JRES higher than threshold (mspeaks ... 'HeightFilter', noise).
    Returns the indices in f2, in the order of f2 (as mspeaks).
    Note: mspeaks also smooths the spectrum (wavelet denoising) and joins peaks that are
    split in two (over-segmentation filter); here the peaks are the local maxima above the
    threshold, which is the same for clean p-JRES projections but can add tiny noise peaks."""
    y = np.nan_to_num(np.asarray(intensity, dtype=float))     # NaN of the interpolated tilt
    index, _ = find_peaks(y, height=threshold)
    return index[np.argsort(np.asarray(f2)[index], kind="stable")]


# ---------------- Multiplicity of the F1 trace (hoye_MAPA.m) ----------------
def local_peaks(x, y, height):
    """mspeaks(x, y, 'HeightFilter', height) -> [position, height] rows, in the order of x.
    Local maxima above the height (mspeaks also smooths first, see pick_peaks)."""
    x = np.asarray(x, dtype=float)
    y = np.nan_to_num(np.asarray(y, dtype=float))
    index, _ = find_peaks(y, height=height)
    index = index[np.argsort(x[index], kind="stable")]
    return np.column_stack([x[index], y[index]])


def test_trace_jres(f2, f1, spectrum, peak, peak_f1):
    """test_trace_jres.m: at the F1 row of an F1-trace peak, the F2 maxima of a +-40 point
    region; returns |peak - closest value|. As MATLAB, the closest value is searched in
    the whole mspeaks matrix (positions AND heights: findClosest(peak, peaks_check))."""
    index_f2 = int(find_closest(peak, f2)[0])
    region = np.arange(max(index_f2 - 40, 0), min(index_f2 + 41, len(f2)))
    index_f1 = int(find_closest(peak_f1, f1)[0])
    peaks_check = local_peaks(f2[region], spectrum[index_f1, region], 0)
    if len(peaks_check) == 0:
        return np.inf
    values = peaks_check.flatten(order="F")          # MATLAB linear indexing (column-major)
    return abs(peak - values[int(find_closest(peak, values)[0])])


def check_multiplet_symmetry(multiplets):
    """check_multiplet_symmetry.m: rows that are symmetric and start with 1."""
    nrows, ncols = multiplets.shape
    keep = []
    for k in range(nrows):
        if ncols % 2 == 0:
            first, second = multiplets[k, :ncols // 2], multiplets[k, ncols // 2:]
        else:
            first, second = multiplets[k, :(ncols - 1) // 2], multiplets[k, (ncols - 1) // 2 + 1:]
        if np.array_equal(first[::-1], second) and multiplets[k, 0] == 1:
            keep.append(k)
    return multiplets[keep, :]


def get_previous_nonzero_index(y, n):
    """getPreviousNonZeroIndex.m (1-based n and result; 0 = none)."""
    ind = n
    while ind >= 1:
        ind -= 1
        if ind >= 1 and y[ind - 1] != 0:
            return ind
    return 0


def substract_same_j_int(positions, disc, j):
    """substractSameJInt.m: -1 to the peaks that come from the same J (0.0012 ppm)."""
    out = disc.copy()
    for k in range(2, len(positions) + 1):                 # MATLAB k = 2:length(peaks)
        prev = get_previous_nonzero_index(disc, k)
        distance = positions[k - 1] - positions[prev - 1]
        if abs(distance - j) < 0.0012:
            out[k - 1] -= 1
    return out


def name_multiplet(jlist):
    """nameMultiplet.m: 's', 'd', 'dd', 'dt', ..., 'm' (> 3 equal J); long name for one letter."""
    if len(jlist) == 0:
        s = "s"
    else:
        _, his = np.unique(np.asarray(jlist, dtype=float), return_counts=True)
        if his[his > 3].sum():
            s = "m"
        else:
            s = "".join("dtq"[h - 1] for h in his)
    return {"s": "singlet", "d": "doublet", "t": "triplet", "q": "quartet",
            "m": "multiplet"}.get(s, s)


def hoye_mapa(f1, f2, peak_f2, trace_f1, spectrum, threshold=HOYE_THRESHOLD):
    """hoye_MAPA.m: multiplicity of the F1 trace of one peak.
    Returns jlist (ppm), multiplet name, one_zero_key (1 = the F1 peak is a true 2D maximum
    at this F2, 0 = not; 5 = no peaks) and the F1 peaks [position, height]."""
    intensity = np.nan_to_num(np.asarray(trace_f1, dtype=float))
    max_intensity = intensity.max()
    threshold = threshold / 100 * max_intensity
    peaks = local_peaks(f1, intensity, threshold)
    if len(peaks) == 0:
        return [0.0], "-", 5, peaks
    peaks_otp = peaks
    resolution = abs(f2[0] - f2[1])
    one_zero_key = np.array([1 if test_trace_jres(f2, f1, spectrum, peak_f2, p) < 2 * resolution
                             else 0 for p in peaks[:, 0]])
    if not one_zero_key.any():
        return [0.0], "-", one_zero_key, peaks_otp
    peaks = peaks[one_zero_key == 1]
    n = len(peaks)
    if n > HOYE_MAX_PEAKS:                        # 2^n combinations: too many for a multiplet
        return [], "multiplet", one_zero_key, peaks_otp

    disc = np.floor(peaks[:, 1] / peaks[:, 1].min())
    disc[disc == 0] = 1
    perms = ((np.arange(2 ** n)[:, None] >> np.arange(n)[::-1]) & 1)      # permn([0 1], n)
    perm_peaks = np.unique(disc[None, :] + perms, axis=0)
    total = perm_peaks.sum(axis=1)
    nj_all = np.log2(total)
    perm_peaks = perm_peaks[np.floor(nj_all) == nj_all]
    disc = check_multiplet_symmetry(perm_peaks)

    if np.all(total == 1):
        return [], name_multiplet([]), one_zero_key, peaks_otp
    if disc.size == 0:
        return [], "Multiplet", one_zero_key, peaks_otp
    # nj = log2(sum(discretizedPeaks)): several candidate rows -> vector -> nj = 10
    nj = 10 if (disc.shape[0] > 1 and disc.shape[1] > 1) else int(np.log2(disc.sum()))
    if max(disc.shape) == 1:                      # length(discretizedPeaks) == 1
        return [], "s", one_zero_key, peaks_otp

    jlist = [0.0] * nj
    positions = peaks[:, 0]
    flat = disc.flatten(order="F").astype(float)  # discretizedPeaks(k): linear indexing
    cur = 1
    for k in range(2, max(n, 2) + 1):             # npeaks = length(peaks)
        if flat[k - 1] > 0:
            currj = positions[k - 1] - positions[0]
            count = int(flat[k - 1])
            end = cur + count - 1
            if end > len(jlist):
                jlist.extend([0.0] * (end - len(jlist)))
            jlist[cur - 1:end] = [currj] * count
            flat = substract_same_j_int(positions, flat, currj)
            cur += count
        if cur > nj:
            break
    return jlist, name_multiplet(jlist), one_zero_key, peaks_otp


def peaks_per_spectrum(f2, proj, threshold):
    """Peak picking of every projection. Returns the list of indices and the counts."""
    peaks = [pick_peaks(f2, spectrum, threshold) for spectrum in proj]
    return peaks, np.array([len(p) for p in peaks])


def mean_contour_levels(f2, f1, z):
    """Contour lines of the mean JRES, as COCOA-POD: log-spaced levels (x1.3) from about the
    baseline (80th percentile) up to the maximum. Computed once; the mouse wheel then only
    shows or hides levels. Returns (levels, start threshold, [(x, y) or None per level])."""
    z = np.ma.masked_invalid(z)                      # NaN of the interpolated tilt
    values = z.compressed()
    zmax = values.max()
    start = np.percentile(values, 95)                # what you see at the start
    if start <= 0:
        start = zmax * 0.01
    low = np.percentile(values, 80)                  # the wheel can go down to here
    if not 0 < low < start:
        low = start / 1.3 ** 6
    n = int(np.ceil(np.log(max(zmax, start) / low) / np.log(1.3))) + 1
    levels = low * 1.3 ** np.arange(min(max(n, 10), 80))
    generator = contourpy.contour_generator(f2, f1, z, line_type=contourpy.LineType.Separate)
    segments = []
    for level in levels:
        lines = [line for line in generator.lines(level) if len(line) > 1]
        if not lines:
            segments.append(None)
            continue
        # all lines of one level in one curve, separated by NaN (fast drawing)
        segments.append((np.concatenate([np.append(l[:, 0], np.nan) for l in lines]),
                         np.concatenate([np.append(l[:, 1], np.nan) for l in lines])))
    return levels, start, segments


# =====================================================================
#  Interface
# =====================================================================
def boxed_plot(xlabel, ylabel):
    """Plot with the frame closed on the four sides (MATLAB 'box on')."""
    plot = pg.PlotWidget()
    item = plot.getPlotItem()
    for side in ("top", "right"):
        item.showAxis(side)
        item.getAxis(side).setStyle(showValues=False, tickLength=0)
    for side in ("left", "bottom", "top", "right"):
        item.getAxis(side).setPen(pg.mkPen("k", width=BOX_WIDTH))
        item.getAxis(side).setTextPen("k")
    item.getAxis("left").setWidth(60)                  # same margin -> 1D and 2D ppm aligned
    item.getAxis("right").setWidth(10)                 # room so the right border is not cut
    item.getAxis("top").setHeight(6)
    item.layout.setContentsMargins(2, 2, 8, 2)         # small margin outside the box
    item.setLabel("bottom", xlabel)
    item.setLabel("left", ylabel)
    item.getViewBox().invertX(True)                    # ppm decreasing to the right
    return plot


class AssignDelegate(QStyledItemDelegate):
    """Cells keep their status colour when selected; the selected spectrum (column) and the
    selected reference peak (row) get a black frame, and the selected cell a thicker one."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.row = self.column = -1

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        opt.state &= ~QStyle.StateFlag.State_Selected          # no blue selection colour
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        super().paint(painter, opt, index)
        in_column, in_row = index.column() == self.column, index.row() == self.row
        if not (in_column or in_row):
            return
        painter.save()
        painter.setPen(QPen(QColor(0, 0, 0), 2))
        if in_column:                                             # column frame
            rect = option.rect.adjusted(1, 0, -1, 0)
            painter.drawLine(rect.topLeft(), rect.bottomLeft())
            painter.drawLine(rect.topRight(), rect.bottomRight())
        if in_row:                                                # row frame
            rect = option.rect.adjusted(0, 1, 0, -1)
            painter.drawLine(rect.topLeft(), rect.topRight())
            painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        if in_column and in_row:                                  # selected cell
            painter.setPen(QPen(QColor(0, 0, 0), 3))
            painter.drawRect(option.rect.adjusted(1, 1, -2, -2))
        painter.restore()


class ConcatenatedView(QWidget):
    """Concatenated F1 traces of the assigned peaks (inside the main window): 1D (all spectra)
    on top and bitmap (jet, blue = 0) below, same x: point = position * n_F1 + F1 point.
    Aligned peaks give vertical stripes. on_click(spectrum, position) is called on a click."""

    def __init__(self, on_click=None):
        super().__init__()
        self.on_click = on_click
        self.traces = None
        self.curves = {}
        self.selected = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)               # no grey band between the 1D and the bitmap (Save fig.)
        self.plot_1d = boxed_plot("", "Intensity")
        self.plot_1d.getPlotItem().getViewBox().invertX(False)
        self.plot_map = boxed_plot("Reference peak (ppm): its F1 trace, one after the other "
                                   "(high ppm on the left)", "Spectrum")
        vb = self.plot_map.getPlotItem().getViewBox()
        vb.invertX(False)
        vb.invertY(True)
        self.plot_map.setXLink(self.plot_1d)
        self.image = pg.ImageItem()
        self.image.setLookupTable(jet_lut())
        self.plot_map.addItem(self.image)
        self.row_mark = QGraphicsRectItem()                 # selected spectrum in the bitmap
        self.row_mark.setPen(pg.mkPen((255, 255, 255), width=2))
        self.row_mark.setBrush(pg.mkBrush(None))
        self.row_mark.setZValue(20)
        self.row_mark.hide()
        self.plot_map.addItem(self.row_mark)
        self.plot_map.scene().sigMouseClicked.connect(self.mouse_clicked)
        layout.addWidget(self.plot_1d, 2)
        layout.addWidget(self.plot_map, 3)
        self.info = QLabel()
        self.info.setWordWrap(True)                 # long text must not widen the window
        layout.addWidget(self.info)

    def show_traces(self, traces, ref_ppm, n_f1, reference):
        self.traces, self.n_f1, self.reference = traces, n_f1, reference
        n_spectra, n_points = traces.shape
        n_peaks = n_points // n_f1
        x = np.arange(n_points)
        self.x = x

        self.plot_1d.clear()
        for line in getattr(self, "map_lines", []):      # separators of the previous bitmap
            self.plot_map.removeItem(line)
        self.map_lines = []
        self.curves = {}
        for s in range(n_spectra):
            if s != reference:
                self.curves[s] = self.plot_1d.plot(
                    x, traces[s], pen=pg.mkPen(pg.intColor(s, hues=max(n_spectra, 7)), width=1))
        self.curves[reference] = self.plot_1d.plot(x, traces[reference],
                                                   pen=pg.mkPen(**REFERENCE_PEN))
        self.plot_1d.setAutoVisible(y=True)        # intensity follows the zoomed traces
        self.plot_1d.enableAutoRange(axis="y")

        # bitmap: blue = 0, red = high (99.5 percentile, so a few huge peaks do not hide the rest)
        top = float(np.percentile(traces, 99.5))
        self.levels = (0.0, top if top > 0 else 1.0)
        self.image.setImage(traces.T, levels=self.levels)
        self.image.setRect(QRectF(-0.5, 0.5, n_points, n_spectra))
        self.selected = None
        self.row_mark.hide()

        # a line between traces, labels with the reference peak (ppm) at the centre
        for plot in (self.plot_1d, self.plot_map):
            for k in range(1, n_peaks):
                line = pg.InfiniteLine(k * n_f1 - 0.5, angle=90,
                                       pen=pg.mkPen((255, 255, 255) if plot is self.plot_map
                                                    else (160, 160, 160), width=1,
                                                    style=Qt.PenStyle.DotLine))
                plot.addItem(line)
                if plot is self.plot_map:
                    self.map_lines.append(line)
        step = max(1, int(np.ceil(n_peaks / 14)))
        ticks = [[(k * n_f1 + n_f1 / 2, f"{ref_ppm[k]:.3f}") for k in range(0, n_peaks, step)],
                 [(k * n_f1 + n_f1 / 2, f"{ref_ppm[k]:.3f}") for k in range(n_peaks) if k % step]]
        # (the second level is shown when you zoom in and there is room for every label)
        for plot in (self.plot_1d, self.plot_map):
            plot.getPlotItem().getAxis("bottom").setTicks(ticks)
        self.plot_1d.setXRange(-0.5, n_points - 0.5, padding=0)
        self.plot_map.setYRange(0.5, n_spectra + 0.5, padding=0)
        self.info.setText(f"{n_spectra} spectra x {n_peaks} reference peaks x {n_f1} F1 points = "
                          f"{n_points} points per row  |  reference: spectrum {reference + 1} "
                          "(dashed blue)  |  colour: 0 (blue) to the 99.5 percentile (red)  |  "
                          "click the bitmap to select the cell in the table")

    def reset(self):
        """Everything: all traces, all spectra, intensity auto."""
        if self.traces is None:
            return
        self.plot_1d.setXRange(-0.5, self.traces.shape[1] - 0.5, padding=0)
        self.plot_1d.enableAutoRange(axis="y")
        self.plot_map.setYRange(0.5, self.traces.shape[0] + 0.5, padding=0)

    def update_row(self, s):
        """A spectrum changed by hand: redraw its curve and its bitmap row."""
        self.curves[s].setData(self.x, self.traces[s])
        self.image.setImage(self.traces.T, levels=self.levels, autoLevels=False)

    def select(self, s=None, position=None):
        """Mark the spectrum row (white box, thicker curve) and zoom to a block."""
        if self.selected is not None and self.selected != self.reference and self.selected in self.curves:
            self.curves[self.selected].setPen(
                pg.mkPen(pg.intColor(self.selected, hues=max(len(self.traces), 7)), width=1))
        self.selected = s
        if s is not None:
            if s != self.reference:
                self.curves[s].setPen(pg.mkPen("k", width=2.5))
                self.curves[s].setZValue(10)
            self.row_mark.setRect(QRectF(-0.5, s + 0.5, self.traces.shape[1], 1))
            self.row_mark.show()
        if position is not None:
            n = self.n_f1
            self.plot_1d.setXRange(position * n - 0.5, (position + 1) * n - 0.5, padding=0.05)

    def mouse_clicked(self, ev):
        if self.traces is None or self.on_click is None:
            return
        vb = self.plot_map.getPlotItem().getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        point = vb.mapSceneToView(ev.scenePos())
        s = int(round(point.y())) - 1
        position = int(point.x() + 0.5) // self.n_f1
        if 0 <= s < self.traces.shape[0] and 0 <= position < self.traces.shape[1] // self.n_f1:
            self.on_click(s, position)


class RebuiltView(QWidget):
    """1D rebuilt spectra (F2 in ppm): 1D (all spectra) on top and bitmap (jet, blue = 0) below.
    A click in the bitmap selects that spectrum and the closest reference peak:
    on_click(spectrum, position in the concatenated order)."""

    def __init__(self, on_click=None):
        super().__init__()
        self.on_click = on_click
        self.spectra = None
        self.curves = {}
        self.selected = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)               # no grey band between the 1D and the bitmap (Save fig.)
        self.plot_1d = boxed_plot("", "Intensity")
        self.plot_map = boxed_plot("Chemical shift (ppm)", "Spectrum")
        vb = self.plot_map.getPlotItem().getViewBox()
        vb.invertY(True)
        self.plot_map.setXLink(self.plot_1d)
        self.image = pg.ImageItem()
        self.image.setLookupTable(jet_lut())
        self.plot_map.addItem(self.image)
        self.row_mark = QGraphicsRectItem()
        self.row_mark.setPen(pg.mkPen((255, 255, 255), width=2))
        self.row_mark.setBrush(pg.mkBrush(None))
        self.row_mark.setZValue(20)
        self.row_mark.hide()
        self.plot_map.addItem(self.row_mark)
        self.plot_map.scene().sigMouseClicked.connect(self.mouse_clicked)
        layout.addWidget(self.plot_1d, 2)
        layout.addWidget(self.plot_map, 3)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

    def show_spectra(self, spectra, f2, ref_ppm, n_f1, reference):
        """spectra: n spectra x n F2; ref_ppm: reference peaks used (concatenated order)."""
        self.spectra, self.reference, self.ref_ppm = spectra, reference, np.asarray(ref_ppm)
        self.f2 = np.asarray(f2, dtype=float)
        self.sort = np.argsort(self.f2)                    # image needs ascending ppm
        n_spectra = spectra.shape[0]
        self.step = float(abs(self.f2[1] - self.f2[0]))
        self.window = n_f1 * self.step                     # width of one F1 trace (ppm)

        self.plot_1d.clear()
        self.curves = {}
        for s in range(n_spectra):
            if s != reference:
                self.curves[s] = self.plot_1d.plot(
                    self.f2, spectra[s],
                    pen=pg.mkPen(pg.intColor(s, hues=max(n_spectra, 7)), width=1))
        self.curves[reference] = self.plot_1d.plot(self.f2, spectra[reference],
                                                   pen=pg.mkPen(**REFERENCE_PEN))
        self.plot_1d.setAutoVisible(y=True)
        self.plot_1d.enableAutoRange(axis="y")

        top = float(np.percentile(spectra, 99.5))
        self.levels = (0.0, top if top > 0 else 1.0)
        self.image.setImage(spectra[:, self.sort].T, levels=self.levels)
        lo, hi = float(self.f2.min()), float(self.f2.max())
        self.image.setRect(QRectF(lo - self.step / 2, 0.5, hi - lo + self.step, n_spectra))
        self.selected = None
        self.row_mark.hide()

        # zoom to the region with reference peaks
        margin = self.window
        self.plot_1d.setXRange(float(self.ref_ppm.min()) - margin,
                               float(self.ref_ppm.max()) + margin, padding=0)
        self.plot_map.setYRange(0.5, n_spectra + 0.5, padding=0)
        self.info.setText(f"{n_spectra} spectra x {len(self.ref_ppm)} reference peaks: each F1 "
                          "trace centred on its reference peak and summed  |  reference: spectrum "
                          f"{reference + 1} (dashed blue)  |  colour: 0 (blue) to the 99.5 "
                          "percentile (red)  |  click the bitmap to select the cell in the table")

    def reset(self):
        """Whole spectrum (all F2), all spectra, intensity auto."""
        if self.spectra is None:
            return
        self.plot_1d.setXRange(float(self.f2.min()), float(self.f2.max()), padding=0)
        self.plot_1d.enableAutoRange(axis="y")
        self.plot_map.setYRange(0.5, self.spectra.shape[0] + 0.5, padding=0)

    def update_row(self, s, row):
        self.spectra[s] = row
        self.curves[s].setData(self.f2, row)
        self.image.setImage(self.spectra[:, self.sort].T, levels=self.levels, autoLevels=False)

    def select(self, s=None, position=None):
        if (self.selected is not None and self.selected != self.reference
                and self.selected in self.curves):
            self.curves[self.selected].setPen(
                pg.mkPen(pg.intColor(self.selected, hues=max(len(self.spectra), 7)), width=1))
            self.curves[self.selected].setZValue(0)
        self.selected = s
        if s is not None:
            if s != self.reference:
                self.curves[s].setPen(pg.mkPen("k", width=2.5))
                self.curves[s].setZValue(10)
            lo, hi = float(self.f2.min()), float(self.f2.max())
            self.row_mark.setRect(QRectF(lo - self.step / 2, s + 0.5, hi - lo + self.step, 1))
            self.row_mark.show()
        if position is not None:
            centre = float(self.ref_ppm[position])
            self.plot_1d.setXRange(centre - self.window, centre + self.window, padding=0)

    def mouse_clicked(self, ev):
        if self.spectra is None or self.on_click is None:
            return
        vb = self.plot_map.getPlotItem().getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        point = vb.mapSceneToView(ev.scenePos())
        s = int(round(point.y())) - 1
        if 0 <= s < self.spectra.shape[0] and len(self.ref_ppm):
            position = int(np.argmin(np.abs(self.ref_ppm - point.x())))   # closest reference peak
            self.on_click(s, position)


class SaveFigureDialog(QDialog):
    """Options for Save fig. (as COCOA-POD): what to save, width and resolution (dpi).
    The height follows the proportions on the screen: resize the window first to change them."""

    TARGETS = ["Plots: 1D + 2D / bitmap", "2D / bitmap", "1D plot", "Whole window"]

    def __init__(self, parent, size_of):
        super().__init__(parent)
        self.setWindowTitle("Save figure")
        self.size_of = size_of            # function: target name -> (width, height) on screen
        form = QFormLayout(self)

        self.target = QComboBox()
        self.target.addItems(self.TARGETS)
        form.addRow("Save:", self.target)

        self.width_cm = QDoubleSpinBox()
        self.width_cm.setRange(2, 100)
        self.width_cm.setDecimals(1)
        self.width_cm.setSingleStep(0.5)
        self.width_cm.setValue(17.0)
        self.width_cm.setSuffix(" cm")
        self.width_cm.setToolTip("17 cm = full page width (double column)\n8.5 cm = one column")
        form.addRow("Width:", self.width_cm)

        self.dpi = QComboBox()
        self.dpi.setEditable(True)
        self.dpi.addItems(["150", "300", "600", "1200"])
        self.dpi.setCurrentText("300")
        form.addRow("Resolution (dpi):", self.dpi)

        self.info = QLabel()
        self.info.setStyleSheet("color: gray;")
        form.addRow("", self.info)
        note = QLabel("Height keeps the proportions on the screen.\n"
                      "Format from the file name: .png, .tif, .jpg or .pdf (vector).")
        note.setStyleSheet("color: gray; font-size: 9pt;")
        form.addRow(note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        for signal in (self.target.currentIndexChanged, self.width_cm.valueChanged,
                       self.dpi.currentTextChanged):
            signal.connect(self.update_info)
        self.update_info()

    def get_dpi(self):
        try:
            return max(50, min(2400, int(float(self.dpi.currentText()))))
        except ValueError:
            return 300

    def update_info(self, *args):
        w, h = self.size_of(self.target.currentText())
        width_cm = self.width_cm.value()
        height_cm = width_cm * h / w if w else 0
        dpi = self.get_dpi()
        px_w, px_h = round(width_cm / 2.54 * dpi), round(height_cm / 2.54 * dpi)
        self.info.setText(f"{width_cm:.1f} x {height_cm:.1f} cm  ->  {px_w} x {px_h} pixels "
                          f"at {dpi} dpi")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MAPA")
        self.data = None
        self.mean_contours = []
        self.peak_arrow = None
        self.tolerance_bars = None
        self.peaks = self.peak_counts = self.reference = self.tolerances = None
        self.deleted = set()            # reference peaks (numbers k) deleted by the user

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # ---- plots: (B) p-JRES projections on top, (A) 2D JRES below, linked in F2 ----
        self.proj_plot = boxed_plot("", "Intensity")
        self.proj_plot.setTitle("(B) p-JRES")
        self.jres_plot = boxed_plot("Chemical shift (ppm)", "F1 (ppm)")
        self.jres_plot.setTitle("(A) 2D JRES")
        vb = self.jres_plot.getPlotItem().getViewBox()
        vb.invertY(True)                                                    # YDir reverse
        self.jres_plot.getPlotItem().getAxis("left").enableAutoSIPrefix(False)   # ppm, not x0.001
        self.jres_plot.setXLink(self.proj_plot)
        plots = QWidget()
        plots_layout = QVBoxLayout(plots)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.addWidget(self.proj_plot, 1)
        plots_layout.addWidget(self.jres_plot, 1)

        # Peak table of the reference (as peak_table in MATLAB): shown after the peak picking
        self.peak_table = QTableWidget(0, 5)
        self.peak_table.setHorizontalHeaderLabels(
            ["δ (ppm)", "Intensity", "Mult.", "Test (f1,f2)", "Tolerance"])
        self.peak_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.peak_table.verticalHeader().setVisible(False)
        self.peak_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.peak_table.setToolTip("Peaks of the reference spectrum.\n"
                                   "Double click a Tolerance to change it for that peak (points in F2).")
        self.peak_table.itemChanged.connect(self.tolerance_edited)
        self.peak_table.setMinimumWidth(380)
        self.peak_table.currentCellChanged.connect(lambda row, *a: self.show_trace(row))
        self.peak_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.peak_table.customContextMenuRequested.connect(
            lambda pos: self.delete_menu(self.peak_table, pos, from_assign=False))

        # F1 trace of the peak selected in the table (above the table)
        self.trace_plot = boxed_plot("F1 (ppm)", "")
        self.trace_plot.getPlotItem().getViewBox().invertX(False)          # f1 from - to +
        self.trace_plot.getPlotItem().getAxis("left").setStyle(showValues=False, tickLength=0)
        self.trace_plot.getPlotItem().getAxis("bottom").enableAutoSIPrefix(False)
        self.trace_plot.setTitle("F1 trace: select a peak in the table")

        self.side = QSplitter(Qt.Orientation.Vertical)
        self.side.addWidget(self.trace_plot)
        self.side.addWidget(self.peak_table)
        self.side.setStretchFactor(0, 2)
        self.side.setStretchFactor(1, 3)

        # F1 traces view (after Compare traces): concatenated traces + assignment table
        self.concat_view = ConcatenatedView(on_click=self.bitmap_clicked)
        self.rebuilt_view = RebuiltView(on_click=self.bitmap_clicked)
        assign_panel = QWidget()
        assign_layout = QVBoxLayout(assign_panel)
        assign_layout.setContentsMargins(0, 0, 0, 0)
        self.assign_legend = QLabel()
        self.assign_legend.setWordWrap(True)
        assign_layout.addWidget(self.assign_legend)
        self.assign_table = QTableWidget(0, 0)
        self.assign_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.assign_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.assign_table.setToolTip("Rows: reference peaks. Column 1: reference spectrum; then one "
                                     "column per spectrum with\nthe δ of its assigned peak (colour = "
                                     "status). Click: zoom to that trace. Double click:\nchange "
                                     "the assigned peak (swapped automatically if it is already used).")
        self.assign_delegate = AssignDelegate(self.assign_table)
        self.assign_table.setItemDelegate(self.assign_delegate)
        self.assign_table.cellClicked.connect(self.assign_cell_clicked)
        self.assign_table.cellDoubleClicked.connect(self.assign_cell_double_clicked)
        self.assign_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.assign_table.customContextMenuRequested.connect(
            lambda pos: self.delete_menu(self.assign_table, pos, from_assign=True))
        self.assign_table.verticalHeader().setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self.assign_table.verticalHeader().customContextMenuRequested.connect(
            lambda pos: self.delete_menu(self.assign_table, pos, from_assign=True, header=True))
        assign_layout.addWidget(self.assign_table, 1)

        self.left_stack = QStackedWidget()   # 0: p-JRES + 2D JRES, 1: F1 traces, 2: 1D rebuilt
        self.left_stack.addWidget(plots)
        self.left_stack.addWidget(self.concat_view)
        self.left_stack.addWidget(self.rebuilt_view)
        self.right_stack = QStackedWidget()  # 0: F1 trace + peak table, 1: assignments (1 and 2)
        self.right_stack.addWidget(self.side)
        self.right_stack.addWidget(assign_panel)
        self.right_stack.hide()

        self.splitter = splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.left_stack)
        splitter.addWidget(self.right_stack)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        # 2D mouse: wheel = contour levels (as COCOA-POD), drag = pan / zoom (View panel)
        vb.wheelEvent = self.contour_wheel       # only the 2D plot (not the whole window)
        self.zoom_axis = None      # None = normal, 'x' = horizontal zoom, 'y' = vertical zoom
        self.sel_rect = None       # selection band while dragging
        self.sel_plot = None       # plot that holds it
        # plots that follow the View panel mouse mode (2D JRES, and 1D + bitmap of the
        # F1 traces and 1D rebuilt views)
        self.mode_plots = [self.jres_plot, self.concat_view.plot_1d, self.concat_view.plot_map,
                           self.rebuilt_view.plot_1d, self.rebuilt_view.plot_map]
        for plot in self.mode_plots:
            plot_vb = plot.getViewBox()
            plot_vb.mouseDragEvent = (lambda ev, axis=None, plot=plot,
                                      orig=plot_vb.mouseDragEvent:
                                      self.mouse_drag(ev, axis, plot, orig))

        # ---- control panels ----
        controls = QHBoxLayout()
        layout.addLayout(controls)
        group_style = "QGroupBox {font-weight: bold; font-size: 11pt}"

        # Import data
        box = QGroupBox("Import data")
        box.setStyleSheet(group_style)
        row = QHBoxLayout(box)
        self.file_type = QComboBox()
        self.file_type.addItems([".csv (MestReNova, one file per spectrum)",
                                 ".mat (MATLAB: jres_data, jres_f1, jres_f2)"])
        self.file_type.setToolTip("File type, as the csv/mat menu of MATLAB MAPA")
        row.addWidget(self.file_type)
        self.load_button = QPushButton("Load JRES")
        self.load_button.clicked.connect(self.load_jres)
        row.addWidget(self.load_button)
        controls.addWidget(box, 2)

        # View (same as COCOA-POD)
        view_box = QGroupBox("View")
        view_box.setStyleSheet(group_style)
        view_layout = QVBoxLayout(view_box)
        row_1, row_2, row_3 = QHBoxLayout(), QHBoxLayout(), QHBoxLayout()
        for r in (row_1, row_2, row_3):
            view_layout.addLayout(r)

        self.btn_pan = QPushButton("Pan")
        self.btn_zoom = QPushButton("Box zoom")
        self.btn_hzoom = QPushButton("H zoom")
        self.btn_vzoom = QPushButton("V zoom")
        self.btn_reset = QPushButton("Reset")
        self.btn_pan.setToolTip("Drag to move the plots (2D, bitmaps and their 1D)")
        self.btn_zoom.setToolTip("Drag a rectangle to zoom both axes")
        self.btn_hzoom.setToolTip("Drag left-right to zoom only the ppm axis")
        self.btn_vzoom.setToolTip("Drag up-down to zoom only the vertical axis\n"
                                  "(F1, intensity or spectra in the bitmap)")
        self.btn_reset.setToolTip("Full view of the display shown (p-JRES, F1 traces or 1D rebuilt)")
        for b in (self.btn_pan, self.btn_zoom, self.btn_hzoom, self.btn_vzoom):
            b.setCheckable(True)
        self.btn_pan.clicked.connect(self.set_pan_mode)
        self.btn_zoom.clicked.connect(lambda: self.set_zoom_mode(None))
        self.btn_hzoom.clicked.connect(lambda: self.set_zoom_mode("x"))
        self.btn_vzoom.clicked.connect(lambda: self.set_zoom_mode("y"))
        self.btn_reset.clicked.connect(self.reset_view)
        for b in (self.btn_pan, self.btn_zoom, self.btn_hzoom, self.btn_vzoom, self.btn_reset):
            row_1.addWidget(b)

        # 2D step zoom: (label, x factor, y factor, tooltip); < 1 zooms in, > 1 zooms out
        row_2.addWidget(self.bold_label("2D:"))
        for label, sx, sy, tip in [("X +", 0.8, 1, "Zoom in horizontally (ppm / traces)"),
                                   ("X −", 1.25, 1, "Zoom out horizontally"),
                                   ("Y +", 1, 0.8, "Zoom in vertically (F1 / spectra in the bitmap)"),
                                   ("Y −", 1, 1.25, "Zoom out vertically")]:
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _, sx=sx, sy=sy: self.zoom_step(sx, sy))
            row_2.addWidget(b)

        # 1D stack: intensity zoom (the ppm zoom comes from the 2D, linked axes)
        row_3.addWidget(self.bold_label("1D:"))
        for label, sy, tip in [("Y +", 0.8, "1D: zoom in intensity (baseline fixed)"),
                               ("Y −", 1.25, "1D: zoom out intensity")]:
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _, sy=sy: self.zoom_1d(sy))
            row_3.addWidget(b)
        row_3.addStretch(1)
        self.save_fig_button = QPushButton("Save fig.")
        self.save_fig_button.setToolTip("Save the plots of the display shown: choose the width "
                                        "(cm) and the resolution (dpi)")
        self.save_fig_button.clicked.connect(self.save_figure)
        row_3.addWidget(self.save_fig_button)
        row_4 = QHBoxLayout()
        view_layout.addLayout(row_4)
        row_4.addWidget(self.bold_label("Display:"))
        self.display_pjres = QRadioButton("p-JRES")
        self.display_traces = QRadioButton("F1 traces")
        self.display_rebuilt = QRadioButton("1D rebuilt")
        self.display_rebuilt.setToolTip("Every F1 trace centred on its reference peak and summed: "
                                        "aligned 1H spectra\n(1D and bitmap), with the assignment "
                                        "table (after Compare traces)")
        self.display_pjres.setToolTip("p-JRES projections and 2D JRES, with the peak table")
        self.display_traces.setToolTip("Concatenated F1 traces (1D and bitmap) and the assignment "
                                       "table (after Compare traces)")
        self.display_group = QButtonGroup(self)
        for i, button in enumerate((self.display_pjres, self.display_traces,
                                    self.display_rebuilt)):
            self.display_group.addButton(button, i)
            row_4.addWidget(button)
        self.display_pjres.setChecked(True)
        self.display_traces.setEnabled(False)
        self.display_rebuilt.setEnabled(False)
        self.display_group.idClicked.connect(self.set_display)
        row_4.addStretch(1)
        controls.addWidget(view_box, 3)

        # Peak picking (third panel): reference_Callback of MATLAB
        pick_box = QGroupBox("Peak picking")
        pick_box.setStyleSheet(group_style)
        pick_layout = QVBoxLayout(pick_box)
        pick_row_1, pick_row_2 = QHBoxLayout(), QHBoxLayout()
        pick_layout.addLayout(pick_row_1)
        pick_layout.addLayout(pick_row_2)

        pick_row_1.addWidget(QLabel("Threshold"))
        self.threshold_box = QLineEdit(f"{DEFAULT_THRESHOLD:g}")
        self.threshold_box.setMaximumWidth(55)
        self.threshold_box.setToolTip("Peaks higher than this value in each p-JRES (normalised to 100).\n"
                                      "Enter = peak picking.")
        self.threshold_box.returnPressed.connect(self.run_peak_picking)
        pick_row_1.addWidget(self.threshold_box)
        pick_row_1.addWidget(QLabel("Tolerance"))
        self.tolerance_box = QLineEdit(str(DEFAULT_TOLERANCE))
        self.tolerance_box.setMaximumWidth(45)
        self.tolerance_box.setToolTip("Points in F2 around each reference peak (whole number).\n"
                                      "Enter = same tolerance for all the peaks of the table.")
        self.tolerance_box.returnPressed.connect(self.apply_tolerance_to_all)
        pick_row_1.addWidget(self.tolerance_box)
        self.pick_button = QPushButton("Peak picking")
        self.pick_button.setToolTip("Peaks of every p-JRES; the spectrum with the most peaks\n"
                                    "is the reference (you can choose another one below).")
        self.pick_button.clicked.connect(self.run_peak_picking)
        pick_row_1.addWidget(self.pick_button)

        pick_row_2.addWidget(QLabel("Reference"))
        self.reference_combo = QComboBox()
        self.reference_combo.setToolTip("Spectra and their number of peaks.\n"
                                        "The one with the most peaks is chosen; pick another to change it.")
        self.reference_combo.activated.connect(self.reference_chosen)
        pick_row_2.addWidget(self.reference_combo, 1)
        controls.addWidget(pick_box, 3)

        # Trace comparison (fourth panel): Approve_trace of MATLAB, correlation only
        comp_box = QGroupBox("Trace comparison")
        comp_box.setStyleSheet(group_style)
        comp_layout = QVBoxLayout(comp_box)
        comp_row_1 = QHBoxLayout()
        comp_layout.addLayout(comp_row_1)
        comp_row_1.addWidget(QLabel("Corr thr"))
        self.corr_box = QLineEdit(f"{DEFAULT_CORR_THRESHOLD:g}")
        self.corr_box.setMaximumWidth(50)
        self.corr_box.setToolTip("A peak is a match if the correlation of its 45° F1 trace with\n"
                                 "the reference trace is at least this value (0-1). Enter = compare.")
        self.corr_box.returnPressed.connect(self.run_comparison)
        comp_row_1.addWidget(self.corr_box)
        self.compare_button = QPushButton("Compare traces")
        self.compare_button.setToolTip(
            "Every spectrum vs the reference: peaks inside each tolerance, 45° F1 traces of\n"
            "the NOT tilted spectra, Pearson correlation, best r wins (near-equal r: closest\n"
            "in F2), a peak is used only once. Shows the F1 traces view.")
        self.compare_button.clicked.connect(self.run_comparison)
        comp_row_1.addWidget(self.compare_button)
        comp_row_2 = QHBoxLayout()
        comp_layout.addLayout(comp_row_2)
        self.export_button = QPushButton("Export")
        self.export_button.setToolTip(
            "Save the 1D rebuilt spectra and the concatenated F1 traces as tab-separated .csv\n"
            "(first column x, one column per spectrum): open them in the STOCSY 1D app.")
        self.export_button.clicked.connect(self.export_data)
        self.export_button.setEnabled(False)
        comp_row_2.addWidget(self.export_button)
        comp_row_2.addStretch(1)
        comp_layout.addStretch(1)
        controls.addWidget(comp_box, 2)
        controls.addStretch(1)
        self.comparison = None
        self.concat_order = None

        self.set_pan_mode()
        self.statusBar().showMessage("Choose the file type and press Load JRES")
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1400, int(screen.width() * 0.95)), min(850, int(screen.height() * 0.9)))

    @staticmethod
    def bold_label(text):
        label = QLabel(text)
        label.setStyleSheet("font-weight: bold;")
        return label

    # ---------------- LOAD ----------------
    def load_jres(self):
        csv = self.file_type.currentIndex() == 0
        if csv:
            paths, _ = QFileDialog.getOpenFileNames(self, "Select the JRES spectra", "",
                                                    "CSV files (*.csv)")
            if not paths:
                return
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Select MATLAB file", "",
                                                  "MATLAB files (*.mat)")
            if not path:
                return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if csv:
                def progress(i, n):
                    self.statusBar().showMessage(f"Reading spectrum {i} of {n} ...")
                    QApplication.processEvents()
                f1, f2, cube = load_csv_set(sorted(paths), progress)
            else:
                self.statusBar().showMessage("Reading the .mat file ...")
                QApplication.processEvents()
                f1, f2, cube = load_mat(path)
        except Exception as error:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Error", f"Could not read the data:\n{error}")
            return
        QApplication.restoreOverrideCursor()

        interpolate = False
        if needs_interpolation(f1, f2):
            answer = QMessageBox.question(
                self, "User Question", INTERPOLATION_QUESTION,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes)
            interpolate = answer == QMessageBox.StandardButton.Yes

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.statusBar().showMessage("Tilting and symmetrizing ...")
        QApplication.processEvents()
        try:
            self.data = prepare_dataset(f1, f2, cube, interpolate)
            self.mean_levels, self.mean_threshold, self.mean_segments = mean_contour_levels(
                self.data["f2"], self.data["f1"], self.data["mean_jres"])
        finally:
            QApplication.restoreOverrideCursor()

        self.reset_peak_picking()
        self.draw_projections()
        self.draw_mean_jres()
        self.reset_view()
        n1, n2, ns = self.data["raw"].shape
        self.statusBar().showMessage(
            f"{ns} spectra, F1 {n1} x F2 {n2} points  |  tilt "
            f"{'with' if interpolate else 'without'} interpolation + symmetrized  |  "
            "mouse wheel on the 2D: contour levels")

    # ---------------- PLOTS ----------------
    def draw_projections(self):
        """(B) p-JRES: projection of every tilted spectrum, normalised to 100.
        After the peak picking (as MATLAB): the reference dashed blue on top, with
        purple circles on its peaks."""
        plot = self.proj_plot
        plot.clear()
        self.peak_arrow = None                 # removed by clear()
        self.tolerance_bars = None
        f2, proj = self.data["f2"], self.data["proj"]
        n = len(proj)
        ref = self.reference
        for i, spectrum in enumerate(proj):
            if i != ref:
                plot.plot(f2, spectrum, pen=pg.mkPen(pg.intColor(i, hues=max(n, 7)), width=1),
                          connect="finite")
        if ref is not None:
            plot.plot(f2, proj[ref], pen=pg.mkPen(**REFERENCE_PEN), connect="finite")
            peaks = self.peaks[ref]
            plot.addItem(pg.ScatterPlotItem(
                f2[peaks], proj[ref][peaks], symbol="o", size=10,
                pen=pg.mkPen(PEAK_COLOR, width=2), brush=pg.mkBrush(None)))
            self.draw_tolerance_bars()
        plot.setAutoVisible(y=True)          # y range follows the visible ppm window
        plot.enableAutoRange(axis="y")

    # ---------------- TRACE COMPARISON (Approve_trace_Callback) ----------------
    def comparison_outdated(self):
        """Peaks, reference or tolerances changed: the comparison must be run again."""
        if getattr(self, "comparison", None) is not None:
            self.comparison = None
            self.display_traces.setEnabled(False)
            self.display_rebuilt.setEnabled(False)
            self.export_button.setEnabled(False)
            self.set_display(0)
            self.assign_table.setRowCount(0)
            self.assign_table.setColumnCount(0)
            self.statusBar().showMessage("Peaks, reference or tolerances changed: "
                                         "press Compare traces again")

    def set_display(self, index):
        """0 = p-JRES + 2D JRES (+ peak table), 1 = F1 traces, 2 = 1D rebuilt (+ assignment
        table for both)."""
        if index > 0 and self.comparison is None:
            index = 0
        self.display_group.button(index).setChecked(True)
        self.left_stack.setCurrentIndex(index)
        self.right_stack.setCurrentIndex(min(index, 1))
        if index > 0 and self.right_stack.isHidden():
            self.right_stack.show()
        if not self.right_stack.isHidden():          # assignment table twice as wide
            width = ASSIGN_TABLE_WIDTH if index > 0 else 400
            total = sum(self.splitter.sizes())
            self.splitter.setSizes([max(total - width, 300), width])

    def run_comparison(self):
        if self.reference is None:
            QMessageBox.warning(self, "Trace comparison", "Run the Peak picking first")
            return
        corr_threshold = self.read_number(self.corr_box, DEFAULT_CORR_THRESHOLD, 0, 1, "Corr thr")
        threshold = self.read_number(self.threshold_box, DEFAULT_THRESHOLD, 0, 100, "Threshold")
        if corr_threshold is None or threshold is None:
            return

        def progress(i, n):
            self.statusBar().showMessage(f"Comparing traces: spectrum {i} of {n} ...")
            QApplication.processEvents()

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.comparison = compare_traces(
                self.data, self.reference, self.peaks[self.reference], self.tolerances,
                threshold, corr_threshold=corr_threshold, skip=set(self.deleted),
                progress=progress)
            ref_ppm = self.data["f2"][self.comparison["ref_peaks"]]
            self.table_order = [int(k) for k in np.argsort(ref_ppm)[::-1]]   # high ppm first
            self.build_concatenated()
            self.fill_assign_table()
        finally:
            QApplication.restoreOverrideCursor()
        self.display_traces.setEnabled(True)
        self.display_rebuilt.setEnabled(True)
        self.export_button.setEnabled(True)
        self.set_display(1)
        self.statusBar().showMessage("Trace comparison done  |  " + self.status_counts_text())

    def build_concatenated(self):
        """Concatenated traces of the reference peaks that are not deleted (table order)."""
        ref_ppm = self.data["f2"][self.comparison["ref_peaks"]]
        self.concat_order = [k for k in self.table_order if not self.comparison["deleted"][k]]
        if not self.concat_order:
            for view in (self.concat_view, self.rebuilt_view):
                view.plot_1d.clear()
                view.image.clear()
            self.concat_traces = self.rebuilt = None
            return
        self.concat_traces = concatenated_traces(self.data, self.comparison["assigned"],
                                                 self.concat_order)
        self.concat_view.show_traces(self.concat_traces, ref_ppm[self.concat_order],
                                     len(self.data["f1"]), self.reference)
        self.rebuilt = rebuilt_spectra(self.data, self.comparison["assigned"],
                                       self.comparison["ref_peaks"], self.concat_order)
        self.rebuilt_view.show_spectra(self.rebuilt, self.data["f2"], ref_ppm[self.concat_order],
                                       len(self.data["f1"]), self.reference)

    def status_counts_text(self):
        status = self.comparison["status"]
        others = np.arange(status.shape[0]) != self.reference
        text = ", ".join(f"{STATUS_NAMES[c]} {int(np.sum(status[others] == c))}"
                         for c in range(1, ST_DELETED))
        n_deleted = int(self.comparison["deleted"].sum())
        return text + (f", deleted reference peaks {n_deleted}" if n_deleted else "")

    # ---- assignment table: rows = reference peaks, columns = reference + other spectra ----
    def assign_columns(self):
        n = self.comparison["status"].shape[0]
        return [self.reference] + [s for s in range(n) if s != self.reference]

    def fill_assign_table(self):
        columns = self.assign_columns()
        table = self.assign_table
        table.clear()
        table.setRowCount(len(self.table_order))
        table.setColumnCount(len(columns))
        table.setHorizontalHeaderLabels([f"Ref ({s + 1})" if s == self.reference else str(s + 1)
                                         for s in columns])
        table.setVerticalHeaderLabels([str(p + 1) for p in range(len(self.table_order))])
        for row, k in enumerate(self.table_order):
            for col, s in enumerate(columns):
                table.setItem(row, col, self.assign_item(s, k))
        self.set_assign_column_widths()
        self.assign_delegate.row = self.assign_delegate.column = -1
        self.update_assign_legend()

    def set_assign_column_widths(self):
        """Every column wide enough for a bold number with 3 decimals ("10.000"), measured with
        the font of this computer (resizeColumnsToContents can leave them too narrow)."""
        table = self.assign_table
        font = QFont(table.font())
        font.setBold(True)
        width = QFontMetrics(font).horizontalAdvance("▶ 10.000") + 14
        ref_width = max(width, QFontMetrics(font).horizontalAdvance(
            f"▶ Ref ({self.reference + 1})") + 14)
        table.horizontalHeader().setMinimumSectionSize(width)
        for col in range(table.columnCount()):
            table.setColumnWidth(col, ref_width if col == 0 else width)

    def assign_item(self, s, k):
        result, f2 = self.comparison, self.data["f2"]
        index, ref_index = int(result["assigned"][s, k]), int(result["ref_peaks"][k])
        status = int(result["status"][s, k])
        item = QTableWidgetItem(f"{f2[index]:.3f}")
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        deleted = bool(result["deleted"][k])
        color = np.array(STATUS_COLORS[ST_DELETED if deleted else status])
        light = (color + (255 - color) * 0.45).astype(int)    # lighter, so the text is readable
        if s == self.reference and not deleted:
            light = np.array([185, 185, 185])                 # reference column: grey
        item.setBackground(QBrush(QColor(*light)))
        item.setForeground(QBrush(QColor(0, 0, 0)))           # black text, also in dark mode
        if result["manual"][s, k] or s == self.reference or deleted:
            font = QFont()
            font.setBold(s == self.reference or bool(result["manual"][s, k]))
            font.setItalic(bool(result["manual"][s, k]))
            font.setStrikeOut(deleted)                         # deleted peak: crossed out
            item.setFont(font)
        if deleted:
            item.setToolTip(f"Reference peak {f2[ref_index]:.3f} ppm: DELETED "
                            "(right click to restore)")
            return item
        r = result["corr"][s, k]
        item.setToolTip(
            f"Spectrum {s + 1}\nReference peak {f2[ref_index]:.3f} ppm\n"
            f"Assigned {f2[index]:.3f} ppm (Δ {index - ref_index:+d} points)\n"
            f"r = {'—' if np.isnan(r) else f'{r:.3f}'}\n{STATUS_NAMES[status]}"
            + ("\n(changed by hand)" if result["manual"][s, k] else ""))
        return item

    def update_assign_legend(self):
        status = self.comparison["status"]
        others = np.arange(status.shape[0]) != self.reference
        parts = []
        for code, (color, name) in enumerate(zip(STATUS_COLORS, STATUS_NAMES)):
            if code == ST_DELETED:
                count = int(self.comparison["deleted"].sum())    # reference peaks
                name = "deleted peaks"
            else:
                count = int(np.sum(status[others] == code)) if code else status.shape[1]
            parts.append(f'<span style="color: rgb{color}; font-size: 13pt;">&#9632;</span> '
                         f"{name}: {count}")
        manual = int(self.comparison["manual"].sum())
        self.assign_legend.setText("&nbsp;&nbsp; ".join(parts) +
                                   (f"&nbsp;&nbsp; <b><i>by hand: {manual}</i></b>" if manual else ""))

    def assign_cell_clicked(self, row, col):
        """Click a cell: select that spectrum and zoom to that reference peak's trace."""
        if self.comparison is None:
            return
        self.mark_assign_cell(row, col)
        k = self.table_order[row]
        position = self.concat_order.index(k) if k in self.concat_order else None
        for view in (self.concat_view, self.rebuilt_view):
            view.select(self.assign_columns()[col], position)

    def mark_assign_cell(self, row, col):
        """Black frame on the selected spectrum (column), reference peak (row) and cell; their
        headers in bold with a mark."""
        table = self.assign_table
        old_row, old_col = self.assign_delegate.row, self.assign_delegate.column
        for get, old, new, arrow in ((table.horizontalHeaderItem, old_col, col, "▶ "),
                                     (table.verticalHeaderItem, old_row, row, "▶ ")):
            for index, bold in ((old, False), (new, True)):
                header = get(index) if index >= 0 else None
                if header is None:
                    continue
                font = header.font()
                font.setBold(bold)
                header.setFont(font)
                text = header.text().replace(arrow, "")
                header.setText(arrow + text if bold else text)
        self.assign_delegate.row, self.assign_delegate.column = row, col
        table.viewport().update()

    def bitmap_clicked(self, s, position):
        """Click in the bitmap: select the same cell in the table."""
        col = self.assign_columns().index(s)
        row = self.table_order.index(self.concat_order[position])
        self.assign_table.setCurrentCell(row, col)
        self.assign_table.scrollToItem(self.assign_table.item(row, col))
        self.mark_assign_cell(row, col)
        for view in (self.concat_view, self.rebuilt_view):
            view.select(s, None)

    def assign_cell_double_clicked(self, row, col):
        """Double click: choose another peak of that spectrum for that reference peak."""
        if self.comparison is None:
            return
        s, k = self.assign_columns()[col], int(self.table_order[row])
        if s == self.reference or self.comparison["deleted"][k]:
            return
        f2, result = self.data["f2"], self.comparison
        ref_index = int(result["ref_peaks"][k])
        menu = QMenu(self)
        menu.addSection(f"Spectrum {s + 1}, reference peak {f2[ref_index]:.3f} ppm")
        current = int(result["assigned"][s, k])
        for index, r, user in candidate_peaks(self.data, result, s, k):
            used = "" if user is None or user == k else f"   (now on {f2[result['ref_peaks'][user]]:.3f})"
            mark = "● " if index == current and not result["no_peak"][s, k] else "    "
            action = menu.addAction(f"{mark}{f2[index]:.3f} ppm   Δ {index - ref_index:+d}   "
                                    f"r = {'—' if np.isnan(r) else f'{r:.3f}'}{used}")
            action.setData(index)
        menu.addSeparator()
        none_action = menu.addAction(("● " if result["no_peak"][s, k] else "    ") +
                                     "No peak: use the reference position")
        none_action.setData(-1)
        chosen = menu.exec(self.assign_table.viewport().mapToGlobal(
            self.assign_table.visualItemRect(self.assign_table.item(row, col)).center()))
        if chosen is None:
            return
        index = chosen.data()
        changed = reassign(self.data, result, s, k, None if index == -1 else int(index))
        self.refresh_spectrum(s, changed)
        self.statusBar().showMessage(
            f"Spectrum {s + 1}: reference peak {f2[ref_index]:.3f} ppm changed by hand"
            + (" (swapped with " + ", ".join(f"{f2[result['ref_peaks'][kk]]:.3f}" for kk in changed[1:])
               + ")" if len(changed) > 1 else "") + "  |  " + self.status_counts_text())

    def refresh_spectrum(self, s, changed):
        """After a manual change: table cells, concatenated traces and bitmap of spectrum s."""
        n = len(self.data["f1"])
        col = self.assign_columns().index(s)
        positions = {int(k): p for p, k in enumerate(self.concat_order)}
        for k in changed:
            self.assign_table.setItem(self.table_order.index(int(k)), col, self.assign_item(s, k))
            p = positions.get(int(k))
            if p is None:
                continue
            self.concat_traces[s, p * n:(p + 1) * n] = trace_45(
                self.data["raw"][:, :, s], self.data["f1"], self.data["f2"],
                self.data["f2"][self.comparison["assigned"][s, k]])
        self.concat_view.update_row(s)
        self.concat_view.select(s, None)
        self.rebuilt_view.update_row(s, rebuilt_row(
            self.data["raw"][:, :, s], self.data["f1"], self.data["f2"],
            self.comparison["assigned"][s], self.comparison["ref_peaks"], self.concat_order))
        self.rebuilt_view.select(s, None)
        self.update_assign_legend()

    # ---------------- EXPORT (Exportdata_Callback) ----------------
    def export_data(self):
        """1D rebuilt and concatenated F1 traces as tab-separated .csv for the STOCSY 1D app."""
        if self.comparison is None or self.rebuilt is None:
            QMessageBox.warning(self, "Export", "Run Compare traces first")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export 1D rebuilt (STOCSY 1D format)",
                                              "MAPA_1D_rebuilt.csv", "CSV Files (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        folder, name = os.path.split(path)
        base = name[:-4]
        base = base[:-len("_1D_rebuilt")] if base.endswith("_1D_rebuilt") else base
        traces_path = os.path.join(folder, base + "_F1_traces_concatenated.csv")

        f2 = self.data["f2"]
        order = np.argsort(f2)[::-1]                    # high ppm first, as a MestReNova export
        # concatenated x (MATLAB vector_f1): resolution_f1 * (1 ... n points), written from the
        # high value down so STOCSY 1D (inverted axis) shows the traces in the MAPA order
        n_points = self.concat_traces.shape[1]
        res_f1 = abs(float(self.data["f1"][1] - self.data["f1"][0]))
        linear_f1 = res_f1 * np.arange(n_points, 0, -1)
        try:
            write_stocsy_csv(path, f2[order], self.rebuilt[:, order], "ppm")
            write_stocsy_csv(traces_path, linear_f1, self.concat_traces, "linear_f1")
        except OSError as error:
            QMessageBox.critical(self, "Export", f"Could not write the files:\n{error}")
            return
        ref_ppm = ", ".join(f"{p:.3f}" for p in f2[self.comparison["ref_peaks"][self.concat_order]])
        self.statusBar().showMessage(f"Exported: {name} and {os.path.basename(traces_path)}")
        QMessageBox.information(
            self, "Export",
            f"Saved (open them in STOCSY 1D):\n\n{path}\n{traces_path}\n\n"
            f"{self.rebuilt.shape[0]} spectra, {len(self.concat_order)} reference peaks:\n"
            f"{ref_ppm}")

    # ---------------- DELETE A REFERENCE PEAK (whole row) ----------------
    def delete_menu(self, table, pos, from_assign, header=False):
        """Right click on a reference peak: delete it in every spectrum, or restore it."""
        if self.reference is None:
            return
        row = table.verticalHeader().logicalIndexAt(pos) if header else table.indexAt(pos).row()
        if row < 0:
            return
        if from_assign:
            if self.comparison is None:
                return
            k = self.table_order[row]
        else:
            k = row
        ppm = self.data["f2"][self.peaks[self.reference][k]]
        menu = QMenu(self)
        if k in self.deleted:
            action = menu.addAction(f"Restore reference peak {ppm:.3f} ppm")
        else:
            action = menu.addAction(f"Delete reference peak {ppm:.3f} ppm (all spectra)")
        widget = table.verticalHeader() if header else table.viewport()
        if menu.exec(widget.mapToGlobal(pos)) is action:
            self.toggle_deleted(k)

    def toggle_deleted(self, k):
        f2 = self.data["f2"]
        ppm = f2[self.peaks[self.reference][k]]
        delete = k not in self.deleted
        if delete:
            self.deleted.add(k)
        else:
            self.deleted.discard(k)
        self.fill_peak_table()
        message = f"Reference peak {ppm:.3f} ppm {'deleted' if delete else 'restored'}"
        result = self.comparison
        if result is not None:
            result["deleted"][k] = delete
            others = [s for s in range(result["status"].shape[0]) if s != self.reference]
            if not delete and result["skipped"][k]:
                # it was deleted before Compare traces: no peaks assigned yet -> reference
                # position, as 'no peak' (press Compare traces to assign it properly)
                ref_index = int(result["ref_peaks"][k])
                for s in others:
                    result["assigned"][s, k] = ref_index
                    result["no_peak"][s, k] = True
                    result["corr"][s, k] = cell_correlation(self.data, result, s, k, ref_index)
                message += " (it was deleted before Compare traces: press Compare traces to assign it)"
            for s in others:
                result["status"][s, k] = cell_status(result, s, k)
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.build_concatenated()
                self.fill_assign_table()
            finally:
                QApplication.restoreOverrideCursor()
            if delete:
                message += ". Its peaks stay used until the next Compare traces"
        self.statusBar().showMessage(message)

    def draw_tolerance_bars(self):
        """Tolerance of each reference peak as |---| at the peak height, black (as MATLAB:
        line from f2(index - tol) to f2(index + tol) and two ends of +-0.8). The peaks of
        the other spectra that fall inside this bar will be compared with the reference."""
        if self.tolerance_bars is not None:
            self.proj_plot.removeItem(self.tolerance_bars)
            self.tolerance_bars = None
        if self.reference is None or self.tolerances is None:
            return
        f2, proj = self.data["f2"], self.data["proj"][self.reference]
        xs, ys = [], []
        for index, tol in zip(self.peaks[self.reference], self.tolerances):
            x_min = f2[max(index - tol, 0)]
            x_max = f2[min(index + tol, len(f2) - 1)]
            y = float(proj[index])
            xs += [x_min, x_max, x_min, x_min, x_max, x_max]            # pairs of points
            ys += [y, y, y - TOLERANCE_TICK, y + TOLERANCE_TICK,
                   y - TOLERANCE_TICK, y + TOLERANCE_TICK]
        self.tolerance_bars = pg.PlotCurveItem(np.array(xs), np.array(ys), connect="pairs",
                                               pen=pg.mkPen("k", width=1))
        self.tolerance_bars.setZValue(15)
        self.proj_plot.addItem(self.tolerance_bars)

    # ---------------- PEAK PICKING (reference_Callback) ----------------
    def reset_peak_picking(self):
        """New data: forget peaks, reference and table."""
        self.peaks, self.peak_counts, self.reference = None, None, None
        self.tolerances = None
        self.comparison_outdated()
        self.reference_combo.clear()
        self.peak_table.setRowCount(0)
        self.clear_trace()
        self.right_stack.hide()

    def read_number(self, box, default, low, high, name, whole=False):
        """Value of a box. Empty -> default (written in the box). Outside [low, high] -> None."""
        text = box.text().strip().replace(",", ".")
        if not text:
            box.setText(f"{default:g}")
            return default
        try:
            value = float(text)
            if whole:
                if value != int(value):
                    raise ValueError
                value = int(value)
        except ValueError:
            QMessageBox.warning(self, name, f"{name} must be a {'whole ' if whole else ''}number")
            return None
        if not low <= value <= high:
            QMessageBox.warning(self, name, f"{name} must be between {low:g} and {high:g}")
            return None
        return value

    def run_peak_picking(self):
        """Peaks of every p-JRES above the threshold; reference = spectrum with the most
        peaks (the first one if several have the same number, as MATLAB max)."""
        if self.data is None:
            QMessageBox.warning(self, "Peak picking", "Load the JRES spectra first")
            return
        threshold = self.read_number(self.threshold_box, DEFAULT_THRESHOLD, 0, 100, "Threshold")
        tolerance = self.read_number(self.tolerance_box, DEFAULT_TOLERANCE, 0, 1000,
                                     "Tolerance", whole=True)
        if threshold is None or tolerance is None:
            return
        self.peaks, self.peak_counts = peaks_per_spectrum(self.data["f2"], self.data["proj"],
                                                          threshold)
        if self.peak_counts.max() == 0:
            QMessageBox.information(self, "Peak picking",
                                    f"No peaks above {threshold:g}: try a lower threshold")
            return
        self.fill_reference_combo()
        self.set_reference(int(np.argmax(self.peak_counts)), tolerance)

    def fill_reference_combo(self):
        best = int(np.argmax(self.peak_counts))
        self.reference_combo.clear()
        for i, count in enumerate(self.peak_counts):
            mark = "  (most peaks)" if i == best else ""
            self.reference_combo.addItem(f"({i + 1})  {count} peaks{mark}")

    def reference_chosen(self, index):
        """Another reference chosen in the list (Reference_s in MATLAB)."""
        if self.peaks is None or index < 0:
            return
        tolerance = self.read_number(self.tolerance_box, DEFAULT_TOLERANCE, 0, 1000,
                                     "Tolerance", whole=True)
        if tolerance is not None:
            self.set_reference(index, tolerance)

    def set_reference(self, index, tolerance):
        self.reference = index
        self.reference_combo.setCurrentIndex(index)
        n_peaks = len(self.peaks[index])
        self.tolerances = np.full(n_peaks, tolerance, dtype=int)   # tolerance_dafualt
        self.deleted = set()
        self.comparison_outdated()
        self.analyse_multiplets()
        self.fill_peak_table()
        self.draw_projections()
        self.clear_trace()
        self.statusBar().showMessage(
            f"Reference: spectrum {index + 1} with {n_peaks} peaks "
            f"(most peaks: {self.peak_counts.max()}, fewest: {self.peak_counts.min()})  |  "
            "select a peak in the table to see its F1 trace")

    def analyse_multiplets(self):
        """hoye_MAPA on the F1 trace of every reference peak (tilted reference spectrum):
        multiplicity (mult_analysis) and the f1/f2 test (check_f1_f2), as reference_Callback."""
        f1, f2 = self.data["f1"], self.data["f2"]
        spectrum = self.data["tilt"][:, :, self.reference]
        self.mult_analysis, self.check_f1_f2 = [], []
        self.jlists, self.cell_checkmax, self.cell_peak_c = [], [], []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for column in self.peaks[self.reference]:
                jlist, name, key, f1_peaks = hoye_mapa(f1, f2, f2[column], spectrum[:, column],
                                                       spectrum, HOYE_THRESHOLD)
                check = "?"
                if np.ndim(key) and not np.any(np.asarray(key) == 0):
                    check = CHECK_MARK                       # all F1 peaks are 2D maxima
                if np.ndim(key) == 0 and key == 5:
                    check = "No peaks"
                self.mult_analysis.append(name)
                self.check_f1_f2.append(check)
                self.jlists.append(jlist)
                self.cell_checkmax.append(key)
                self.cell_peak_c.append(f1_peaks)
        finally:
            QApplication.restoreOverrideCursor()

    def fill_peak_table(self):
        """δ, intensity, multiplicity, f1/f2 test and tolerance of every reference peak."""
        f2, proj = self.data["f2"], self.data["proj"][self.reference]
        peaks = self.peaks[self.reference]
        table = self.peak_table
        table.blockSignals(True)
        table.setRowCount(len(peaks))
        for row, (index, tol) in enumerate(zip(peaks, self.tolerances)):
            texts = (f"{f2[index]:.3f}", f"{proj[index]:.3f}", self.mult_analysis[row],
                     self.check_f1_f2[row], str(tol))
            for col, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 3 and text == CHECK_MARK:
                    item.setForeground(pg.mkColor(0, 100, 0))   # dark green, as MATLAB
                if col < 4:                                  # only the tolerance is editable
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if row in self.deleted:                      # deleted reference peak
                    color = np.array(STATUS_COLORS[ST_DELETED])
                    light = (color + (255 - color) * 0.45).astype(int)
                    item.setBackground(QBrush(QColor(*light)))
                    item.setForeground(QBrush(QColor(0, 0, 0)))
                    font = item.font()
                    font.setStrikeOut(True)
                    item.setFont(font)
                    item.setToolTip("Deleted reference peak (right click to restore)")
                table.setItem(row, col, item)
        table.setCurrentCell(-1, -1)
        table.clearSelection()
        table.blockSignals(False)
        if self.right_stack.isHidden():
            self.right_stack.show()
            total = sum(self.splitter.sizes())
            self.splitter.setSizes([total - 400, 400])

    # ---------------- F1 TRACE OF THE SELECTED PEAK ----------------
    def clear_trace(self):
        self.trace_plot.clear()
        self.trace_plot.setTitle("F1 trace: select a peak in the table")
        self.remove_arrow()

    def remove_arrow(self):
        if self.peak_arrow is not None:
            for item in self.peak_arrow:
                self.proj_plot.removeItem(item)
            self.peak_arrow = None

    def show_arrow(self, x, y):
        """Small arrow pointing down to the selected peak (p-JRES), just above the highest
        spectrum at that ppm so no line hides it. Size in pixels: same at any zoom."""
        self.remove_arrow()
        arrow = pg.ArrowItem(angle=-90, headLen=12, headWidth=9, tailLen=10, tailWidth=2.5,
                             pen=pg.mkPen(ARROW_COLOR, width=1), brush=pg.mkBrush(ARROW_COLOR))
        arrow.setPos(x, y)
        arrow.setTransform(QTransform.fromTranslate(0, -6))   # 6 px gap above the line
        arrow.setZValue(30)
        self.proj_plot.addItem(arrow, ignoreBounds=True)
        # invisible point above the peak: the automatic y range keeps room for the arrow
        room = pg.ScatterPlotItem([x], [y * 1.18], size=1, pen=None, brush=pg.mkBrush(0, 0, 0, 0))
        self.proj_plot.addItem(room)
        self.peak_arrow = (arrow, room)

    def show_trace(self, row):
        """F1 trace of the tilted reference at the selected peak (trace_ref, blue), with a
        green check or a red X on each F1 peak found by hoye_MAPA (cell_checkmax)."""
        if self.reference is None or row < 0 or row >= len(self.peaks[self.reference]):
            return
        f1, f2 = self.data["f1"], self.data["f2"]
        column = self.peaks[self.reference][row]
        trace = self.data["tilt"][:, column, self.reference]
        plot = self.trace_plot
        plot.clear()
        plot.plot(f1, trace, pen=pg.mkPen(TRACE_BLUE, width=1), connect="finite")

        key, f1_peaks = self.cell_checkmax[row], self.cell_peak_c[row]
        keys = np.atleast_1d(key)
        if len(f1_peaks) and len(keys) == len(f1_peaks):
            for (x, y), k in zip(f1_peaks, keys):
                mark = pg.TextItem(CHECK_MARK if k == 1 else "X", anchor=(0.5, 1.0),
                                   color=(0, 160, 0) if k == 1 else (220, 0, 0))
                font = mark.textItem.font()
                font.setPointSize(13)
                font.setBold(True)
                mark.setFont(font)
                mark.setPos(x, y)
                plot.addItem(mark)
        plot.setXRange(f1.min(), f1.max(), padding=0)
        top = float(np.nanmax(trace))                    # float: float32 overflows in pyqtgraph
        plot.setYRange(min(float(np.nanmin(trace)), 0.0), top * 1.2 if top > 0 else 1.0, padding=0)
        plot.setTitle(f"F1 trace at {f2[column]:.3f} ppm: {self.mult_analysis[row]} "
                      f"{self.check_f1_f2[row]}")
        self.show_arrow(f2[column], float(np.nanmax(self.data["proj"][:, column])))

    def tolerance_edited(self, item):
        """Tolerance of one peak changed in the table (peak_table_CellEditCallback)."""
        if item.column() != 4 or self.tolerances is None:
            return
        row = item.row()
        try:
            value = float(item.text().replace(",", "."))
            if value < 0 or value != int(value):
                raise ValueError
            self.tolerances[row] = int(value)
        except ValueError:
            QMessageBox.warning(self, "Tolerance", "Tolerance must be a whole number (0 or more)")
        self.peak_table.blockSignals(True)
        item.setText(str(self.tolerances[row]))          # back to the valid value
        self.peak_table.blockSignals(False)
        self.draw_tolerance_bars()
        self.comparison_outdated()

    def apply_tolerance_to_all(self):
        """Enter in the Tolerance box: the same tolerance for all the peaks of the table."""
        if self.tolerances is None:
            return
        tolerance = self.read_number(self.tolerance_box, DEFAULT_TOLERANCE, 0, 1000,
                                     "Tolerance", whole=True)
        if tolerance is not None:
            self.tolerances[:] = tolerance
            self.fill_peak_table()
            self.draw_tolerance_bars()
            self.comparison_outdated()

    def draw_mean_jres(self):
        """(A) 2D JRES: mean (sum) of the tilted spectra, grey contours. All levels are
        drawn once; the mouse wheel only shows or hides them (fast)."""
        plot = self.jres_plot
        plot.clear()
        self.sel_rect = self.sel_plot = None
        pen = pg.mkPen(MEAN_GRAY, width=1)
        self.mean_contours = []
        for segment in self.mean_segments:
            if segment is None:
                self.mean_contours.append(None)
                continue
            curve = pg.PlotCurveItem(segment[0], segment[1], connect="finite", pen=pen)
            plot.addItem(curve)
            self.mean_contours.append(curve)
        self.update_contours()

    def update_contours(self):
        """Levels below the wheel threshold are hidden."""
        for level, curve in zip(self.mean_levels, self.mean_contours):
            if curve is not None:
                curve.setVisible(bool(level >= self.mean_threshold))

    def contour_wheel(self, ev, axis=None):
        """Mouse wheel on the 2D (as COCOA-POD): up hides the low contour levels,
        down shows more (small peaks)."""
        if not self.mean_contours:            # nothing loaded yet
            ev.ignore()
            return
        self.mean_threshold *= 1.2 if ev.delta() > 0 else 0.8
        self.update_contours()
        ev.accept()

    # ---------------- VIEW: zoom / pan ----------------
    def active_plots(self):
        """(2D / bitmap plot, 1D plot) of the display shown."""
        index = self.left_stack.currentIndex()
        if index == 1:
            return self.concat_view.plot_map, self.concat_view.plot_1d
        if index == 2:
            return self.rebuilt_view.plot_map, self.rebuilt_view.plot_1d
        return self.jres_plot, self.proj_plot

    def zoom_step(self, sx, sy):
        self.active_plots()[0].getViewBox().scaleBy((sx, sy))    # zoom around the centre

    def zoom_1d(self, sy):
        """Intensity zoom of the 1D; the baseline (0) stays fixed, so small peaks grow."""
        vb = self.active_plots()[1].getViewBox()
        xr, yr = vb.viewRange()
        cy = 0.0 if yr[0] <= 0 <= yr[1] else yr[0]
        vb.disableAutoRange(axis="y")                     # keep the manual intensity zoom
        vb.scaleBy((1, sy), center=pg.QtCore.QPointF(0.5 * (xr[0] + xr[1]), cy))

    def set_pan_mode(self):
        self.reset_buttons()
        self.zoom_axis = None
        self.btn_pan.setChecked(True)
        for plot in self.mode_plots:
            vb = plot.getViewBox()
            vb.setMouseMode(pg.ViewBox.PanMode)
            vb.setMouseEnabled(x=True, y=True)
            plot.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_zoom_mode(self, axis=None):
        """axis=None: box zoom, 'x': horizontal only, 'y': vertical only."""
        self.reset_buttons()
        self.zoom_axis = axis
        {None: self.btn_zoom, "x": self.btn_hzoom, "y": self.btn_vzoom}[axis].setChecked(True)
        cursors = {None: Qt.CursorShape.CrossCursor, "x": Qt.CursorShape.SizeHorCursor,
                   "y": Qt.CursorShape.SizeVerCursor}
        for plot in self.mode_plots:
            vb = plot.getViewBox()
            vb.setMouseMode(pg.ViewBox.RectMode)
            vb.setMouseEnabled(x=True, y=True)
            plot.setCursor(cursors[axis])

    def reset_buttons(self):
        for b in (self.btn_pan, self.btn_zoom, self.btn_hzoom, self.btn_vzoom):
            b.setChecked(False)

    def remove_sel_rect(self):
        if self.sel_rect is not None:
            if self.sel_rect.scene() is not None:
                self.sel_plot.removeItem(self.sel_rect)
            self.sel_rect = self.sel_plot = None

    def mouse_drag(self, ev, axis=None, plot=None, orig=None):
        """Horizontal / vertical zoom by dragging a band; other modes: pyqtgraph default."""
        if self.zoom_axis is None or ev.button() != Qt.MouseButton.LeftButton:
            return orig(ev, axis)
        ev.accept()
        vb = plot.getViewBox()
        p0 = vb.mapSceneToView(ev.buttonDownScenePos())
        p1 = vb.mapSceneToView(ev.scenePos())
        xr, yr = vb.viewRange()
        if self.zoom_axis == "x":           # full height band, selected ppm range
            x0, x1 = sorted((p0.x(), p1.x()))
            rect = QRectF(x0, yr[0], x1 - x0, yr[1] - yr[0])
        else:                               # full width band, selected F1 range
            y0, y1 = sorted((p0.y(), p1.y()))
            rect = QRectF(xr[0], y0, xr[1] - xr[0], y1 - y0)

        if ev.isFinish():
            self.remove_sel_rect()
            if self.zoom_axis == "x" and rect.width() > 0:
                vb.setXRange(rect.left(), rect.right(), padding=0)
            elif self.zoom_axis == "y" and rect.height() > 0:
                vb.disableAutoRange(axis="y")
                vb.setYRange(rect.top(), rect.bottom(), padding=0)
        else:
            if self.sel_rect is not None and self.sel_plot is not plot:
                self.remove_sel_rect()
            if self.sel_rect is None or self.sel_rect.scene() is None:
                self.sel_rect = QGraphicsRectItem()
                self.sel_rect.setPen(pg.mkPen((255, 0, 0), width=1))
                self.sel_rect.setBrush(pg.mkBrush(255, 0, 0, 40))
                self.sel_rect.setZValue(100)
                plot.addItem(self.sel_rect)
                self.sel_plot = plot
            self.sel_rect.setRect(rect)

    def reset_view(self):
        """p-JRES: all F2, F1 = +-F1_LIMIT (as MATLAB YLim), 1D intensity auto.
        F1 traces / 1D rebuilt: everything (all traces or all F2, all spectra)."""
        index = self.left_stack.currentIndex()
        if index in (1, 2):
            (self.concat_view if index == 1 else self.rebuilt_view).reset()
            self.set_pan_mode()
            return
        if self.data is not None:
            f2 = self.data["f2"]
            self.jres_plot.getViewBox().setRange(xRange=(f2.min(), f2.max()),
                                                 yRange=(-F1_LIMIT, F1_LIMIT), padding=0)
        self.proj_plot.enableAutoRange(axis="y")
        self.set_pan_mode()

    # ---------------- SAVE FIGURE (as COCOA-POD) ----------------
    def figure_source(self, target):
        """(widget, region of that widget, background colour) for each Save option, for the
        display shown. The plots are rendered through the central widget."""
        central = self.centralWidget()
        if target == "Whole window":
            return self, self.rect(), self.palette().window().color()
        plot_2d, plot_1d = self.active_plots()

        def region(widget):
            return QRect(widget.mapTo(central, QPoint(0, 0)), widget.size())

        if target == "2D / bitmap":
            return central, region(plot_2d), Qt.GlobalColor.white
        if target == "1D plot":
            return central, region(plot_1d), Qt.GlobalColor.white
        return central, region(plot_1d).united(region(plot_2d)), Qt.GlobalColor.white

    def save_figure(self):
        """Save fig.: choose what to save, the width (cm) and the dpi, then the file.
        .png / .tif / .jpg are images at that dpi; .pdf keeps the lines as vectors."""
        def size_of(target):
            area = self.figure_source(target)[1]
            return area.width(), area.height()

        dialog = SaveFigureDialog(self, size_of)
        if not dialog.exec():
            return
        target = dialog.target.currentText()
        width_cm, dpi = dialog.width_cm.value(), dialog.get_dpi()
        default = ["MAPA_pJRES.png", "MAPA_F1_traces.png",
                   "MAPA_1D_rebuilt.png"][self.left_stack.currentIndex()]
        path, _ = QFileDialog.getSaveFileName(
            self, "Save figure", default,
            "PNG (*.png);;TIFF (*.tif *.tiff);;JPEG (*.jpg);;PDF, vector (*.pdf)")
        if not path:
            return

        widget, area, background = self.figure_source(target)
        width_in = width_cm / 2.54
        height_in = width_in * area.height() / area.width()
        try:
            if path.lower().endswith(".pdf"):
                writer = QPdfWriter(path)
                writer.setResolution(dpi)
                writer.setPageSize(QPageSize(QSizeF(width_in * 25.4, height_in * 25.4),
                                             QPageSize.Unit.Millimeter))
                writer.setPageMargins(QMarginsF(0, 0, 0, 0))
                painter = QPainter(writer)
                scale = writer.width() / area.width()
            else:
                px_w, px_h = round(width_in * dpi), round(height_in * dpi)
                image = QImage(px_w, px_h, QImage.Format.Format_ARGB32)
                image.fill(background)
                image.setDotsPerMeterX(round(dpi / 0.0254))     # the dpi is written in the file
                image.setDotsPerMeterY(round(dpi / 0.0254))
                painter = QPainter(image)
                scale = px_w / area.width()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            painter.scale(scale, scale)
            widget.render(painter, QPoint(0, 0), QRegion(area))
            painter.end()
            if not path.lower().endswith(".pdf"):
                if path.lower().endswith((".jpg", ".jpeg")):
                    image = image.convertToFormat(QImage.Format.Format_RGB32)
                if not image.save(path, quality=95):
                    raise OSError("this image format could not be written "
                                  "(use .png, .tif, .jpg or .pdf)")
        except Exception as error:
            QMessageBox.critical(self, "Save figure", f"Could not save the figure:\n{error}")
            return
        self.statusBar().showMessage(
            f"Figure saved: {path}  |  {target}, {width_cm:.1f} x {height_in * 2.54:.1f} cm, "
            f"{dpi} dpi")


# -------- Run App --------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())