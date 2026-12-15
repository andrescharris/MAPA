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

Same logic as MAPA_2024_1.m (load_JRES_Callback) and its functions
nmrRead2D.m, jres_tilt.m, jresSymmetrize.m and findClosest.m.

Two versions of the data are kept, as in MATLAB:
  - raw   (not tilted, not symmetrized): the 45 degree traces are taken from here
  - tilt  (tilted + symmetrized):         projections, peak picking and the figure
"""
import sys

import numpy as np
import pyqtgraph as pg
import contourpy
from scipy.signal import find_peaks
from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QTransform
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QComboBox, QLabel, QFileDialog, QMessageBox, QGraphicsRectItem,
    QLineEdit, QSplitter, QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView,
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


def trace_45(raw_spectrum, f1, f2, delta):
    """45 degree trace of the NOT tilted spectrum (F1 x F2) at the chemical shift delta:
    for each F1 point, the F2 column closest to delta - f1 (MAPA: 'f2_no_tilt_index')."""
    columns = find_closest(delta - np.asarray(f1), f2)
    return raw_spectrum[np.arange(len(f1)), columns]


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


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MAPA")
        self.data = None
        self.mean_contours = []
        self.peak_arrow = None
        self.tolerance_bars = None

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
        self.side.hide()

        self.splitter = splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(plots)
        splitter.addWidget(self.side)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        # 2D mouse: wheel = contour levels (as COCOA-POD), drag = pan / zoom (View panel)
        vb.wheelEvent = self.contour_wheel       # only the 2D plot (not the whole window)
        self.zoom_axis = None      # None = normal, 'x' = horizontal zoom, 'y' = vertical zoom
        self.sel_rect = None       # selection band while dragging
        self._orig_drag = vb.mouseDragEvent
        vb.mouseDragEvent = self.mouse_drag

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
        self.btn_pan.setToolTip("Drag to move the 2D")
        self.btn_zoom.setToolTip("Drag a rectangle to zoom both axes")
        self.btn_hzoom.setToolTip("Drag left-right to zoom only the ppm axis")
        self.btn_vzoom.setToolTip("Drag up-down to zoom only the F1 axis")
        self.btn_reset.setToolTip("Full spectrum")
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
        for label, sx, sy, tip in [("X +", 0.8, 1, "Zoom in horizontally (ppm)"),
                                   ("X −", 1.25, 1, "Zoom out horizontally (ppm)"),
                                   ("Y +", 1, 0.8, "Zoom in vertically (F1)"),
                                   ("Y −", 1, 1.25, "Zoom out vertically (F1)")]:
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
        controls.addStretch(1)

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
        self.reference_combo.clear()
        self.peak_table.setRowCount(0)
        self.clear_trace()
        self.side.hide()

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
                table.setItem(row, col, item)
        table.setCurrentCell(-1, -1)
        table.clearSelection()
        table.blockSignals(False)
        if self.side.isHidden():
            self.side.show()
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

    def draw_mean_jres(self):
        """(A) 2D JRES: mean (sum) of the tilted spectra, grey contours. All levels are
        drawn once; the mouse wheel only shows or hides them (fast)."""
        plot = self.jres_plot
        plot.clear()
        self.sel_rect = None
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
    def zoom_step(self, sx, sy):
        self.jres_plot.getViewBox().scaleBy((sx, sy))    # zoom around the centre

    def zoom_1d(self, sy):
        """Intensity zoom of the 1D stack; the baseline (0) stays fixed, so small peaks grow."""
        vb = self.proj_plot.getViewBox()
        xr, yr = vb.viewRange()
        cy = 0.0 if yr[0] <= 0 <= yr[1] else yr[0]
        vb.disableAutoRange(axis="y")                     # keep the manual intensity zoom
        vb.scaleBy((1, sy), center=pg.QtCore.QPointF(0.5 * (xr[0] + xr[1]), cy))

    def set_pan_mode(self):
        self.reset_buttons()
        self.zoom_axis = None
        self.btn_pan.setChecked(True)
        vb = self.jres_plot.getViewBox()
        vb.setMouseMode(pg.ViewBox.PanMode)
        vb.setMouseEnabled(x=True, y=True)
        self.jres_plot.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_zoom_mode(self, axis=None):
        """axis=None: box zoom, 'x': horizontal only, 'y': vertical only."""
        self.reset_buttons()
        self.zoom_axis = axis
        {None: self.btn_zoom, "x": self.btn_hzoom, "y": self.btn_vzoom}[axis].setChecked(True)
        vb = self.jres_plot.getViewBox()
        vb.setMouseMode(pg.ViewBox.RectMode)
        vb.setMouseEnabled(x=True, y=True)
        cursors = {None: Qt.CursorShape.CrossCursor, "x": Qt.CursorShape.SizeHorCursor,
                   "y": Qt.CursorShape.SizeVerCursor}
        self.jres_plot.setCursor(cursors[axis])

    def reset_buttons(self):
        for b in (self.btn_pan, self.btn_zoom, self.btn_hzoom, self.btn_vzoom):
            b.setChecked(False)

    def mouse_drag(self, ev, axis=None):
        """Horizontal / vertical zoom by dragging a band; other modes: pyqtgraph default."""
        if self.zoom_axis is None or ev.button() != Qt.MouseButton.LeftButton:
            return self._orig_drag(ev, axis)
        ev.accept()
        vb = self.jres_plot.getViewBox()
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
            if self.sel_rect is not None:
                self.jres_plot.removeItem(self.sel_rect)
                self.sel_rect = None
            if self.zoom_axis == "x" and rect.width() > 0:
                vb.setXRange(rect.left(), rect.right(), padding=0)
            elif self.zoom_axis == "y" and rect.height() > 0:
                vb.setYRange(rect.top(), rect.bottom(), padding=0)
        else:
            if self.sel_rect is None:
                self.sel_rect = QGraphicsRectItem()
                self.sel_rect.setPen(pg.mkPen((255, 0, 0), width=1))
                self.sel_rect.setBrush(pg.mkBrush(255, 0, 0, 40))
                self.sel_rect.setZValue(100)
                self.jres_plot.addItem(self.sel_rect)
            self.sel_rect.setRect(rect)

    def reset_view(self):
        """Full spectrum: all F2, F1 = +-F1_LIMIT (as MATLAB YLim), 1D intensity auto."""
        if self.data is not None:
            f2 = self.data["f2"]
            self.jres_plot.getViewBox().setRange(xRange=(f2.min(), f2.max()),
                                                 yRange=(-F1_LIMIT, F1_LIMIT), padding=0)
        self.proj_plot.enableAutoRange(axis="y")
        self.set_pan_mode()


# -------- Run App --------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())