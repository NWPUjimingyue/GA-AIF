"""Common figure style of the paper.

Vector PDF at the column widths of IEEEtran with the Times face of the text (TeX Gyre Termes), boxed axes with
inward ticks on all four sides, no grid, small frameless legends inside the panels and panel labels centred below
the panels. The palette is restrained: navy and a dark red carry the two compared conditions (the anticipating and
the compensating spoofer, or GA-AIF and the passive methods), a medium and a light blue mark secondary series, and
grey marks references. Fill, marker shape and line style repeat every distinction, so the figures stay readable in
greyscale. The figures read results from ``config.RESULTS`` (or the recovered values in figures/data) and are saved
as PDF to paper/figs (and as PNG previews to figures/preview).
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import config

RES = str(config.RESULTS)
DATA = str(config.ROOT / "figures" / "data")

COL1 = 252 / 72.27   # IEEEtran column width (in); figures are printed at this width without scaling
COL2 = 516 / 72.27   # IEEEtran text width (in)
PAD = 0.02           # padding around the tight bounding box (in)

for _f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf") + \
        glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
    font_manager.fontManager.addfont(_f)

LANG = os.environ.get("GAAIF_LANG", "en")           # "zh": Chinese labels for the thesis chapter
if LANG == "zh":
    for _f in glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/fandol/FandolSong-Regular.otf") + \
            glob.glob("/usr/share/texmf/fonts/opentype/public/fandol/FandolSong-Regular.otf"):
        font_manager.fontManager.addfont(_f)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "lines.linewidth": 1.0, "lines.markersize": 3.6, "lines.markeredgewidth": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": False, "axes.axisbelow": True, "axes.labelpad": 2.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.0,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.handletextpad": 0.4, "legend.labelspacing": 0.25,
    "legend.borderaxespad": 0.3, "legend.columnspacing": 0.9, "savefig.bbox": "tight", "savefig.pad_inches": PAD,
    "hatch.linewidth": 0.45, "errorbar.capsize": 1.5, "boxplot.flierprops.markersize": 2.0,
})
if LANG == "zh":       # typeset by XeLaTeX: Latin and digits in Times (TeX Gyre Termes), Chinese in FandolSong (Song)
    plt.switch_backend("pgf")
    plt.rcParams.update({"pgf.texsystem": "xelatex", "pgf.rcfonts": False, "axes.unicode_minus": False,
                         "pgf.preamble": "\\usepackage{fontspec}\\setmainfont{TeX Gyre Termes}"
                                         "\\usepackage{xeCJK}\\setCJKmainfont{FandolSong-Regular.otf}"
                                         "\\usepackage{unicode-math}\\setmathfont{STIXTwoMath-Regular.otf}"})


def tr(s):
    """Label in the language of the figure."""
    if LANG != "zh":
        return s
    from figures.zh import ZH_TEXT
    return ZH_TEXT.get(s, s)

NAVY = "#1f3d6d"; BLUE = "#4a78b5"; LBLUE = "#a9c4e2"; RED = "#9e2b25"; LRED = "#dcaaa5"; GRAY = "#707070"; LGRAY = "#d4d4d4"
# names of the earlier palette, mapped onto the new one: physical / anticipating, information / compensating,
# intelligence, GA-AIF and its probes, reference
C_PHY = NAVY; C_INF = RED; C_INT = LBLUE; C_MOD = BLUE; C_GRY = GRAY
DOM_COL = {0: C_GRY, 1: C_PHY, 2: C_INF, 3: C_INT}
GRAD = ["#7a221c", "#9e2b25", "#c9847d", "#d9d9d9", "#a9c4e2", "#4a78b5", "#1f3d6d"]
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
CM_ATTR = LinearSegmentedColormap.from_list("attr", ["#ffffff", "#dde7f3", "#a9c4e2", "#6f95c4", "#3a5f94", "#1f3d6d"])
CM_DET = LinearSegmentedColormap.from_list("det", ["#ffffff", "#f1e1df", "#dcaaa5", "#c0746d", "#9e2b25", "#64150f"])
CM_MOD = CM_ATTR
CM_EVID = LinearSegmentedColormap.from_list("evid", ["#1f3d6d", "#4a78b5", "#c6d6ea", "#f7f7f7", "#ecd0cd", "#bf6f67", "#7a221c"])


def evid_norm():
    """Colour scale of standardized evidence frames (-3 to 6 nominal standard deviations, white at zero)."""
    return TwoSlopeNorm(vmin=-3, vcenter=0, vmax=6)
HATCH = ["", "////", "\\\\\\\\", "xxxx", "....", "++++", "----"]


def heat_axes(ax):
    """Axes that show an image: no grid."""
    ax.grid(False)


def fit_width(fig, width, iters=8):
    """Resize the figure so that its tight bounding box is exactly ``width`` inches wide.

    The paper includes every figure at the column or text width, so a figure
    saved at exactly that width is printed without scaling and all figures share
    the font sizes of the rcParams above.
    """
    target = width - 2 * PAD
    for _ in range(iters):
        fig.canvas.draw()
        w = fig.get_tightbbox(fig.canvas.get_renderer()).width
        if abs(w - target) < 0.003:
            break
        W, H = fig.get_size_inches()
        fig.set_size_inches(W + (target - w), H)


def save(fig, name, width=None, panels=None, labels=None, after_fit=None):
    """Save a figure as paper/figs/<name>.pdf and figures/preview/<name>.png at the printed width.

    ``width`` defaults to the column width for narrow figures and to the text width otherwise. ``panels`` lists the
    axes that receive the labels (a), (b), ... below them (or ``labels``).
    """
    config.PAPER_FIGS.mkdir(parents=True, exist_ok=True); config.PREVIEW.mkdir(parents=True, exist_ok=True)
    if width is None:
        width = COL1 if fig.get_size_inches()[0] < 4.5 else COL2
    if LANG == "zh":                                 # every label of the figure in Chinese (tick labels, legends, notes)
        from matplotlib.text import Text
        fig.canvas.draw()
        for t in fig.findobj(Text):
            if t.get_text():
                t.set_text(tr(t.get_text()))
        for ax in fig.axes:                          # categorical tick labels are redrawn from their formatter
            for axis in (ax.xaxis, ax.yaxis):
                tl = axis.get_ticklabels(); labs = [t.get_text() for t in tl]
                if any(tr(x) != x for x in labs):
                    size = tl[0].get_fontsize() if len(tl) < 10 else min(tl[0].get_fontsize(), 5.8)
                    axis.set_ticks(axis.get_ticklocs(), [tr(x) for x in labs], fontsize=size)
    fit_width(fig, width)
    if after_fit is not None:                        # layout steps that depend on the final width (e.g. align_left)
        after_fit(); fit_width(fig, width)
    if panels is not None:
        panel_labels(fig, panels, labels)
        fit_width(fig, width)
    if LANG == "zh":
        out = config.ROOT / "figures" / "zh"; out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}_zh.pdf")
    else:
        fig.savefig(config.PAPER_FIGS / f"{name}.pdf")
        fig.savefig(config.PREVIEW / f"{name}.png", dpi=200)
    plt.close(fig)

# mechanism names on figure axes (order of Section II-A) and colours shared by the method comparisons
MECH_SHORT = ["Nominal", "Wind", "Actuator", "IMU", "Drift", "Low vis.", "Spoofing", "Jamming", "DoS", "Patch", "Backdoor"]
C_INT2 = "#c2d4e6"   # second intelligence colour (backdoor trigger), lighter than C_INT
M_COL = dict(RF="#3f3f3f", TCN="#8c8c8c", MLP="#bdbdbd", ACVAEGAN=C_INT, GMM=C_PHY, AIFMLP=C_INF, AIF=C_MOD)


def panel_labels(fig, axes, labels=None, gap=3.0):
    """Labels (a), (b), ... centred below the panels, on one baseline per row of panels (gap in points)."""
    import string
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    labels = labels or [f"({c})" for c in string.ascii_lowercase[:len(axes)]]
    rows = {}
    for ax, lab in zip(axes, labels):
        rows.setdefault(round(ax.get_position().y0, 2), []).append((ax, lab))
    inv = fig.transFigure.inverted()
    for row in rows.values():
        y = min(inv.transform((0, ax.get_tightbbox(rend).y0))[1] for ax, _ in row)
        for ax, lab in row:
            p = ax.get_position()
            fig.text((p.x0 + p.x1) / 2, y - gap / 72 / fig.get_size_inches()[1], lab, ha="center", va="top", fontsize=8)


def grid(fig, nrows, ncols, left=0.42, right=0.03, bottom=0.40, top=0.05, wgap=0.50, hgap=0.62, **kw):
    """GridSpec with margins and gaps in inches, so that every panel of a figure has the same size and the panels of
    all figures share one spacing (left margin and gaps hold a y label with its tick labels)."""
    W, H = fig.get_size_inches()
    aw = (W - left - right - (ncols - 1) * wgap) / ncols
    ah = (H - top - bottom - (nrows - 1) * hgap) / nrows
    return fig.add_gridspec(nrows, ncols, left=left / W, right=1 - right / W, bottom=bottom / H, top=1 - top / H,
                            wspace=wgap / aw, hspace=hgap / ah, **kw)


def align_left(fig, ax, ref=None, iters=3):
    """Move the left edge of ``ax`` so that its labels start where those of ``ref`` start (at the left edge of the
    figure without ``ref``), keeping its right edge."""
    for _ in range(iters):
        fig.canvas.draw(); rend = fig.canvas.get_renderer(); W = fig.bbox.width
        x_ref = 0.0 if ref is None else ref.get_tightbbox(rend).x0
        dx = (x_ref - ax.get_tightbbox(rend).x0) / W
        p = ax.get_position()
        if abs(dx) < 1e-4:
            break
        ax.set_position([p.x0 + dx, p.y0, p.width - dx, p.height])


def equal_row(fig, axes, wgap=0.50, right=0.03, iters=4):
    """Lay out one row of axes with equal widths; the left margin holds the tick and axis labels of the first axis
    and each gap (inches) the labels of the next one."""
    for _ in range(iters):
        fig.canvas.draw(); rend = fig.canvas.get_renderer()
        W = fig.get_size_inches()[0]
        lab = (axes[0].get_window_extent(rend).x0 - axes[0].get_tightbbox(rend).x0) / fig.dpi
        n = len(axes); w = (W - lab - right - (n - 1) * wgap) / n
        for i, a in enumerate(axes):
            p = a.get_position()
            a.set_position([(lab + i * (w + wgap)) / W, p.y0, w / W, p.height])


def two_panels_and_legend(aspect=1.63, legend_w=1.55, left=0.42, wgap=0.50, lgap=0.14, right=0.03, bottom=0.40,
                          top=0.06):
    """Two panels of equal size followed by a column for the legend (supplementary figures): returns the figure,
    the two axes and the hidden legend axes. ``aspect`` is the width to height ratio of a panel."""
    W = COL2
    w = (W - left - wgap - lgap - legend_w - right) / 2; h = w / aspect; H = top + h + bottom
    fig = plt.figure(figsize=(W, H))
    ax = [fig.add_axes([(left + i * (w + wgap)) / W, bottom / H, w / W, h / H]) for i in range(2)]
    lax = fig.add_axes([(left + 2 * w + wgap + lgap) / W, bottom / H, legend_w / W, h / H]); lax.axis("off")
    return fig, ax, lax


def leg(ax, handles=None, labels=None, **kw):
    """Small frameless legend inside a panel."""
    kw.setdefault("loc", "best")
    if handles is None:
        return ax.legend(**kw)
    return ax.legend(handles, labels, **kw)
