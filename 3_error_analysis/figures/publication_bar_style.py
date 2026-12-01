"""Shared publication style for flat, colour-controlled 2D bars.

2026-10-27: the previous shaded/3-D bar style is disabled (commented out at the
bottom of this file).  The active style keeps bars flat and enforces a fixed
two-series palette:

    "our" series      -> #7B98C3
    "CALPHAD" series  -> #CE9963

A bar is assigned to a series by its legend label (case-insensitive):
labels containing "calphad" use the CALPHAD colour; labels containing
"this work" or starting with "our" use the our colour.  Bars with any other
label keep whatever colour the caller passed, so multi-series figures are not
silently flattened.
"""

from __future__ import annotations

import numpy as np
import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb


_ORIGINAL_BAR = Axes.bar
_ENABLED = False

OUR_COLOR = "#7B98C3"
CALPHAD_COLOR = "#CE9963"


def _mix(color, target, amount):
    color = np.asarray(color, dtype=float)
    target = np.asarray(target, dtype=float)
    return color * (1.0 - amount) + target * amount


def _edge_of(color, amount=0.22):
    return tuple(_mix(to_rgb(color), (0, 0, 0), amount))


def _series_of(label):
    """Map a bar container's legend label to 'our', 'calphad' or None."""
    text = (label or "").strip().lower()
    if not text or text.startswith("_nolegend_"):
        return None
    if "calphad" in text:
        return "calphad"
    if "this work" in text or text.startswith("our") or text.startswith("ours"):
        return "our"
    return None


def _flat_bar(self, *args, **kwargs):
    """Flat bars with the fixed two-series palette applied by label."""
    container = _ORIGINAL_BAR(self, *args, **kwargs)
    label = kwargs.get("label")
    if label is None:
        try:
            label = container.get_label()
        except Exception:
            label = None
    series = _series_of(label)
    if series is None:
        return container
    face = OUR_COLOR if series == "our" else CALPHAD_COLOR
    edge = _edge_of(face)
    for patch in container.patches:
        patch.set_facecolor(face)
        patch.set_edgecolor(edge)
        patch.set_linewidth(max(patch.get_linewidth(), 0.8))
    return container


def enable_publication_bar_style():
    """Enable flat bars, Times New Roman and white-background export globally."""
    global _ENABLED
    mpl.rcParams.update({
        "font.family": "Times New Roman",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
    })
    if not _ENABLED:
        Axes.bar = _flat_bar
        _ENABLED = True


# ---------------------------------------------------------------------------
# Previous 3-D shaded bar style (disabled 2026-10-27, kept for reference).
# To restore it, uncomment the block below and point Axes.bar at _styled_bar.
# ---------------------------------------------------------------------------
# def _shade_bar(ax, patch):
#     if patch.get_height() == 0 or patch.get_width() == 0:
#         return
#     base = np.asarray(to_rgb(patch.get_facecolor()), dtype=float)
#     dark = _mix(base, (0, 0, 0), 0.28)
#     light = _mix(base, (1, 1, 1), 0.48)
#
#     # Dark edges, a broad illuminated centre and a narrow specular highlight.
#     stops = np.array([0.00, 0.10, 0.36, 0.53, 0.60, 0.76, 1.00])
#     colors = np.array([dark, base, light, _mix(base, (1, 1, 1), 0.68),
#                        light, base, dark])
#     x = np.linspace(0, 1, 256)
#     gradient = np.stack([np.interp(x, stops, colors[:, i]) for i in range(3)], axis=1)
#     gradient = gradient[np.newaxis, :, :]
#
#     left, bottom = patch.get_x(), patch.get_y()
#     right, top = left + patch.get_width(), bottom + patch.get_height()
#     # 这里曾经先 ax.get_xlim()/get_ylim() 存一份再回填。那两行会把坐标轴范围
#     # "定格" 在第一个 bar() 调用时的数据范围上（get_xlim 会触发一次 autoscale，
#     # set_xlim 又会关掉自动缩放），于是紧接着的第二个 bar() 调用——例如错开半个
#     # 柱宽画在右侧的 CALPHAD 系列——其右端会落到坐标框之外被裁掉。
#     # imshow 的图像范围与柱子本身完全一致，让它并入数据范围不会撑大坐标轴，
#     # 所以只要不冻结 xlim/ylim 即可。
#     old_aspect = ax.get_aspect()
#     image = ax.imshow(
#         gradient,
#         extent=(left, right, bottom, top),
#         origin="lower",
#         aspect="auto",
#         interpolation="bicubic",
#         zorder=patch.get_zorder() + 0.08,
#         clip_on=True,
#     )
#     image.set_clip_path(patch)
#     ax.set_aspect(old_aspect)
#     patch.set_facecolor((*base, 0.34))
#     patch.set_edgecolor(_mix(base, (0, 0, 0), 0.34))
#     patch.set_linewidth(max(patch.get_linewidth(), 0.65))
#
#
# def _refit_limits(ax, pad_ratio=0.03):
#     """把坐标轴范围重新按所有柱子的外缘撑开，保证没有柱子被画到框外。
#
#     imshow 会把图像范围并进（或覆盖）dataLim，而每次 bar() 调用之后坐标轴范围
#     都可能定格在某个中间状态，于是偏在一侧的柱子就落到坐标框外面被裁掉。
#     这里不再信任 dataLim，直接用 ax.patches 的真实外缘来兜底。
#     """
#     xs = [e for p in ax.patches for e in (p.get_x(), p.get_x() + p.get_width())]
#     ys = [e for p in ax.patches for e in (p.get_y(), p.get_y() + p.get_height())]
#     if not xs:
#         return
#     x0, x1 = ax.get_xlim()
#     if min(xs) < x0 or max(xs) > x1:
#         lo, hi = min(xs), max(xs)
#         pad = pad_ratio * (hi - lo)
#         ax.set_xlim(lo - pad, hi + pad)
#     y0, y1 = ax.get_ylim()
#     if min(ys) < y0 or max(ys) > y1:
#         lo, hi = min(ys), max(ys)
#         pad = pad_ratio * (hi - lo)
#         ax.set_ylim(lo - pad, hi + pad)
#
#
# def _styled_bar(self, *args, **kwargs):
#     container = _ORIGINAL_BAR(self, *args, **kwargs)
#     for patch in container.patches:
#         _shade_bar(self, patch)
#     _refit_limits(self)
#     return container
