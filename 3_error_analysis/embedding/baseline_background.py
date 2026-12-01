"""Background helper for baseline figures (disabled: figures are saved on white)."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.collections import QuadMesh

_ORIGINAL_SAVEFIG = Figure.savefig
_ENABLED = False


def _add_red_fade(ax):
    if getattr(ax, "name", "rectilinear") == "3d":
        return
    if ax.images or any(isinstance(item, QuadMesh) for item in ax.collections):
        return  # Do not cover images or heatmaps.
    if getattr(ax, "_baseline_red_fade", False):
        return

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    n = 256
    rgba = np.ones((n, 2, 4), dtype=float)
    red = np.array((0.78, 0.10, 0.12))
    y = np.linspace(0.0, 1.0, n)
    strength = np.clip(1.0 - y / 0.72, 0.0, 1.0) ** 2
    rgb = 1.0 - (1.0 - red) * strength[:, None]
    rgba[..., :3] = rgb[:, None, :]
    rgba[..., 3] = (0.32 * strength)[:, None]

    image = ax.imshow(
        rgba, extent=(*xlim, *ylim), origin="lower", aspect="auto",
        interpolation="bicubic", zorder=-100, clip_on=True,
    )
    image.set_in_layout(False)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.patch.set_alpha(0)
    ax._baseline_red_fade = True


def _savefig_with_background(self, *args, **kwargs):
    for ax in self.axes:
        _add_red_fade(ax)
    kwargs.setdefault("facecolor", "white")
    return _ORIGINAL_SAVEFIG(self, *args, **kwargs)


def enable_red_fade_background():
    """Disabled — no background added."""
    pass
