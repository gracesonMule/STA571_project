"""
R-style correlation matrix with scatterplots for pandas DataFrames.

Mimics psych::pairs.panels() from R:
    lower triangle -> scatterplots with regression line, LOWESS smoother,
                      and a covariance ellipse
    diagonal       -> histogram with kernel density overlay
    upper triangle -> correlation coefficient, text size scaled by |r|,
                      significance stars, optional color fill

Usage:
    from pairs_panels import pairs_panels
    fig = pairs_panels(df)
    fig.savefig("pairs.png", dpi=150)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib import cm, colors as mcolors
from scipy import stats

__all__ = ["pairs_panels"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _lowess(x, y, frac=0.6, n_out=120, it=2):
    """Local linear regression (LOWESS). Falls back to statsmodels if present."""
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess as _sm

        out = _sm(y, x, frac=frac, it=it, return_sorted=True)
        return out[:, 0], out[:, 1]
    except Exception:
        pass

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    n = len(x)
    r = max(int(np.ceil(frac * n)), 3)
    xs = np.linspace(x.min(), x.max(), n_out)
    ys = np.empty(n_out)

    for i, x0 in enumerate(xs):
        d = np.abs(x - x0)
        h = np.sort(d)[min(r, n) - 1]
        h = h if h > 0 else 1.0
        w = np.clip(d / h, 0.0, 1.0)
        w = (1 - w ** 3) ** 3                      # tricube kernel
        sw = w.sum()
        if sw <= 0:
            ys[i] = y.mean()
            continue
        mx = (w * x).sum() / sw
        my = (w * y).sum() / sw
        sxx = (w * (x - mx) ** 2).sum()
        sxy = (w * (x - mx) * (y - my)).sum()
        b = sxy / sxx if sxx > 0 else 0.0
        ys[i] = my + b * (x0 - mx)
    return xs, ys


def _corr_ellipse(ax, x, y, n_std=1.5, **kw):
    """Covariance (concentration) ellipse at n_std standard deviations."""
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)) or cov[0, 0] <= 0 or cov[1, 1] <= 0:
        return
    rho = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    rho = np.clip(rho, -1, 1)
    rx = np.sqrt(1 + rho)
    ry = np.sqrt(1 - rho)
    ell = Ellipse((0, 0), 2 * rx, 2 * ry, **kw)
    sx = np.sqrt(cov[0, 0]) * n_std
    sy = np.sqrt(cov[1, 1]) * n_std
    trans = (
        plt.matplotlib.transforms.Affine2D()
        .rotate_deg(45)
        .scale(sx, sy)
        .translate(np.mean(x), np.mean(y))
    )
    ell.set_transform(trans + ax.transData)
    ax.add_patch(ell)


def _stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.1:
        return "."
    return ""


def _corr_and_p(x, y, method):
    if method == "spearman":
        r, p = stats.spearmanr(x, y)
    elif method == "kendall":
        r, p = stats.kendalltau(x, y)
    else:
        r, p = stats.pearsonr(x, y)
    return float(r), float(p)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def pairs_panels(
    df: pd.DataFrame,
    cols=None,
    method: str = "pearson",
    figsize=None,
    hist_color: str = "#8fb8d8",
    point_color: str = "#3a3a3a",
    point_size: float = 12,
    point_alpha: float = 0.55,
    smooth: bool = True,
    lm: bool = True,
    ellipse: bool = True,
    density: bool = True,
    stars: bool = True,
    fill_upper: bool = True,
    cmap: str = "RdBu_r",
    title: str | None = None,
):
    """Build an R-style pairs panel.

    Parameters
    ----------
    df        : pandas DataFrame
    cols      : subset/order of columns; defaults to all numeric columns
    method    : 'pearson' | 'spearman' | 'kendall'
    smooth    : draw a LOWESS curve in the lower panels
    lm        : draw the least-squares line in the lower panels
    ellipse   : draw the covariance ellipse in the lower panels
    density   : overlay a kernel density on the diagonal histograms
    stars     : append significance stars to the upper-panel r values
    fill_upper: tint upper panels by the sign/size of r

    Returns
    -------
    matplotlib Figure
    """
    data = df[cols] if cols is not None else df.select_dtypes("number")
    data = data.apply(pd.to_numeric, errors="coerce")
    names = list(data.columns)
    k = len(names)
    if k < 2:
        raise ValueError("Need at least two numeric columns.")

    if figsize is None:
        side = max(1.7 * k, 6)
        figsize = (side, side)

    fig, axes = plt.subplots(k, k, figsize=figsize)
    norm = mcolors.Normalize(-1, 1)
    mapper = cm.ScalarMappable(norm=norm, cmap=cmap)

    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            ax.tick_params(labelsize=7, length=2)

            # ---------------- diagonal: histogram + density ----------------
            if i == j:
                v = data[names[i]].dropna().to_numpy()
                ax.hist(
                    v,
                    bins="auto",
                    density=True,
                    color=hist_color,
                    edgecolor="white",
                    linewidth=0.6,
                )
                if density and len(v) > 2 and np.ptp(v) > 0:
                    try:
                        kde = stats.gaussian_kde(v)
                        grid = np.linspace(v.min(), v.max(), 200)
                        ax.plot(grid, kde(grid), color="#c0392b", lw=1.4)
                    except Exception:
                        pass
                ax.set_yticks([])

            # ---------------- lower: scatter + fits ----------------
            elif i > j:
                pair = data[[names[j], names[i]]].dropna()
                x = pair[names[j]].to_numpy()
                y = pair[names[i]].to_numpy()
                ax.scatter(
                    x,
                    y,
                    s=point_size,
                    c=point_color,
                    alpha=point_alpha,
                    edgecolors="none",
                )
                if len(x) > 2 and np.ptp(x) > 0:
                    if lm:
                        b, a = np.polyfit(x, y, 1)
                        xr = np.array([x.min(), x.max()])
                        ax.plot(xr, a + b * xr, color="#c0392b", lw=1.3)
                    if smooth:
                        sx, sy = _lowess(x, y)
                        ax.plot(sx, sy, color="#2c7fb8", lw=1.3, ls="--")
                    if ellipse:
                        _corr_ellipse(
                            ax, x, y,
                            facecolor="none",
                            edgecolor="#c0392b",
                            lw=1.0,
                            alpha=0.8,
                        )

            # ---------------- upper: correlation ----------------
            else:
                pair = data[[names[j], names[i]]].dropna()
                if len(pair) > 2:
                    r, p = _corr_and_p(
                        pair[names[j]].to_numpy(), pair[names[i]].to_numpy(), method
                    )
                else:
                    r, p = np.nan, np.nan

                if fill_upper and np.isfinite(r):
                    ax.set_facecolor(mapper.to_rgba(r, alpha=0.35))

                label = "n/a" if not np.isfinite(r) else f"{r:.2f}"
                size = 10 + 20 * (abs(r) if np.isfinite(r) else 0)
                ax.text(
                    0.5, 0.56, label,
                    ha="center", va="center",
                    transform=ax.transAxes,
                    fontsize=size, fontweight="bold", color="#1a1a1a",
                )
                if stars and np.isfinite(p):
                    ax.text(
                        0.5, 0.2, _stars(p),
                        ha="center", va="center",
                        transform=ax.transAxes,
                        fontsize=13, color="#1a1a1a",
                    )
                ax.set_xticks([])
                ax.set_yticks([])

            # ---------------- axis labels only on the frame ----------------
            if i == k - 1:
                ax.set_xlabel(names[j], fontsize=9)
            else:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(names[i], fontsize=9)
            else:
                if not (i == j):
                    ax.set_yticklabels([])

            for s in ax.spines.values():
                s.set_linewidth(0.6)
                s.set_color("#999999")

    if title:
        fig.suptitle(title, fontsize=13, y=0.995)
    fig.tight_layout(pad=0.4)
    return fig


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    n = 300
    x1 = rng.normal(size=n)
    x2 = 0.8 * x1 + 0.6 * rng.normal(size=n)
    x3 = -0.5 * x1 + rng.normal(size=n)
    x4 = rng.gamma(2.0, 1.5, size=n)
    x5 = 0.4 * x4 + rng.normal(size=n) * 2
    x6 = rng.normal(size=n)
    demo = pd.DataFrame(
        {"height": x1, "weight": x2, "speed": x3,
         "income": x4, "spend": x5, "noise": x6}
    )
    fig = pairs_panels(demo, title="pairs_panels(df)")
    fig.savefig("pairs_demo.png", dpi=150, bbox_inches="tight")
    print("wrote pairs_demo.png")
