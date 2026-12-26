"""Publication figures. Annotations are calculated from the simulated curves."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullLocator

mpl.rcParams["pdf.fonttype"] = 42


def loglog(folder, name, x, y, a, b, r2):
    filename = {"KL": "kl", "W": "Wa", "SS": "ss", "WF": "wf"}[name]
    fig = plt.figure(figsize=(6, 4.5))
    ax = fig.add_axes([53.93625 / 432, 49.16 / 324, 367.26375 / 432, 264.04 / 324])
    ax.scatter(
        x,
        y,
        s=12,
        label=r"$(\log n,\ \log \tilde{\rho}_n)$",
        marker="x",
        color="#4C72B0",
        linewidths=1.5,
    )
    label = rf"$y={a:.3g}x{b:+.3g}$" + "\n" + rf"$R^2={r2:.3f}$"
    ax.plot(x, b + a * x, lw=2, label=label, color="#ff7f0e")
    ax.set_xlabel(r"$\log(n)$", fontsize=16)
    ax.set_ylabel(r"$\log(\tilde{\rho}_n)$", fontsize=14)
    ax.set_xlim(2, 5.25)
    ax.set_ylim((-4, 3.5) if name == "WF" else (-6, 1.5))
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=12)
    fig.savefig(folder / f"{filename}_loglog_fit.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def condition_number(folder, x, values):
    series = {
        "LW-L": ("#B34A10", "v", "-"),
        "KL-SCOPE": ("#163C68", "o", "-"),
        "W-SCOPE": ("#027D76", "s", "--"),
        "SS-SCOPE": ("#7A4492", "^", "-."),
        "WF-SCOPE": ("#A06D00", "D", ":"),
    }
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "mathtext.fontset": "stix",
            "text.color": "#17293c",
            "axes.labelcolor": "#17293c",
            "axes.edgecolor": "#718090",
            "xtick.color": "#203744",
            "ytick.color": "#203744",
            "axes.linewidth": 0.55,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "axes.axisbelow": True,
        }
    ):
        fig = plt.figure(figsize=(3.19, 1.92))
        ax = fig.add_axes([0.126, 0.235, 0.833, 0.739])

        ax.set_xscale("log", base=2)
        ax.set_xlim(2**-0.47, 2**16.52)
        ax.set_ylim(-0.065, 4.30)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xticks(x, [rf"$2^{{{int(np.log2(k))}}}$" for k in x])
        ax.minorticks_off()
        ax.tick_params(axis="x", labelsize=8.2, pad=1.7)
        ax.tick_params(axis="y", labelsize=7, pad=1.8)
        ax.grid(axis="y", lw=0.42, color="#dbe2e7")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for key, (color, mark, ls) in series.items():
            scale = {"WF-SCOPE": 0.65, "SS-SCOPE": 1.2}.get(key, 1.0)
            ax.plot(
                x,
                values[key],
                color=color,
                marker=mark,
                markersize=3.35 * scale,
                markeredgewidth=0.7,
                ls=ls,
                linewidth=1,
                markerfacecolor="white" if key in ("W-SCOPE", "SS-SCOPE") else color,
                zorder=4 if key == "LW-L" else 3,
                label=key,
            )
        ax.set_ylabel("Mean excess risk", labelpad=2.6)
        ax.set_xlabel(r"Condition number $\kappa$", labelpad=1.4)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0.025, 1.005),
            fontsize=6.8,
            handlelength=2,
            labelspacing=0.22,
            handletextpad=0.45,
            frameon=True,
            framealpha=1,
            facecolor="white",
            edgecolor="none",
            borderaxespad=0.12,
            borderpad=0.28,
        )
        fig.savefig(
            folder / "example1_kappa_pow2_compact.pdf",
            bbox_inches="tight",
            pad_inches=0.015,
            metadata={"CreationDate": None},
        )
        plt.close(fig)


scope_color = "#E46B08"
scope_text = "#AE4900"
linear_color = "#174C82"
nonlinear_color = "#80459E"
ink = "#17293c"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "mathtext.fontset": "stix",
    "text.color": ink,
    "axes.labelcolor": ink,
    "axes.edgecolor": "#718090",
    "xtick.color": "#203744",
    "ytick.color": "#203744",
    "axes.linewidth": 0.65,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "legend.fontsize": 8.6,
    "legend.frameon": False,
    "axes.formatter.useoffset": False,
}


def curves(ax, summary, x):
    for label, color, ls, width in [
        ("W-SCOPE", scope_color, "-", 1.8),
        ("LW-L", linear_color, (0, (5, 2.4)), 1.35),
        ("LW-NL", nonlinear_color, (0, (1.25, 1.9)), 1.45),
    ]:
        y = (
            summary["risk"]
            if label == "W-SCOPE"
            else np.full_like(x, summary["baselines"][label])
        )
        ax.plot(
            x, y, label=label, c=color, ls=ls, lw=width, zorder=4 if label == "W-SCOPE" else 3
        )
    ax.tick_params(pad=2.8)
    ax.grid(axis="y", lw=0.48, color="#d9e2eb")


def panel(ax, n, summary, detail):
    rho, opt = summary["minimizer"], summary["min_error"]
    x = summary["rho"]
    if detail:
        x = 100 * (x / rho)
        lo, hi = 100 * np.array([summary["left"], summary["right"]]) / rho
        ref = min(summary["baselines"].values())
        ax.axvspan(lo, hi, ymax=0.896, color="#FFF0DE", lw=0, zorder=0)
        for bound in (lo, hi):
            ax.axvline(bound, ymax=0.896, color="#DD8A3D", lw=0.8, ls=(0, (3, 2.4)), zorder=2)
            ax.plot(bound, ref, "o", ms=3.8, mfc="white", mec=scope_color, mew=1.0, zorder=6)
            ax.text(
                bound,
                0.917,
                f"{bound:.2f}%",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=7.9,
                color=scope_text,
            )
    curves(ax, summary, x)
    ax.plot(
        100 if detail else rho,
        opt,
        "o",
        ms=5.1,
        mfc=scope_color,
        mec="white",
        mew=0.75,
        zorder=6,
    )
    if not detail:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1.0e-5, 2000)
        ax.set_xticks(
            [1.0e-5, 1.0e-3, 0.1, 10.0, 2000],
            [r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$", r"$10$", "2000"],
        )
        if n == 20:
            ax.set_ylim(0.107, 1.0e7)
            ax.set_yticks([1, 1.0e2, 1.0e4, 1.0e6], [r"$1$", r"$10^2$", r"$10^4$", r"$10^6$"])
        else:
            ax.set_ylim(0.207, 1.73)
            ax.set_yticks([0.25, 0.4, 0.6, 1, 1.5], ["0.25", "0.40", "0.60", "1.00", "1.50"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(r"Radius $\rho$", labelpad=3.8)
        ax.set_ylabel("Mean excess risk", labelpad=3)
    else:
        if n == 20:
            ax.set_xlim(100 * 110 / rho, 100 * 310 / rho)
            ax.set_ylim(0.302, 0.436)
            ax.set_yticks(np.arange(32, 43, 2) / 100.0)
        else:
            ax.set_xlim(100 * 24 / rho, 100 * 80 / rho)
            ax.set_ylim(0.244, 0.290)
            ax.set_yticks(np.arange(25, 29, 1) / 100.0)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ticks = np.arange(60, 161, 20)
        ax.set_xticks(ticks, [f"{t}%" for t in ticks])
        ax.get_xticklabels()[list(ticks).index(100)].set_weight("bold")
        ax.set_xlabel("Radius relative to the optimum", labelpad=5)
        ax.set_ylabel("Mean excess risk", labelpad=3.7)
        ax.annotate(
            r"$\rho\approx " + f"{rho:.2f}" + r"$",
            (100, opt),
            xytext=(0, -6.5),
            textcoords="offset points",
            ha="center",
            va="top",
            color=scope_text,
            fontsize=9.5,
        )
        for label, c in [("LW-L", linear_color), ("LW-NL", nonlinear_color)]:
            value = summary["baselines"][label]
            ax.annotate(
                f"{label}  {value:.5f}",
                xy=((lo + hi) / 2, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=c,
            )


def sensitivity(folder, results):
    with mpl.rc_context(STYLE):
        titles = ["Full range", "Near the minimum"]
        fig, axes = plt.subplots(2, 2, figsize=(7.15, 6.14))
        fig.subplots_adjust(
            left=0.09, right=0.977, bottom=0.139, top=0.937, wspace=0.355, hspace=0.55
        )
        for i, (n, summary) in enumerate(results.items()):
            for j, ax in enumerate(axes[i]):
                panel(ax, n, summary, detail=bool(j))
                ax.set_title(
                    f"({chr(97 + i * 2 + j)})  " + titles[j] + rf",  $n={n}$", loc="left", pad=6
                )
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="lower center",
            bbox_to_anchor=(0.52, 0.003),
            ncol=3,
            handlelength=2.5,
            handletextpad=0.54,
            columnspacing=1.8,
        )
        fig.savefig(
            folder / "risk_rho_p30.pdf",
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.055,
            metadata={"CreationDate": None},
        )
        plt.close(fig)


def scenes(folder, items):
    """Show the same scene IDs and order as Table 6, with matching mask and crop."""
    fig, axes = plt.subplots(2, len(items), figsize=(20, 8))
    for col, (name, rgb, mask, crop) in enumerate(items):
        top, bottom, left, right = crop
        ax = axes[0, col]
        ax.imshow((rgb - rgb.min()) / np.ptp(rgb))
        ax.set_title(name, fontsize=18, pad=10)
        ax.add_patch(
            plt.Rectangle(
                (left - 0.5, top - 0.5),
                right - left,
                bottom - top,
                edgecolor="red",
                facecolor="none",
                linewidth=2,
            )
        )
        ax.axis("off")
        axes[1, col].imshow(mask, cmap="gray", interpolation="nearest")
        axes[1, col].axis("off")
    fig.subplots_adjust(wspace=0.05, hspace=0.08)
    fig.savefig(
        folder / "hyperspectral_anomaly_visualization-1.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None},
        dpi=175,
    )
    plt.close(fig)
