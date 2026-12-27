"""Write numeric tables and LaTeX fragments for the paper."""

import numpy as np

from .common import write_csv


def _number(x, digits, bold):
    if np.isnan(x):
        return r"\multicolumn{1}{c}{--}"
    if abs(x) >= 1.0e5:
        mantissa, exponent = f"{x:.1e}".split("e")
        value = rf"\({mantissa}\!\times\!10^{{{int(exponent)}}}\)"
    elif abs(x) >= 100 and digits == 4:
        decimals = 4 - int(np.floor(np.log10(abs(x))))
        value = f"{x:.{decimals}f}"
    else:
        value = f"{x:.{digits}f}"
    return r"\textbf{" + value + "}" if bold else value


def _row(fields):
    return " & ".join(fields) + r" \\"


def _paired_panels(headers, rows):
    """Table 4 has two panels, each with its own n and method columns."""
    dimensions = sorted({row[0] for row in rows})
    panels = [[r[1:] for r in rows if r[0] == p] for p in dimensions]
    count = len(headers) - 1
    spec = r"@{\hspace{1.4em}}".join(["r" * count] * len(panels))
    lines = [
        _row([rf"\multicolumn{{{count}}}{{c}}{{$p={p}$}}" for p in dimensions]),
        r"\hline",
        _row(headers[1:] * len(panels)),
        r"\hline",
    ]
    lines.extend(
        _row(field for panel in pair for field in panel) for pair in zip(*panels, strict=True)
    )
    return spec, lines


def save_table(folder, number, labels, methods, rows, *, maximize=False, digits=4):
    """Use arithmetic means and compare full-precision values before rounding."""
    file = folder / f"table{number}"
    write_csv(
        file.with_suffix(".csv"),
        (*labels, *methods),
        [["" if v is None else v for v in row] for row in rows],
    )
    matrix = np.array([row[len(labels) :] for row in rows], dtype=float)
    if np.isinf(matrix).any():
        raise ArithmeticError("Nonfinite table entry")
    best = np.nanmax(matrix, axis=0) if maximize else np.nanmin(matrix, axis=1)[:, None]
    wins = matrix == best
    formats = [digits] * len(methods) if isinstance(digits, int) else digits
    names = {"p": "$p$", "n": "$n$", "kappa": r"$\kappa$"}
    names.update({s: "$" + s + "$" for s in methods if s.startswith("n=")})
    heads = [names.get(s, s.replace("%", r"\%")) for s in (*labels, *methods)]
    printed = []
    for row, values, bolds in zip(rows, matrix, wins, strict=True):
        prefix = list(map(str, row[: len(labels)]))
        if labels == ("kappa",):
            prefix = [rf"$2^{{{int(np.log2(row[0]))}}}$"]
        body = [_number(*args) for args in zip(values, formats, bolds, strict=True)]
        printed.append(prefix + body)
    if labels == ("p", "n"):
        spec, lines = _paired_panels(heads, printed)
    else:
        spec = ("l" if maximize else "r") * len(labels) + "r" * len(methods)
        lines = [_row(heads), r"\hline"]
        for fields in printed:
            if fields[0] == "KL-SCOPE":
                lines.append(r"\hline")
            lines.append(_row(fields))
    content = [
        r"\begin{tabular}{@{}" + spec + r"@{}}",
        r"\hline",
        *lines,
        r"\hline",
        r"\end{tabular}",
    ]
    file.with_suffix(".tex").write_text("\n".join(content) + "\n", encoding="utf-8")
