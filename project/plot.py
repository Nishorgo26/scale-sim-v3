"""Plot existing ResNet-18 results without rerunning simulations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent
OUT = PROJECT / "plots"

ORDER = ["baseline", "pot", "apot", "mitchell"]
LABELS = ["Baseline", "PoT", "APoT", "Mitchell"]
COLORS = ["#64748b", "#159895", "#e9a23b", "#8b6fc0"]
CONDITION = "ResNet-18 | WS | 32×32 | SRAM setting: 64 KB"
NOTE = (
    "Cycles exclude initial prefetch; EDP = estimated energy × cycles."
)


def save(fig, name, note=NOTE):
    fig.text(0.02, 0.02, note, fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for extension in ("png", "pdf"):
        path = OUT / f"{name}.{extension}"
        fig.savefig(path, dpi=200)
        print(f"Saved: {path}")
    plt.close(fig)


def plot_workflow():
    """Figure 1: performance/energy and accuracy evaluation paths."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, text, color):
        ax.text(
            x, y, text,
            ha="center", va="center", fontsize=11,
            bbox=dict(
                boxstyle="round,pad=0.7",
                facecolor=color,
                edgecolor="#475569",
            ),
        )

    def arrow(start, end):
        ax.annotate(
            "", xy=end, xytext=start,
            arrowprops=dict(
                arrowstyle="->", color="#475569", lw=1.6
            ),
        )

    ax.set_title("Figure 1. Evaluation workflow", fontsize=17, pad=15)

    box(3, 5.8,
        "Workload topology + hardware configuration\n"
        "Array size, dataflow, cycles per MAC", "#e2e8f0")
    box(9, 5.8,
        "Pretrained model + evaluation images\n"
        "Same dataset across compared PE variants", "#e2e8f0")

    box(3, 4.1,
        "SCALE-Sim\n"
        "Cycles + SRAM / DRAM access counts", "#ccfbf1")
    box(9, 4.1,
        "Functional arithmetic evaluation\n"
        "PoT / APoT weights; Mitchell operations", "#ede9fe")

    box(3, 2.4,
        "Energy model + documented costs\n"
        "MAC / SRAM / DRAM energy; EDP", "#ccfbf1")
    box(9, 2.4,
        "Top-1 accuracy\n"
        "Imagenette validation subsets", "#ede9fe")

    box(6, 0.7,
        "Match results by model and PE variant\n"
        "Energy breakdown | EDP comparisons | EDP vs. accuracy",
        "#fef3c7")

    arrow((3, 5.25), (3, 4.65))
    arrow((9, 5.25), (9, 4.65))
    arrow((3, 3.55), (3, 2.95))
    arrow((9, 3.55), (9, 2.95))
    arrow((3, 1.85), (5, 1.2))
    arrow((9, 1.85), (7, 1.2))

    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        path = OUT / f"figure1_workflow.{extension}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)



def plot_pot_savings():
    """Decompose WS savings using fixed PoT as the intermediate configuration."""
    capacities = [64, 512]
    parts = []
    for kb in capacities:
        rows = pd.read_csv(PROJECT / "results" / f"resnet18_ws_sram{kb}.csv")
        rows = rows.query("workload == 'resnet18' and dataflow == 'ws' and sram_kb == @kb")
        rows = rows.set_index(["pe", "array_mode", "side"])
        base = rows.loc[("baseline", "fixed", 32)]
        fixed = rows.loc[("pot", "fixed", 32)]
        iso = rows.loc[("pot", "iso", 45)]
        larger = fixed.E_total_uJ - iso.E_total_uJ
        weights = (base.E_sram_uJ - fixed.E_sram_uJ) + (base.E_dram_uJ - fixed.E_dram_uJ)
        mac = base.E_mac_uJ - fixed.E_mac_uJ
        if not np.isclose(larger + weights + mac, base.E_total_uJ - iso.E_total_uJ):
            raise ValueError(f"Invalid energy decomposition at {kb} KB")
        parts.append([larger, weights, mac])

    fig, ax = plt.subplots(figsize=(9, 4))
    left = np.zeros(len(capacities))
    for values, label, color in zip(np.array(parts).T, ["Larger array", "4-bit weights", "Cheaper MAC"],
                                    ["#475569", "#16867b", "#a35d12"]):
        bars = ax.barh(["64 KB", "512 KB"], values, left=left, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], label_type="center",
                     fontsize=9, color="white")
        left += values
    ax.invert_yaxis()
    ax.set_xlabel("Estimated energy saved (µJ)")
    ax.set_title("Figure 2. Sources of equal-area PoT energy savings\nResNet-18 | WS")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    save(fig, "figure2_pot_savings", "SRAM capacity is per buffer. Baseline: 32×32. Equal-area PoT: 45×45.")


def equal_area_edp():
    files = ["resnet18_ws_sram64.csv", "resnet18_os_is_sram64.csv"]
    rows = pd.concat([pd.read_csv(PROJECT / "results" / f) for f in files])
    rows = rows.query("workload == 'resnet18' and array_mode == 'iso' and sram_kb == 64")
    sides = {"baseline": 32, "pot": 45, "apot": 35, "mitchell": 34, "bitserial": 45}
    if not rows["side"].eq(rows["pe"].map(sides)).all():
        raise ValueError("Unexpected equal-area array size")
    values = rows["EDP_uJ_cycles"]
    if not (np.isfinite(values) & (values > 0)).all() or not np.allclose(
        values, rows["E_total_uJ"] * rows["cycles"]
    ):
        raise ValueError("Invalid energy-delay product")
    edp = rows.pivot(index="pe", columns="dataflow", values="EDP_uJ_cycles")
    edp = edp.reindex(index=list(sides), columns=["ws", "os", "is"])
    if edp.loc[ORDER].isna().any().any() or pd.isna(edp.loc["bitserial", "ws"]):
        raise ValueError("Incomplete ResNet-18 dataflow comparison")
    return edp.div(edp.loc["baseline"], axis="columns")


def plot_dataflow_edp(edp):
    """Compare equal-area EDP relative to each dataflow's own baseline."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(edp))
    width = 0.25
    for i, (flow, color) in enumerate(zip(edp.columns, ["#475569", "#16867b", "#d18d27"])):
        # Missing measurements stay blank.
        measured = edp[flow].notna()
        bars = ax.bar(x[measured] + (i - 1) * width, edp.loc[measured, flow],
                      width, color=color, label=flow.upper())
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    ax.axhline(1, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_ylim(0, edp.max().max() * 1.15)
    ax.set_xticks(x, LABELS + ["Bit-serial"])
    ax.set_ylabel("EDP relative to same-dataflow baseline")
    ax.set_title("Figure 3. Equal-area EDP by PE and dataflow\nResNet-18 | 64 KB per SRAM buffer")
    ax.legend(ncol=3, loc="upper left")
    save(fig, "figure3_edp_dataflow",
         "Cycles exclude initial prefetch. Blank bars indicate unavailable measurements.")


def plot_accuracy_edp(relative):
    """Figure 4: one point per PE under the same simulated hardware conditions."""
    results = PROJECT / "results"
    full = pd.read_csv(results / "accuracy_500.csv").query("workload == 'resnet18'").set_index(
        "pe")
    subset = pd.read_csv(results / "accuracy_mitchell_100.csv").query(
        "workload == 'resnet18'").set_index("pe")
    if not all(table.index.is_unique for table in (full, subset)):
        raise ValueError("Expected one row per PE in each Figure 4 input")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    offsets = [(-16, 26), (8, 9), (8, -26), (-15, -27)]
    for pe, name, color, offset in zip(ORDER, LABELS, COLORS, offsets):
        record = (subset if pe == "mitchell" else full).loc[pe]
        score = record.top1_pct
        point = (score, relative[pe])
        ax.scatter(*point, s=85, color=color, edgecolors="black", linewidths=0.5, zorder=3)
        ax.annotate(f"{name} {score:g}% (n={int(record.num_images)})", point,
                    xytext=offset, textcoords="offset points",
                    ha="right" if offset[0] < 0 else "left", va="center", fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=color))
    ax.set_xlim(15, 88)
    ax.margins(y=0.38)
    ax.set_title("Figure 4. Equal-area EDP versus top-1 accuracy\nResNet-18 | WS | 64 KB per SRAM buffer")
    ax.set_xlabel("Imagenette top-1 accuracy (%)")
    ax.set_ylabel("EDP relative to WS baseline")
    ax.grid(alpha=0.2)
    ref = subset.loc["baseline"]
    save(fig, "figure4_edp_accuracy",
         f"Mitchell's matched baseline: {ref.top1_pct:g}% on {int(ref.num_images)} images. "
         "The plotted baseline uses the 500-image subset.\n"
         "EDP uses simulated energy × cycles excluding initial prefetch.")


def main():

    plot_workflow()
    plot_pot_savings()
    edp = equal_area_edp()
    plot_dataflow_edp(edp)
    plot_accuracy_edp(edp["ws"])

    data = pd.read_csv(PROJECT / "results" / "all.csv")
    selected = data[
        (data["workload"] == "resnet18")
        & (data["dataflow"] == "ws")
        & (data["array_mode"] == "fixed")
        & (data["side"] == 32)
        & (data["sram_kb"] == 64)
        & data["pe"].isin(ORDER)
    ].copy()

    if selected["pe"].duplicated().any():
        raise ValueError("Duplicate PE results for the selected conditions.")

    missing = set(ORDER) - set(selected["pe"])
    if missing:
        raise ValueError(f"Missing results: {sorted(missing)}")

    selected = selected.set_index("pe").loc[ORDER]
    metrics = [
        "E_mac_uJ", "E_sram_uJ", "E_dram_uJ",
        "E_total_uJ", "cycles", "EDP_uJ_cycles",
    ]
    if not np.isfinite(selected[metrics].to_numpy(dtype=float)).all():
        raise ValueError("Results contain missing or non-finite values.")

    if not np.allclose(
        selected["E_total_uJ"],
        selected[["E_mac_uJ", "E_sram_uJ", "E_dram_uJ"]].sum(axis=1),
    ):
        raise ValueError("Energy components do not sum to total energy.")

    if not np.allclose(
        selected["EDP_uJ_cycles"],
        selected["E_total_uJ"] * selected["cycles"],
    ):
        raise ValueError("EDP does not match energy × cycles.")

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})

    # Energy breakdown: convert microjoules to millijoules.
    fig, ax = plt.subplots(figsize=(9, 5))
    left = np.zeros(len(ORDER))
    components = [
        ("E_mac_uJ", "MAC", "#159895"),
        ("E_sram_uJ", "SRAM", "#e9a23b"),
        ("E_dram_uJ", "DRAM", "#64748b"),
    ]
    for column, label, color in components:
        values = selected[column].to_numpy() / 1000
        ax.barh(LABELS, values, left=left, label=label, color=color)
        left += values

    baseline_energy = selected.loc["baseline", "E_total_uJ"]

    for i, pe in enumerate(ORDER):
        total_uJ = selected.loc[pe, "E_total_uJ"]
        total_mJ = total_uJ / 1000
        saving = (1 - total_uJ / baseline_energy) * 100

        label = f"{total_mJ:.2f} mJ"
        if pe != "baseline":
            label += f"  (-{saving:.2f}%)"

        ax.text(
            total_mJ + 0.15, i, label,
            va="center", fontsize=10,
        )

    ax.set_xlim(0, selected["E_total_uJ"].max() / 1000 * 1.30)


    ax.invert_yaxis()
    ax.set_xlabel("Estimated energy (mJ)")
    ax.set_title(f"Energy breakdown\n{CONDITION}")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.15))
    save(fig, "resnet18_ws_energy")

    # EDP relative to the baseline.
    baseline_edp = selected.loc["baseline", "EDP_uJ_cycles"]
    if baseline_edp <= 0:
        raise ValueError("Baseline EDP must be positive.")
    relative_edp = selected["EDP_uJ_cycles"] / baseline_edp

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(LABELS, relative_edp, color=COLORS)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.axhline(1, color="#333333", linestyle="--", linewidth=1)
    ax.set_ylim(0, max(relative_edp) * 1.18)
    ax.set_ylabel("Normalized EDP (Baseline = 1)")
    ax.set_title(f"EDP comparison\n{CONDITION}")
    save(fig, "resnet18_ws_edp")

    # Cycle comparison.
    million_cycles = selected["cycles"] / 1_000_000
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(LABELS, million_cycles, color=COLORS)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_ylim(0, max(million_cycles) * 1.18)
    ax.set_ylabel("Cycles (millions, excluding initial prefetch)")
    ax.set_title(f"Cycle comparison\n{CONDITION}")
    save(fig, "resnet18_ws_cycles")


if __name__ == "__main__":
    main()