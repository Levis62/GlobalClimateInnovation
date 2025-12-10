import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------
# Paths & constants
# -------------------------------------------------------------------
OUT_DIR = os.getenv("OUT_DIR", "out")
RANK_PATH = os.path.join(OUT_DIR, "country_sector_year_ranking.csv")
FIG_DIR = os.path.join(OUT_DIR, "figs_q1")
os.makedirs(FIG_DIR, exist_ok=True)

YEAR_MIN_DEFAULT = 1997
YEAR_MAX_DEFAULT = 2022  # <- hard cap to avoid 2023 in all figures


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def load_rank(metric: str) -> tuple[pd.DataFrame, str]:
    """Load ranking CSV and ensure metric column exists."""
    df = pd.read_csv(RANK_PATH)

    if "year" in df.columns:
        # Make sure year is numeric
        df["year"] = pd.to_numeric(df["year"], errors="coerce")

    if metric not in df.columns:
        if metric == "LI_plus" and "LI_raw" in df.columns:
            print("[viz_q1] LI_plus not found; falling back to LI_raw.")
            metric = "LI_raw"
        else:
            raise ValueError(f"Metric '{metric}' not found in ranking file.")

    return df, metric


def top_countries_overall(df: pd.DataFrame, metric: str, top_n: int) -> pd.Index:
    """Select top countries by average leadership score."""
    winners = (
        df.groupby("country")[metric]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    return winners


# -------------------------------------------------------------------
# Plots
# -------------------------------------------------------------------
def plot_timeseries(
    df: pd.DataFrame,
    metric: str,
    countries: pd.Index,
    year_min: int,
    year_max: int,
    fname: str,
) -> None:
    """Line plot of leadership index over time for top countries."""
    # Filter year range and copy
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)].copy()

    plt.figure(figsize=(14, 7))

    colors = plt.cm.tab10(np.linspace(0, 1, len(countries)))

    for idx, c in enumerate(countries):
        g = df[df["country"] == c].sort_values("year")
        if g.empty:
            continue
        plt.plot(
            g["year"],
            g[metric],
            marker="o",
            label=c,
            color=colors[idx],
            linewidth=2,
            markersize=6,
            alpha=0.8,
        )

    plt.axhline(0, linestyle="--", linewidth=1, color="gray", alpha=0.5)
    plt.title(
        f"Top {len(countries)} Countries in Climate Innovation Leadership Over Time",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )
    plt.xlabel("Year", fontsize=13, fontweight="bold")
    plt.ylabel(f"Leadership Index ({metric})", fontsize=13, fontweight="bold")
    plt.legend(
        title="Country",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=True,
        fontsize=10,
    )
    plt.grid(axis="y", alpha=0.3, linestyle="--")

    years = sorted(df["year"].dropna().unique())
    if years:
        # Ensure 2022 is always shown
        xticks = list(years[::2])
        if year_max not in xticks:
            xticks.append(year_max)
        xticks = sorted(xticks)

        plt.xticks(xticks, [int(y) for y in xticks], rotation=45)



    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, fname)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {out_path}")


def plot_heatmap_country_year(
    df: pd.DataFrame,
    metric: str,
    countries: pd.Index,
    year_min: int,
    year_max: int,
    fname: str,
) -> None:
    """Heatmap of leadership by country-year (averaged across sectors)."""
    # Filter to range AND explicitly drop any year > year_max (kills 2023)
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)].copy()

    # Pivot to country x year matrix (avg across sectors)
    m = (
        df[df["country"].isin(countries)]
        .groupby(["country", "year"], as_index=False)[metric]
        .mean()
        .pivot(index="country", columns="year", values=metric)
    )

    # Reorder countries by average performance
    country_avg = m.mean(axis=1).sort_values(ascending=False)
    m = m.loc[country_avg.index]

    fig, ax = plt.subplots(figsize=(16, 8))

    sns.heatmap(
        m,
        annot=False,
        cmap="viridis",
        cbar_kws={"label": "Leadership Index"},
        linewidths=0.5,
        linecolor="white",
        ax=ax,
    )

    ax.set_title(
        f"Climate Innovation Leadership by Country and Year (Top {len(countries)}, {year_min}-{year_max})",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )
    ax.set_xlabel("Year", fontsize=13, fontweight="bold")
    ax.set_ylabel("Country", fontsize=13, fontweight="bold")

    years = [int(y) for y in m.columns]
    ax.set_xticklabels(years, rotation=45, ha="right")
    ax.set_yticklabels(m.index, rotation=0)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, fname)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    m.to_csv(os.path.join(FIG_DIR, "country_year_heatmap_data.csv"))
    print(f"✓ Saved: {out_path}")


def plot_yearly_winners(
    df: pd.DataFrame,
    metric: str,
    year_min: int,
    year_max: int,
    fname: str,
) -> None:
    """Show the top-performing country each year."""
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)].copy()

    # Keep only rows with non-missing metric
    df = df.dropna(subset=[metric])

    # Average across sectors within each (country, year)
    yearly = (
        df.groupby(["year", "country"], as_index=False)[metric]
        .mean()
        .reset_index(drop=True)
    )

    if yearly.empty:
        print("[viz_q1] No data available for yearly winners plot.")
        return

    # For each year, select country with max metric
    idx = yearly.groupby("year")[metric].idxmax()
    winners = yearly.loc[idx].reset_index(drop=True)

    winners.to_csv(os.path.join(FIG_DIR, "yearly_winners.csv"), index=False)

    plt.figure(figsize=(14, 7))

    unique_countries = winners["country"].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_countries)))
    color_map = dict(zip(unique_countries, colors))

    for country in unique_countries:
        country_data = winners[winners["country"] == country]
        plt.scatter(
            country_data["year"],
            country_data[metric],
            s=100,
            color=color_map[country],
            label=country,
            alpha=0.7,
        )

    for _, r in winners.iterrows():
        plt.text(
            r["year"],
            r[metric],
            r["country"],
            fontsize=9,
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.title(
        f"Annual Climate Innovation Leaders ({year_min}-{year_max})",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )
    plt.xlabel("Year", fontsize=13, fontweight="bold")
    plt.ylabel("Leadership Index", fontsize=13, fontweight="bold")
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

    years = sorted(winners["year"].unique())
    if years:
        xticks = list(years[::2])
        if year_max not in xticks:
            xticks.append(year_max)
        xticks = sorted(xticks)
        plt.xticks(xticks, [int(y) for y in xticks], rotation=45)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, fname)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {out_path}")


def plot_sector_heatmap(
    df: pd.DataFrame,
    metric: str,
    countries: pd.Index,
    year_min: int,
    year_max: int,
    fname: str,
) -> None:
    """Heatmap of sectoral leadership by country (average over years)."""
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)].copy()

    m = (
        df[df["country"].isin(countries)]
        .groupby(["sector", "country"], as_index=False)[metric]
        .mean()
        .pivot(index="sector", columns="country", values=metric)
        .fillna(0)
    )

    sector_totals = m.sum(axis=1).sort_values(ascending=False)
    m = m.loc[sector_totals.index]

    fig, ax = plt.subplots(figsize=(14, max(8, 0.5 * len(m.index) + 3)))

    sns.heatmap(
        m,
        annot=False,
        cmap="RdYlGn",
        cbar_kws={"label": "Leadership Index"},
        linewidths=0.5,
        linecolor="white",
        ax=ax,
    )

    ax.set_title(
        f"Sectoral Innovation Leadership by Country (Average {year_min}-{year_max})",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )
    ax.set_xlabel("Country", fontsize=13, fontweight="bold")
    ax.set_ylabel("Sector", fontsize=13, fontweight="bold")
    ax.set_xticklabels(m.columns, rotation=45, ha="right")
    ax.set_yticklabels(m.index, rotation=0)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, fname)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    m.to_csv(os.path.join(FIG_DIR, "sector_country_heatmap_data.csv"))
    print(f"✓ Saved: {out_path}")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="LI_plus", choices=["LI_plus", "LI_raw"])
    ap.add_argument("--top_n", type=int, default=10)
    args = ap.parse_args()

    df, metric = load_rank(args.metric)

    # Determine available years then clip to [1997, 2022]
    years = df["year"].dropna().astype(int)
    year_min = max(YEAR_MIN_DEFAULT, years.min())
    year_max = min(YEAR_MAX_DEFAULT, years.max())

    # Global filter used for top-country calculation
    df_use = df[(df["year"] >= year_min) & (df["year"] <= year_max)].copy()

    countries = top_countries_overall(df_use, metric, args.top_n)

    print("\n" + "=" * 70)
    print(f" Generating Section 2.3 Figures ({year_min}-{year_max})")
    print("=" * 70 + "\n")

    plot_timeseries(
        df_use, metric, countries, year_min, year_max, f"leaders_timeseries_{metric}.png"
    )
    plot_heatmap_country_year(
        df_use,
        metric,
        countries,
        year_min,
        year_max,
        f"heatmap_country_year_{metric}.png",
    )
    plot_yearly_winners(
        df_use, metric, year_min, year_max, f"yearly_winner_{metric}.png"
    )
    plot_sector_heatmap(
        df_use, metric, countries, year_min, year_max, f"heatmap_sector_{metric}.png"
    )

    summary = (
        df_use.groupby("country")[metric]
        .agg(["mean", "std", "count"])
        .sort_values("mean", ascending=False)
        .head(args.top_n)
        .reset_index()
    )
    summary_path = os.path.join(FIG_DIR, f"leaders_summary_{metric}.csv")
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 70)
    print(f"✓ All figures and tables saved to: {FIG_DIR}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
