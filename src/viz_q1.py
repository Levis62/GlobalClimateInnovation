import argparse, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

OUT_DIR = os.getenv("OUT_DIR", "out")
RANK_PATH = os.path.join(OUT_DIR, "country_sector_year_ranking.csv")
FIG_DIR = os.path.join(OUT_DIR, "figs_q1")
os.makedirs(FIG_DIR, exist_ok=True)

def load_rank(metric: str) -> pd.DataFrame:
    df = pd.read_csv(RANK_PATH)
    if metric not in df.columns:
        # fallback if LI_plus missing
        if metric == "LI_plus":
            print("[viz_q1] LI_plus not found; falling back to LI_raw.")
            metric = "LI_raw"
    return df, metric

def top_countries_overall(df: pd.DataFrame, metric: str, top_n: int) -> pd.Index:
    winners = (
        df.groupby("country")[metric]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    return winners

def plot_timeseries(df: pd.DataFrame, metric: str, countries: pd.Index, fname: str):
    """
    FIXED: Clean year format and extend to 1997-2021
    """
    # Filter to 1997-2021 range
    df = df[(df['year'] >= 1997) & (df['year'] <= 2021)].copy()
    
    plt.figure(figsize=(14, 7))
    
    # Use a better color palette
    colors = plt.cm.tab10(np.linspace(0, 1, len(countries)))
    
    for idx, c in enumerate(countries):
        g = df[df["country"] == c].sort_values("year")
        plt.plot(g["year"], g[metric], marker="o", label=c, 
                color=colors[idx], linewidth=2, markersize=6, alpha=0.8)
    
    plt.axhline(0, linestyle="--", linewidth=1, color='gray', alpha=0.5)
    plt.title(f"Top {len(countries)} Countries in Climate Innovation Leadership Over Time", 
              fontsize=15, fontweight='bold', pad=20)
    plt.xlabel("Year", fontsize=13, fontweight='bold')
    plt.ylabel("Leadership Index (LI_plus)", fontsize=13, fontweight='bold')
    plt.legend(title="Country", bbox_to_anchor=(1.02, 1), loc="upper left", 
              frameon=True, fontsize=10)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Format x-axis to show clean years
    years = sorted(df['year'].unique())
    plt.xticks(years[::2], [int(y) for y in years[::2]], rotation=45)  # Show every other year
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {fname}")

def plot_heatmap_country_year(df: pd.DataFrame, metric: str, countries: pd.Index, fname: str):
    """
    FIXED: Clean year format (remove .0) and extend to 1997-2021
    """
    # Filter to 1997-2021 range
    df = df[(df['year'] >= 1997) & (df['year'] <= 2021)].copy()
    
    # Pivot to country x year matrix (avg across sectors)
    m = (
        df[df["country"].isin(countries)]
        .groupby(["country","year"], as_index=False)[metric].mean()
        .pivot(index="country", columns="year", values=metric)
    )
    
    # Reorder countries by average performance
    country_avg = m.mean(axis=1).sort_values(ascending=False)
    m = m.loc[country_avg.index]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Use better colormap
    sns.heatmap(m, annot=False, cmap='viridis', cbar_kws={'label': 'Leadership Index'},
                linewidths=0.5, linecolor='white', ax=ax)
    
    ax.set_title(f"Climate Innovation Leadership by Country and Year (Top {len(countries)})",
                fontsize=15, fontweight='bold', pad=20)
    ax.set_xlabel("Year", fontsize=13, fontweight='bold')
    ax.set_ylabel("Country", fontsize=13, fontweight='bold')
    
    # Format x-axis labels to show clean years
    years = [int(y) for y in m.columns]
    ax.set_xticklabels(years, rotation=45, ha='right')
    
    # Format y-axis
    ax.set_yticklabels(m.index, rotation=0)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=300, bbox_inches='tight')
    plt.close()
    m.to_csv(os.path.join(FIG_DIR, "country_year_heatmap_data.csv"))
    print(f"✓ Saved: {fname}")

def plot_yearly_winners(df: pd.DataFrame, metric: str, fname: str):
    """
    Show the top-performing country each year
    FIXED: Clean year format and extend to 1997-2021
    """
    # Filter to 1997-2021 range
    df = df[(df['year'] >= 1997) & (df['year'] <= 2021)].copy()
    
    # One winner per year (averaging across sectors)
    yearly = (
        df.groupby(["country","year"], as_index=False)[metric].mean()
        .sort_values(["year", metric], ascending=[True, False])
    )
    winners = yearly.loc[yearly.groupby("year")[metric].idxmax()].reset_index(drop=True)
    winners.to_csv(os.path.join(FIG_DIR, "yearly_winners.csv"), index=False)

    plt.figure(figsize=(14, 7))
    
    # Create color mapping for countries
    unique_countries = winners['country'].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_countries)))
    color_map = dict(zip(unique_countries, colors))
    
    for country in unique_countries:
        country_data = winners[winners['country'] == country]
        plt.scatter(country_data["year"], country_data[metric], 
                   s=100, color=color_map[country], label=country, alpha=0.7)
    
    # Add country labels
    for _, r in winners.iterrows():
        plt.text(r["year"], r[metric], r["country"], 
                fontsize=9, ha='center', va='bottom', fontweight='bold')
    
    plt.title("Annual Climate Innovation Leaders (1997-2021)", 
             fontsize=15, fontweight='bold', pad=20)
    plt.xlabel("Year", fontsize=13, fontweight='bold')
    plt.ylabel("Leadership Index", fontsize=13, fontweight='bold')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
    
    # Clean year format
    years = sorted(winners['year'].unique())
    plt.xticks(years[::2], [int(y) for y in years[::2]], rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {fname}")

def plot_sector_heatmap(df: pd.DataFrame, metric: str, countries: pd.Index, fname: str):
    """
    Show sectoral specialization by country
    """
    # Average across years within each (country, sector)
    m = (
        df[df["country"].isin(countries)]
        .groupby(["sector","country"], as_index=False)[metric].mean()
        .pivot(index="sector", columns="country", values=metric)
        .fillna(0)
    )
    
    # Sort sectors by total activity
    sector_totals = m.sum(axis=1).sort_values(ascending=False)
    m = m.loc[sector_totals.index]
    
    fig, ax = plt.subplots(figsize=(14, max(8, 0.5*len(m.index)+3)))
    
    sns.heatmap(m, annot=False, cmap='RdYlGn', cbar_kws={'label': 'Leadership Index'},
                linewidths=0.5, linecolor='white', ax=ax)
    
    ax.set_title(f"Sectoral Innovation Leadership by Country (Average 1997-2021)",
                fontsize=15, fontweight='bold', pad=20)
    ax.set_xlabel("Country", fontsize=13, fontweight='bold')
    ax.set_ylabel("Sector", fontsize=13, fontweight='bold')
    ax.set_xticklabels(m.columns, rotation=45, ha='right')
    ax.set_yticklabels(m.index, rotation=0)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=300, bbox_inches='tight')
    plt.close()
    m.to_csv(os.path.join(FIG_DIR, "sector_country_heatmap_data.csv"))
    print(f"✓ Saved: {fname}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="LI_plus", choices=["LI_plus","LI_raw"])
    ap.add_argument("--top_n", type=int, default=10)
    args = ap.parse_args()

    df, metric = load_rank(args.metric)
    
    # Filter to 1997-2021 for consistency
    df = df[(df['year'] >= 1997) & (df['year'] <= 2021)].copy()
    
    countries = top_countries_overall(df, metric, args.top_n)

    print(f"\n{'='*70}")
    print(f" Generating Section 2.3 Figures (1997-2021)")
    print(f"{'='*70}\n")

    # Exports used in the paper
    plot_timeseries(df, metric, countries, f"leaders_timeseries_{metric}.png")
    plot_heatmap_country_year(df, metric, countries, f"heatmap_country_year_{metric}.png")
    plot_yearly_winners(df, metric, f"yearly_winner_{metric}.png")
    plot_sector_heatmap(df, metric, countries, f"heatmap_sector_{metric}.png")

    # Write a compact "who's leading" table
    summary = (
        df.groupby("country")[metric]
        .agg(['mean','std','count'])
        .sort_values("mean", ascending=False)
        .head(args.top_n)
        .reset_index()
    )
    summary.to_csv(os.path.join(FIG_DIR, f"leaders_summary_{metric}.csv"), index=False)
    
    print(f"\n{'='*70}")
    print(f"✓ All figures and tables saved to: {FIG_DIR}")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()