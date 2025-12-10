"""
Section 2.6: Regional Innovation Clusters and Technology Specialization
Analyzes geographic patterns and sectoral specialization in climate innovation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import os
import warnings

warnings.filterwarnings("ignore")


class RegionalClusterAnalyzer:
    def __init__(self):
        """Initialize analyzer"""
        self.patent_data = None
        self.patent_data_expanded = None
        print("Initialized Regional Cluster Analyzer")

    def load_patent_data(self, patent_file="data/patent_green_epo.csv"):
        """
        Load patent data.

        Works for BOTH .csv and .xlsx, but defaults to the CSV you have now.
        """
        print(f"Loading patent data from {patent_file}...")

        try:
            ext = os.path.splitext(patent_file)[1].lower()

            if ext == ".csv":
                # CSV version (what you're using now)
                df = pd.read_csv(
                    patent_file,
                    low_memory=False,
                )
            elif ext in [".xlsx", ".xlsm", ".xltx", ".xltm"]:
                # Fallback: Excel if you ever need it again
                df = pd.read_excel(patent_file, engine="openpyxl")
            else:
                raise ValueError(
                    f"Unsupported file extension '{ext}'. Use .csv or .xlsx."
                )

            print(f"✓ Loaded {len(df):,} patents")
            self.patent_data = df
            return df
        except Exception as e:
            print(f"✗ Error loading patent data: {e}")
            return None

    def clean_data(self, df):
        """
        Clean data to remove missing/invalid country codes and sectors
        Assumes columns:
          - person_ctry_code : 2-letter country code
          - sector           : sector string (or comma-separated)
        """
        print("\nCleaning data...")
        original_size = len(df)

        # Remove rows with missing country codes
        df = df[df["person_ctry_code"].notna()]
        df = df[df["person_ctry_code"] != ""]

        # Remove rows with missing sectors
        df = df[df["sector"].notna()]
        df = df[df["sector"] != ""]
        df = df[df["sector"] != "nan"]

        # Remove invalid country codes (like single spaces, special chars)
        df = df[df["person_ctry_code"].astype(str).str.len() >= 2]
        df = df[df["person_ctry_code"].astype(str).str.strip() != ""]

        cleaned_size = len(df)
        removed = original_size - cleaned_size

        print(f"✓ Removed {removed:,} rows with missing/invalid data")
        print(f"✓ Clean dataset: {cleaned_size:,} rows")

        return df

    def expand_multisector_patents(self, df):
        """
        OPTIMIZED: Expand patents that belong to multiple sectors.
        If a patent has 'A,B,C' in sector, it becomes 3 rows.
        """
        print("\nExpanding multi-sector patents...")
        print(f"Starting with {len(df):,} patents...")

        df_copy = df.copy()
        df_copy["sector"] = df_copy["sector"].astype(str).str.split(",")

        # Explode list into separate rows
        df_expanded = df_copy.explode("sector")

        # Clean up
        df_expanded["sector"] = df_expanded["sector"].astype(str).str.strip()
        df_expanded = df_expanded[df_expanded["sector"].notna()]
        df_expanded = df_expanded[df_expanded["sector"] != ""]
        df_expanded = df_expanded[df_expanded["sector"] != "nan"]
        df_expanded = df_expanded[df_expanded["person_ctry_code"].notna()]

        print(f"✓ Expanded to {len(df_expanded):,} patent-sector records")
        print(f"✓ Unique sectors: {df_expanded['sector'].nunique()}")

        self.patent_data_expanded = df_expanded
        return df_expanded

    def create_country_sector_matrix(self, df):
        """
        Create matrix: countries × sectors showing patent counts.
        Uses expanded data so multi-sector patents appear in each sector.
        """
        print("\nCreating country-sector innovation matrix...")

        # Clean data first
        df = self.clean_data(df)

        # Expand multi-sector patents
        df_expanded = self.expand_multisector_patents(df)

        # Aggregate by country and sector
        matrix = pd.crosstab(
            df_expanded["person_ctry_code"],
            df_expanded["sector"],
            margins=False,
        )

        # Remove rows/cols that are all zeros (shouldn't really happen)
        matrix = matrix.loc[(matrix.sum(axis=1) > 0), (matrix.sum(axis=0) > 0)]

        # Percent of each country's patents in each sector = specialization
        matrix_pct = matrix.div(matrix.sum(axis=1), axis=0) * 100

        print(f"✓ Matrix: {matrix.shape[0]} countries × {matrix.shape[1]} sectors")
        return matrix, matrix_pct

    def identify_specialization(self, matrix_pct, threshold=15):
        """
        Identify which countries specialize in which sectors.
        Specialization = sector share > threshold%.
        """
        print(f"\nIdentifying specializations (threshold: {threshold}%)...")

        specializations = []

        for country in matrix_pct.index:
            for sector in matrix_pct.columns:
                share = matrix_pct.loc[country, sector]
                if share > threshold:
                    specializations.append(
                        {
                            "country": country,
                            "sector": sector,
                            "specialization_index": share,
                        }
                    )

        spec_df = (
            pd.DataFrame(specializations)
            .sort_values("specialization_index", ascending=False)
            .reset_index(drop=True)
        )
        print(f"✓ Found {len(spec_df)} country-sector specializations")

        return spec_df

    def cluster_countries_by_innovation_profile(self, matrix):
        """
        Cluster countries based on their innovation profiles using hierarchical clustering.
        """
        print("\nClustering countries by innovation profile...")

        # Focus on top countries
        top_countries = matrix.sum(axis=1).nlargest(30).index
        matrix_top = matrix.loc[top_countries]

        # Normalize
        scaler = StandardScaler()
        matrix_scaled = scaler.fit_transform(matrix_top)

        # Hierarchical clustering
        linkage_matrix = linkage(matrix_scaled, method="ward")

        return linkage_matrix, matrix_top

    def perform_pca_analysis(self, matrix):
        """
        PCA to find main dimensions of climate innovation.
        """
        print("\nPerforming PCA analysis...")

        # Top countries
        top_countries = matrix.sum(axis=1).nlargest(40).index
        matrix_top = matrix.loc[top_countries]

        # Standardize
        scaler = StandardScaler()
        matrix_scaled = scaler.fit_transform(matrix_top)

        # PCA
        pca = PCA(n_components=2)
        pca_coords = pca.fit_transform(matrix_scaled)

        pca_df = pd.DataFrame(
            {
                "country": matrix_top.index,
                "PC1": pca_coords[:, 0],
                "PC2": pca_coords[:, 1],
            }
        )

        print(f"✓ PC1 explains {pca.explained_variance_ratio_[0] * 100:.1f}% variance")
        print(f"✓ PC2 explains {pca.explained_variance_ratio_[1] * 100:.1f}% variance")

        return pca_df, pca

    def analyze_regional_patterns(self, df):
        """
        Analyze patterns by geographic region.
        Uses expanded data if available.
        """
        print("\nAnalyzing regional patterns...")

        # Use expanded data if available
        if self.patent_data_expanded is not None:
            df = self.patent_data_expanded

        regions = {
            "North America": ["US", "CA", "MX"],
            "Europe": [
                "DE",
                "FR",
                "GB",
                "IT",
                "ES",
                "NL",
                "SE",
                "CH",
                "AT",
                "BE",
                "DK",
                "FI",
                "NO",
                "PL",
            ],
            "East Asia": ["JP", "KR", "CN", "TW"],
            "South Asia": ["IN", "PK", "BD"],
            "Latin America": ["BR", "AR", "CL", "CO"],
            "Middle East": ["SA", "AE", "IL", "TR"],
            "Oceania": ["AU", "NZ"],
        }

        def get_region(country):
            for region, countries in regions.items():
                if country in countries:
                    return region
            return "Other"

        df = df.copy()
        df["person_ctry_code"] = df["person_ctry_code"].astype(str).str.upper()
        df["region"] = df["person_ctry_code"].apply(get_region)

        region_sector = (
            df.groupby(["region", "sector"]).size().reset_index(name="count")
        )

        return region_sector, df

    def create_specialization_heatmap(
        self,
        matrix_pct,
        top_n=25,
        top_sectors=15,
        output_path="out/specialization_heatmap.png",
    ):
        """
        Heatmap showing country specialization by sector.
        Uses expanded data to pick top countries.
        """
        print("\nCreating specialization heatmap...")

        # Figure out top countries
        if self.patent_data_expanded is not None:
            top_countries = (
                self.patent_data_expanded.groupby("person_ctry_code")
                .size()
                .nlargest(top_n)
                .index
            )
        else:
            top_countries = (
                self.patent_data.groupby("person_ctry_code")
                .size()
                .nlargest(top_n)
                .index
            )

        top_countries = [
            c for c in top_countries if len(str(c)) == 2 and str(c).isalpha()
        ][:top_n]

        # Top sectors by total share
        top_sector_names = matrix_pct.sum(axis=0).nlargest(top_sectors).index
        top_sector_names = [
            s
            for s in top_sector_names
            if s and str(s) != "nan" and len(str(s)) > 0
        ][:top_sectors]

        matrix_plot = matrix_pct.loc[top_countries, top_sector_names]

        plt.figure(figsize=(16, 10))
        sns.heatmap(
            matrix_plot,
            cmap="YlOrRd",
            annot=False,
            cbar_kws={"label": "% of Country's Climate Patents"},
            vmin=0,
            vmax=50,
            linewidths=0.5,
            linecolor="white",
        )
        plt.title(
            "Climate Innovation Specialization by Country\n"
            "(% of patents in each sector - multi-sector patents counted separately)",
            fontsize=14,
            pad=20,
        )
        plt.xlabel("Sector", fontsize=12)
        plt.ylabel("Country", fontsize=12)
        plt.xticks(rotation=45, ha="right", fontsize=10)
        plt.yticks(fontsize=10)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"✓ Saved: {output_path}")
        plt.close()

    def create_dendrogram(
        self,
        linkage_matrix,
        countries,
        output_path="out/country_clusters_dendrogram.png",
    ):
        """
        Enhanced dendrogram with horizontal layout and colored country labels
        """
        print("\nCreating enhanced dendrogram...")

        n_clusters = 3
        clusters = fcluster(linkage_matrix, n_clusters, criterion="maxclust")

        cluster_colors = {1: "#2E7D32", 2: "#F57C00", 3: "#1976D2"}

        fig, ax = plt.subplots(figsize=(16, 10))

        dendro = dendrogram(
            linkage_matrix,
            labels=countries.tolist(),
            orientation="left",
            leaf_font_size=10,
            color_threshold=8.5,
            ax=ax,
        )

        country_to_cluster = dict(zip(countries, clusters))
        ylabels = ax.get_ymajorticklabels()

        for label in ylabels:
            country = label.get_text()
            if country in country_to_cluster:
                cluster_id = country_to_cluster[country]
                label.set_color(cluster_colors.get(cluster_id, "black"))
                label.set_fontweight("bold")

        ax.set_xlabel("Ward Linkage Distance", fontsize=14, fontweight="bold", labelpad=12)
        ax.set_ylabel("")
        ax.set_title(
            "Hierarchical Clustering of Countries by Climate Innovation Profile",
            fontsize=16,
            fontweight="bold",
            pad=20,
        )

        ax.grid(axis="x", alpha=0.25, linestyle="--", linewidth=0.7, color="gray")
        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(1.5)

        from matplotlib.patches import Patch

        legend_elements = [
            Patch(facecolor="#2E7D32", label="Cluster 1: Comprehensive Innovators"),
            Patch(facecolor="#F57C00", label="Cluster 2: European Specializers"),
            Patch(facecolor="#1976D2", label="Cluster 3: Emerging & Regional"),
        ]
        ax.legend(
            handles=legend_elements,
            loc="lower right",
            fontsize=11,
            framealpha=0.9,
            edgecolor="gray",
        )

        fig.text(
            0.99,
            0.01,
            "Note: Countries with similar sectoral patent distributions cluster together",
            ha="right",
            va="bottom",
            fontsize=9,
            style="italic",
            color="gray",
        )

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"✓ Saved: {output_path}")
        plt.close()

    def create_pca_scatter(self, pca_df, output_path="out/innovation_pca_scatter.html"):
        """
        Interactive PCA scatter plot
        """
        print("\nCreating PCA scatter plot...")

        fig = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            text="country",
            title="Climate Innovation Space: Principal Component Analysis",
            labels={
                "PC1": "First Principal Component",
                "PC2": "Second Principal Component",
            },
            height=700,
        )

        fig.update_traces(
            textposition="top center",
            marker=dict(
                size=12, color="#1f77b4", line=dict(width=2, color="white")
            ),
        )

        fig.update_layout(
            xaxis=dict(zeroline=True, zerolinewidth=2, zerolinecolor="lightgray"),
            yaxis=dict(zeroline=True, zerolinewidth=2, zerolinecolor="lightgray"),
            plot_bgcolor="white",
        )

        fig.write_html(output_path)
        print(f"✓ Saved: {output_path}")
        return fig

    def create_region_sector_sunburst(
        self, region_sector, output_path="out/region_sector_sunburst.html"
    ):
        """
        Sunburst chart showing regional innovation breakdown
        """
        print("\nCreating regional sunburst chart...")

        fig = px.sunburst(
            region_sector,
            path=["region", "sector"],
            values="count",
            title="Global Climate Innovation by Region and Sector",
            height=700,
        )

        fig.write_html(output_path)
        print(f"✓ Saved: {output_path}")
        return fig

    def create_top_specializations_chart(
        self, spec_df, top_n=20, output_path="out/top_specializations.png"
    ):
        """
        Bar chart of strongest country-sector specializations
        """
        print("\nCreating top specializations chart...")

        top_spec = spec_df.head(top_n).copy()
        top_spec["label"] = top_spec["country"] + " - " + top_spec["sector"]

        fig, ax = plt.subplots(figsize=(12, 10))

        bars = ax.barh(range(len(top_spec)), top_spec["specialization_index"])
        ax.set_yticks(range(len(top_spec)))
        ax.set_yticklabels(top_spec["label"])
        ax.set_xlabel("Specialization Index (%)", fontsize=12)
        ax.set_title(
            f"Top {top_n} Country-Sector Specializations in Climate Innovation",
            fontsize=14,
            pad=20,
        )
        ax.invert_yaxis()

        colors = plt.cm.Greens(np.linspace(0.4, 0.8, len(top_spec)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)

        for i, (_, row) in enumerate(top_spec.iterrows()):
            ax.text(
                row["specialization_index"],
                i,
                f"  {row['specialization_index']:.1f}%",
                va="center",
                fontsize=9,
            )

        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"✓ Saved: {output_path}")
        plt.close()

    def create_sector_dominance_chart(
        self, matrix, top_n=10, output_path="out/sector_dominance.png"
    ):
        """
        For each sector, show which countries dominate
        """
        print("\nCreating sector dominance chart...")

        sector_totals = matrix.sum(axis=0).sort_values(ascending=False)
        valid_sectors = [
            s
            for s in sector_totals.index
            if s and str(s) != "nan" and len(str(s)) > 0
        ]
        top_sectors = valid_sectors[:9]

        fig, axes = plt.subplots(3, 3, figsize=(16, 14))
        axes = axes.flatten()

        for idx, sector in enumerate(top_sectors):
            country_counts = matrix[sector].sort_values(ascending=False)

            valid_countries = {
                c: v
                for c, v in country_counts.items()
                if c and len(str(c)) == 2 and str(c).isalpha()
            }

            top_countries = pd.Series(valid_countries).nlargest(top_n)

            axes[idx].barh(range(len(top_countries)), top_countries.values)
            axes[idx].set_yticks(range(len(top_countries)))
            axes[idx].set_yticklabels(top_countries.index, fontsize=9)
            axes[idx].set_title(sector, fontsize=11, fontweight="bold")
            axes[idx].invert_yaxis()
            axes[idx].grid(axis="x", alpha=0.3)

        plt.suptitle(
            "Leading Countries by Climate Innovation Sector", fontsize=16, y=0.995
        )
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"✓ Saved: {output_path}")
        plt.close()


def main():
    """Main execution"""
    print("=" * 70)
    print(" Section 2.6: Regional Innovation Clusters & Specialization")
    print("=" * 70)

    analyzer = RegionalClusterAnalyzer()

    # 1) Load data (CSV version)
    print("\n[1/8] Loading patent data...")
    df = analyzer.load_patent_data("data/patent_green_epo.csv")

    if df is None:
        return

    # 2) Country-sector matrix
    print("\n[2/8] Building country-sector matrix...")
    matrix, matrix_pct = analyzer.create_country_sector_matrix(df)
    matrix.to_csv("out/country_sector_matrix.csv")
    matrix_pct.to_csv("out/country_sector_specialization.csv")

    # 3) Specializations
    print("\n[3/8] Identifying specializations...")
    spec_df = analyzer.identify_specialization(matrix_pct, threshold=15)
    spec_df.to_csv("out/specializations.csv", index=False)

    print("\nTop 10 Specializations:")
    print(spec_df.head(10))

    # 4) Clustering
    print("\n[4/8] Clustering countries...")
    linkage_matrix, matrix_top = analyzer.cluster_countries_by_innovation_profile(
        matrix
    )

    # 5) PCA
    print("\n[5/8] PCA analysis...")
    pca_df, pca = analyzer.perform_pca_analysis(matrix)
    pca_df.to_csv("out/pca_coordinates.csv", index=False)

    # 6) Regional patterns
    print("\n[6/8] Analyzing regional patterns...")
    region_sector, df_with_regions = analyzer.analyze_regional_patterns(df)
    region_sector.to_csv("out/region_sector_patterns.csv", index=False)

    # 7) Visualizations
    print("\n[7/8] Creating visualizations...")
    analyzer.create_specialization_heatmap(matrix_pct, top_n=25, top_sectors=15)
    analyzer.create_dendrogram(linkage_matrix, matrix_top.index)
    analyzer.create_pca_scatter(pca_df)
    analyzer.create_region_sector_sunburst(region_sector)
    analyzer.create_top_specializations_chart(spec_df, top_n=20)
    analyzer.create_sector_dominance_chart(matrix, top_n=10)

    # 8) Summary
    print("\n[8/8] Summary statistics...")
    print(f"\nTotal countries analyzed: {len(matrix)}")
    print(f"Total sectors: {len(matrix.columns)}")
    print(f"Country-sector specializations found: {len(spec_df)}")

    print("\n" + "=" * 70)
    print(" ✓ Section 2.6 complete! Check 'out/' folder")
    print("   Key outputs:")
    print("   - specialization_heatmap.png")
    print("   - country_clusters_dendrogram.png")
    print("   - innovation_pca_scatter.html")
    print("   - region_sector_sunburst.html")
    print("   - sector_dominance.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
