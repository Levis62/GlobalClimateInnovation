"""
Section 2.6: International Collaboration Networks Analysis
Pure CSV-based version - NO Neo4j required
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

class CollaborationNetworkAnalyzer:
    def __init__(self):
        """Initialize analyzer - NO Neo4j connection needed"""
        self.patent_data = None
        self.collaboration_network = None
        print("Initialized CSV-based collaboration analyzer (no Neo4j needed)")
        
    def load_patent_data(self, patent_file='data/patent_green_epo.xlsx'):
        """
        Load patent data from Excel file
        """
        print(f"Loading patent data from {patent_file}...")
        
        try:
            # Try reading Excel file
            df = pd.read_excel(patent_file, engine='openpyxl')
            print(f"✓ Loaded {len(df):,} patent records")
            
            print("\nAvailable columns:")
            for i, col in enumerate(df.columns, 1):
                print(f"  {i}. {col}")
            
            self.patent_data = df
            return df
            
        except FileNotFoundError:
            print(f"✗ File not found: {patent_file}")
            print("\nTrying aggregated parquet file...")
            
            try:
                df = pd.read_parquet('out/cst_agg.parquet')
                print(f"✓ Loaded aggregated data: {len(df):,} rows")
                print("\nColumns:", df.columns.tolist())
                self.patent_data = df
                return df
            except Exception as e:
                print(f"✗ Could not load parquet: {e}")
                return None
                
        except Exception as e:
            print(f"✗ Error loading Excel: {e}")
            return None
    
    def identify_collaborations(self, df, country_col='person_ctry_code', 
                                patent_id_col='appln_id', year_col='appln_filing_year',
                                sector_col='Y02_label'):
        """
        Identify co-patents: patents with applicants from multiple countries
        """
        print("\nIdentifying international collaborations...")
        print(f"Using columns: patent_id={patent_id_col}, country={country_col}")
        
        # Check if columns exist
        if patent_id_col not in df.columns:
            print(f"✗ Column '{patent_id_col}' not found. Available columns:")
            print(df.columns.tolist())
            return pd.DataFrame()
        
        if country_col not in df.columns:
            print(f"✗ Column '{country_col}' not found. Available columns:")
            print(df.columns.tolist())
            return pd.DataFrame()
        
        # Group by patent, get unique countries
        patent_countries = df.groupby(patent_id_col)[country_col].apply(
            lambda x: sorted(set(x.dropna()))
        ).reset_index()
        
        # Keep only patents with multiple countries (collaborations)
        patent_countries = patent_countries[
            patent_countries[country_col].apply(len) > 1
        ]
        
        print(f"✓ Found {len(patent_countries):,} international collaborations")
        
        if len(patent_countries) == 0:
            print("\n⚠ No multi-country patents found. This could mean:")
            print("  - Data is pre-aggregated by country")
            print("  - Patents don't have multiple applicants from different countries")
            print("  - Column names are incorrect")
            return pd.DataFrame()
        
        # Create collaboration pairs
        collab_pairs = []
        for _, row in patent_countries.iterrows():
            countries = row[country_col]
            patent_id = row[patent_id_col]
            
            # Create all pairs
            for i in range(len(countries)):
                for j in range(i+1, len(countries)):
                    collab_pairs.append({
                        'patent_id': patent_id,
                        'country1': countries[i],
                        'country2': countries[j]
                    })
        
        collab_df = pd.DataFrame(collab_pairs)
        
        # Add year if available
        if year_col in df.columns:
            year_map = df.groupby(patent_id_col)[year_col].first()
            collab_df['year'] = collab_df['patent_id'].map(year_map)
        
        # Add sector if available
        if sector_col in df.columns:
            sector_map = df.groupby(patent_id_col)[sector_col].first()
            collab_df['sector'] = collab_df['patent_id'].map(sector_map)
        
        return collab_df
    
    def aggregate_collaborations(self, collab_df):
        """
        Aggregate collaboration pairs with counts
        """
        if collab_df.empty:
            return pd.DataFrame(), None, None
        
        # Overall aggregation
        agg_df = collab_df.groupby(['country1', 'country2']).size().reset_index(name='count')
        
        # By year
        yearly_df = None
        if 'year' in collab_df.columns:
            yearly_df = collab_df.groupby(['country1', 'country2', 'year']).size().reset_index(name='count')
        
        # By sector
        sector_df = None
        if 'sector' in collab_df.columns:
            sector_df = collab_df.groupby(['country1', 'country2', 'sector']).size().reset_index(name='count')
        
        return agg_df, yearly_df, sector_df
    
    def build_collaboration_network(self, agg_df, min_weight=1):
        """
        Build NetworkX graph from aggregated collaboration data
        """
        if agg_df.empty:
            return nx.Graph()
        
        G = nx.Graph()
        agg_df = agg_df[agg_df['count'] >= min_weight]
        
        for _, row in agg_df.iterrows():
            G.add_edge(row['country1'], row['country2'], weight=row['count'])
        
        self.collaboration_network = G
        return G
    
    def calculate_network_metrics(self, G):
        """Calculate network metrics"""
        if G.number_of_nodes() == 0:
            return {}, pd.DataFrame()
        
        metrics = {
            'node_count': G.number_of_nodes(),
            'edge_count': G.number_of_edges(),
            'density': nx.density(G),
            'avg_clustering': nx.average_clustering(G, weight='weight') if G.number_of_edges() > 0 else 0,
        }
        
        degree_centrality = nx.degree_centrality(G)
        betweenness_centrality = nx.betweenness_centrality(G, weight='weight')
        weighted_degree = dict(G.degree(weight='weight'))
        
        node_metrics = pd.DataFrame({
            'country': list(degree_centrality.keys()),
            'degree_centrality': list(degree_centrality.values()),
            'betweenness_centrality': list(betweenness_centrality.values()),
            'weighted_degree': [weighted_degree[node] for node in degree_centrality.keys()]
        }).sort_values('weighted_degree', ascending=False)
        
        return metrics, node_metrics
    
    def detect_communities(self, G):
        """Detect collaboration clusters"""
        if G.number_of_nodes() == 0:
            return pd.DataFrame()
        
        try:
            from community import community_louvain
            communities = community_louvain.best_partition(G, weight='weight')
            
            return pd.DataFrame([
                {'country': node, 'community': comm}
                for node, comm in communities.items()
            ])
        except ImportError:
            print("⚠ python-louvain not installed. Skipping community detection.")
            return pd.DataFrame()
    
    def analyze_temporal_evolution(self, yearly_df):
        """Analyze network evolution over time"""
        if yearly_df is None or yearly_df.empty:
            return pd.DataFrame()
        
        yearly_metrics = []
        for year in sorted(yearly_df['year'].unique()):
            year_data = yearly_df[yearly_df['year'] == year]
            G_year = self.build_collaboration_network(year_data, min_weight=1)
            
            if G_year.number_of_nodes() > 0:
                metrics, _ = self.calculate_network_metrics(G_year)
                metrics['year'] = year
                yearly_metrics.append(metrics)
        
        return pd.DataFrame(yearly_metrics)
    
    def create_network_visualization(self, G, node_metrics, output_path='out/collaboration_network.html'):
        """Create interactive network visualization"""
        if G.number_of_nodes() == 0:
            return None
        
        print(f"Creating network visualization...")
        
        pos = nx.spring_layout(G, k=2, iterations=50, weight='weight', seed=42)
        
        edge_traces = []
        for edge in G.edges(data=True):
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            weight = edge[2]['weight']
            
            edge_trace = go.Scatter(
                x=[x0, x1, None], y=[y0, y1, None],
                mode='lines',
                line=dict(width=np.log1p(weight) * 0.5, color='#888'),
                hoverinfo='none', showlegend=False
            )
            edge_traces.append(edge_trace)
        
        node_x, node_y, node_text, node_size = [], [], [], []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            if not node_metrics.empty:
                metrics = node_metrics[node_metrics['country'] == node]
                if not metrics.empty:
                    m = metrics.iloc[0]
                    node_text.append(
                        f"<b>{node}</b><br>"
                        f"Collaborations: {int(m['weighted_degree'])}<br>"
                        f"Centrality: {m['degree_centrality']:.3f}"
                    )
                    node_size.append(np.log1p(m['weighted_degree']) * 10 + 10)
                else:
                    node_text.append(f"<b>{node}</b>")
                    node_size.append(15)
            else:
                node_text.append(f"<b>{node}</b>")
                node_size.append(15)
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            text=[n for n in G.nodes()],
            textposition="top center",
            textfont=dict(size=9),
            hovertext=node_text,
            hoverinfo='text',
            marker=dict(size=node_size, color='#1f77b4', line=dict(width=2, color='white'))
        )
        
        fig = go.Figure(
            data=edge_traces + [node_trace],
            layout=go.Layout(
                title='Global Climate Innovation Collaboration Network',
                showlegend=False, hovermode='closest',
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                height=800, plot_bgcolor='white'
            )
        )
        
        fig.write_html(output_path)
        print(f"✓ Saved: {output_path}")
        return fig
    
    def create_collaboration_matrix_heatmap(self, agg_df, top_n=20, output_path='out/collaboration_heatmap.png'):
        """Create heatmap of collaboration intensity"""
        if agg_df.empty:
            return
        
        print(f"Creating collaboration heatmap...")
        
        country_totals = pd.concat([
            agg_df.groupby('country1')['count'].sum(),
            agg_df.groupby('country2')['count'].sum()
        ]).groupby(level=0).sum().sort_values(ascending=False)
        
        top_countries = country_totals.head(top_n).index.tolist()
        matrix = pd.DataFrame(0, index=top_countries, columns=top_countries)
        
        for _, row in agg_df.iterrows():
            if row['country1'] in top_countries and row['country2'] in top_countries:
                matrix.loc[row['country1'], row['country2']] += row['count']
                matrix.loc[row['country2'], row['country1']] += row['count']
        
        plt.figure(figsize=(14, 12))
        sns.heatmap(matrix, annot=True, fmt='g', cmap='YlOrRd', 
                   cbar_kws={'label': 'Co-Patents'}, square=True)
        plt.title('International Climate Innovation Collaboration Matrix\n(Top 20 Countries)', 
                 fontsize=14, pad=20)
        plt.xlabel('Country', fontsize=12)
        plt.ylabel('Country', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
    
    def create_temporal_evolution_plot(self, temporal_df, output_path='out/network_evolution.png'):
        """Plot network evolution over time"""
        if temporal_df.empty:
            return
        
        print(f"Creating temporal evolution plot...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        axes[0, 0].plot(temporal_df['year'], temporal_df['node_count'], marker='o', linewidth=2)
        axes[0, 0].set_title('Collaborating Countries')
        axes[0, 0].set_xlabel('Year')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(temporal_df['year'], temporal_df['edge_count'], marker='o', 
                       linewidth=2, color='orange')
        axes[0, 1].set_title('Collaboration Partnerships')
        axes[0, 1].set_xlabel('Year')
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(temporal_df['year'], temporal_df['density'], marker='o', 
                       linewidth=2, color='green')
        axes[1, 0].set_title('Network Density')
        axes[1, 0].set_xlabel('Year')
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(temporal_df['year'], temporal_df['avg_clustering'], marker='o', 
                       linewidth=2, color='red')
        axes[1, 1].set_title('Clustering Coefficient')
        axes[1, 1].set_xlabel('Year')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Evolution of Climate Innovation Collaboration', fontsize=14, y=1.00)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
    
    def create_top_collaborators_chart(self, node_metrics, top_n=15, output_path='out/top_collaborators.png'):
        """Bar chart of top collaborators"""
        if node_metrics.empty:
            return
        
        print(f"Creating top collaborators chart...")
        
        top = node_metrics.head(top_n)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(range(len(top)), top['weighted_degree'])
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top['country'])
        ax.set_xlabel('Total Collaboration Strength')
        ax.set_title(f'Top {top_n} Countries by Climate Innovation Collaboration', fontsize=14)
        ax.invert_yaxis()
        
        colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(top)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        for i, (_, row) in enumerate(top.iterrows()):
            ax.text(row['weighted_degree'], i, f"  {int(row['weighted_degree'])}", 
                   va='center')
        
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()


def main():
    """Main execution"""
    print("="*70)
    print(" Section 2.6: International Collaboration Networks")
    print(" (CSV-based - no Neo4j required)")
    print("="*70)
    
    analyzer = CollaborationNetworkAnalyzer()
    
    # Load data
    print("\n[1/8] Loading patent data...")
    df = analyzer.load_patent_data('data/patent_green_epo.xlsx')
    
    if df is None or df.empty:
        print("\n✗ Could not load data. Please check file paths.")
        return
    
    # Identify collaborations
    print("\n[2/8] Identifying collaborations...")
    collab_df = analyzer.identify_collaborations(df)
    
    if collab_df.empty:
        print("\n✗ No collaborations found. Check column names or data structure.")
        return
    
    print(f"✓ Found {len(collab_df):,} collaboration pairs")
    collab_df.to_csv('out/collaboration_pairs.csv', index=False)
    
    # Aggregate
    print("\n[3/8] Aggregating...")
    agg_df, yearly_df, sector_df = analyzer.aggregate_collaborations(collab_df)
    print(f"✓ {len(agg_df)} unique country pairs")
    agg_df.to_csv('out/collaboration_aggregated.csv', index=False)
    
    if yearly_df is not None:
        yearly_df.to_csv('out/collaboration_by_year.csv', index=False)
    if sector_df is not None:
        sector_df.to_csv('out/collaboration_by_sector.csv', index=False)
    
    # Build network
    print("\n[4/8] Building network...")
    G = analyzer.build_collaboration_network(agg_df, min_weight=3)
    print(f"✓ {G.number_of_nodes()} countries, {G.number_of_edges()} partnerships")
    
    # Metrics
    print("\n[5/8] Calculating metrics...")
    metrics, node_metrics = analyzer.calculate_network_metrics(G)
    print(f"✓ Density: {metrics['density']:.4f}, Clustering: {metrics['avg_clustering']:.4f}")
    node_metrics.to_csv('out/collaboration_centrality.csv', index=False)
    print("\nTop 10 collaborators:")
    print(node_metrics.head(10)[['country', 'weighted_degree']])
    
    # Communities
    print("\n[6/8] Detecting communities...")
    communities = analyzer.detect_communities(G)
    if not communities.empty:
        communities.to_csv('out/collaboration_communities.csv', index=False)
        print(f"✓ Found {communities['community'].nunique()} clusters")
    
    # Temporal
    print("\n[7/8] Temporal analysis...")
    if yearly_df is not None:
        temporal_df = analyzer.analyze_temporal_evolution(yearly_df)
        if not temporal_df.empty:
            temporal_df.to_csv('out/network_evolution.csv', index=False)
            analyzer.create_temporal_evolution_plot(temporal_df)
    
    # Visualizations
    print("\n[8/8] Creating visualizations...")
    analyzer.create_network_visualization(G, node_metrics)
    analyzer.create_collaboration_matrix_heatmap(agg_df)
    analyzer.create_top_collaborators_chart(node_metrics)
    
    print("\n" + "="*70)
    print(" ✓ Section 2.6 complete! Check 'out/' folder")
    print("="*70)


if __name__ == "__main__":
    main()