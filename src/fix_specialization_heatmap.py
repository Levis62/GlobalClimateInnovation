"""
Fix specialization heatmap - separate multi-sector patents
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading patent data...")
df = pd.read_excel('data/patent_green_epo.xlsx', engine='openpyxl')

print(f"Loaded {len(df):,} patents")

# Expand multi-sector patents
print("\nExpanding multi-sector patents...")
expanded_rows = []

for _, row in df.iterrows():
    sectors = str(row['sector']).split(',')
    
    # Create a row for each sector this patent belongs to
    for sector in sectors:
        sector = sector.strip()
        if sector and sector != 'nan':
            new_row = row.copy()
            new_row['sector'] = sector
            expanded_rows.append(new_row)

df_expanded = pd.DataFrame(expanded_rows)

print(f"Expanded to {len(df_expanded):,} patent-sector records")
print(f"Unique sectors: {df_expanded['sector'].nunique()}")

# Create country-sector matrix
print("\nCreating country-sector matrix...")
matrix = pd.crosstab(df_expanded['person_ctry_code'], df_expanded['sector'])

# Calculate percentages
matrix_pct = matrix.div(matrix.sum(axis=1), axis=0) * 100

# Get top 25 countries
top_countries = matrix.sum(axis=1).nlargest(25).index

# Get top sectors (most common)
top_sectors = matrix.sum(axis=0).nlargest(15).index

# Filter matrix
matrix_plot = matrix_pct.loc[top_countries, top_sectors]

# Create heatmap
print("\nCreating heatmap...")
plt.figure(figsize=(16, 10))
sns.heatmap(matrix_plot, cmap='YlOrRd', annot=False, 
           cbar_kws={'label': '% of Country\'s Climate Patents'},
           vmin=0, vmax=50, linewidths=0.5, linecolor='white')

plt.title('Climate Innovation Specialization by Country\n(% of patents in each sector - multi-sector patents counted separately)', 
         fontsize=14, pad=20)
plt.xlabel('Sector', fontsize=12)
plt.ylabel('Country', fontsize=12)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(fontsize=10)
plt.tight_layout()
plt.savefig('out/specialization_heatmap_fixed.png', dpi=300, bbox_inches='tight')
print("✓ Saved: out/specialization_heatmap_fixed.png")
plt.close()

# Also save the matrix for reference
matrix.to_csv('out/country_sector_matrix_expanded.csv')
matrix_pct.to_csv('out/country_sector_specialization_expanded.csv')

print("\n" + "="*60)
print("Summary:")
print(f"  Original patents: {len(df):,}")
print(f"  Expanded patent-sector records: {len(df_expanded):,}")
print(f"  Countries: {len(matrix)}")
print(f"  Sectors: {len(matrix.columns)}")
print(f"  Top sectors shown: {list(top_sectors)}")
print("="*60)