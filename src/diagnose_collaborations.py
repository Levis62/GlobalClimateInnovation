import pandas as pd

print("Diagnosing patent collaboration structure...")
print("="*60)

# Load a sample of the data
df = pd.read_excel('data/patent_green_epo.xlsx', nrows=10000)

print(f"\n1. Sample size: {len(df)} rows")
print(f"   Unique patents: {df['appln_id'].nunique()}")
print(f"   Unique countries: {df['person_ctry_code'].nunique()}")

# Check for multi-applicant patents
patent_country_counts = df.groupby('appln_id')['person_ctry_code'].apply(
    lambda x: x.nunique()
)

multi_country = patent_country_counts[patent_country_counts > 1]

print(f"\n2. Multi-country patents:")
print(f"   Total patents analyzed: {len(patent_country_counts)}")
print(f"   Patents with multiple countries: {len(multi_country)}")
print(f"   Percentage: {len(multi_country)/len(patent_country_counts)*100:.2f}%")

if len(multi_country) > 0:
    print(f"\n3. Example multi-country patent:")
    example_id = multi_country.index[0]
    example = df[df['appln_id'] == example_id][['appln_id', 'person_name', 'person_ctry_code', 'sector']]
    print(example)
    
    print(f"\n4. Distribution of countries per patent:")
    print(patent_country_counts.value_counts().head(10))
else:
    print(f"\n3. Why no multi-country patents?")
    print(f"   Let's check if data is already aggregated...")
    
    # Show sample
    print(f"\n   Sample of data:")
    print(df[['appln_id', 'person_name', 'person_ctry_code', 'nb_applicants']].head(10))
    
    # Check nb_applicants
    if 'nb_applicants' in df.columns:
        print(f"\n   Patents with multiple applicants (nb_applicants > 1):")
        multi_app = df[df['nb_applicants'] > 1]
        print(f"   Count: {len(multi_app)}")
        
        if len(multi_app) > 0:
            print(f"\n   Sample multi-applicant patent:")
            sample_id = multi_app.iloc[0]['appln_id']
            sample = df[df['appln_id'] == sample_id][['appln_id', 'person_name', 'person_ctry_code', 'nb_applicants']]
            print(sample)

print("\n" + "="*60)
print("RECOMMENDATION:")
print("="*60)

if len(multi_country) == 0:
    print("""
Option 1: Load the FULL dataset (not just 10k rows)
  - Run the collaboration analysis on all 1M+ rows
  - Multi-country patents might be rare (~1-5%)
  
Option 2: Alternative approach for Section 2.6
  - Analyze technology transfer via patent citations
  - Or analyze sector-level collaboration patterns
  - Or use country-sector co-occurrence in innovation
  
Option 3: Focus on a different aspect
  - Leading companies in collaboration
  - Regional innovation clusters
  - North-South technology flows
""")
else:
    print("✓ Multi-country collaborations exist!")
    print("  Run the full analysis on all data")