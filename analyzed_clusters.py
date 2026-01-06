import pandas as pd

# Load clustered data
df = pd.read_csv('clustered_sfpd_2018.csv')

# Group by cluster and category, then count
crime_counts = df.groupby(['Cluster', 'Category']).size().reset_index(name='Count')

# Get top 5 crimes per cluster
top_crimes = (
    crime_counts
    .sort_values(['Cluster', 'Count'], ascending=[True, False])
    .groupby('Cluster')
    .head(5)
)

# Display the result
print("🔍 Top 5 Crimes Per Cluster:\n")
print(top_crimes)
