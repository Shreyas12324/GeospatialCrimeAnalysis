import pandas as pd
import folium
from folium.plugins import MarkerCluster, HeatMap

# Load clustered data
df = pd.read_csv('clustered_sfpd_2018.csv')

# Create base map
map_center = [df['Y'].mean(), df['X'].mean()]
crime_map = folium.Map(location=map_center, zoom_start=12, tiles='cartodbpositron')  # or 'OpenStreetMap'

# Create MarkerCluster
marker_cluster = MarkerCluster().add_to(crime_map)

# Define color palette
colors = ['red', 'blue']

# Add crime points with tooltips using Marker
for _, row in df.iterrows():
    folium.Marker(
        location=(row['Y'], row['X']),
        tooltip=f"Category: {row['Category']}, Address: {row['Address']}",
        icon=folium.Icon(color=colors[row['Cluster'] % len(colors)])
    ).add_to(marker_cluster)

# Add heatmap layer for crime density
heat_data = df[['Y', 'X']].values  # Using only 'Y' and 'X' for heatmap
HeatMap(heat_data, radius=15, blur=20).add_to(crime_map)

# Save HTML with both Markers and Heatmap
crime_map.save('clustered_crime_map_with_tooltips_and_heatmap.html')

print("✅ Map with markers, tooltips, and heatmap saved as 'clustered_crime_map_with_tooltips_and_heatmap.html'")
