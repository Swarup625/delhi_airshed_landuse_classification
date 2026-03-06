import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import box
import numpy as np

ncr = gpd.read_file("data/delhi_airshed.geojson")


ncr = ncr.to_crs(epsg=32644)

xmin, ymin, xmax, ymax = ncr.total_bounds

grid_size = 60000 

cols = np.arange(xmin, xmax, grid_size)
rows = np.arange(ymin, ymax, grid_size)

polygons = []

for x in cols:
    for y in rows:
        polygons.append(box(x, y, x + grid_size, y + grid_size))

grid = gpd.GeoDataFrame({"geometry": polygons}, crs=ncr.crs)

fig, ax = plt.subplots(figsize=(8,8))

ncr.plot(ax=ax, edgecolor="black", facecolor="none")
grid.boundary.plot(ax=ax, color="red", linewidth=0.7)

plt.title("Delhi NCR with 60×60 km Grid")
plt.savefig("outputs/grid_map.png")

plt.show()