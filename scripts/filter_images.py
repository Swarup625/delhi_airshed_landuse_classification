import geopandas as gpd
import os
from shapely.geometry import Point

region = gpd.read_file("data/delhi_airshed.geojson")

region = region.to_crs(epsg=4326)

image_dir = "data/images"

images = os.listdir(image_dir)

before = len(images)

points = []
names = []

for img in images:

    name = img.replace(".png", "")
    lat, lon = map(float, name.split("_"))

    point = Point(lon, lat)

    points.append(point)
    names.append(img)

points_gdf = gpd.GeoDataFrame({"image": names}, geometry=points, crs="EPSG:4326")

inside = gpd.sjoin(points_gdf, region, predicate="within")

after = len(inside)

print("Images before filtering:", before)
print("Images after filtering:", after)