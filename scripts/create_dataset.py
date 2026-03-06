import os
import rasterio
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

#======= paths ==============
IMAGE_DIR = "data/images"
RASTER_PATH = "data/worldcover_bbox_delhi_ncr_2021.tif"

#========== load raster ==========
raster = rasterio.open(RASTER_PATH)

image_names = os.listdir(IMAGE_DIR)

labels = []
images = []

#=========== ESA to simplified mapping ==============
mapping = {
    10: "Vegetation",
    20: "Vegetation",
    30: "Vegetation",
    40: "Cropland",
    50: "Built-up",
    60: "Others",
    80: "Water"
}

def dominant_class(patch):
    values = patch.flatten()
    values = values[values > 0]   # remove no-data values
    if len(values) == 0:
        return None
    return Counter(values).most_common(1)[0][0]


for img in image_names:

    name = img.replace(".png", "")
    lat, lon = map(float, name.split("_"))

    try:
        row, col = raster.index(lon, lat)

        size = 64  # 128x128 patch

        patch = raster.read(
            1,
            window=((row-size, row+size), (col-size, col+size))
        )

        if patch.shape != (128,128):
            continue

        lc = dominant_class(patch)

        if lc not in mapping:
            continue

        label = mapping[lc]

        images.append(img)
        labels.append(label)

    except:
        continue


#=============== create dataset dataframe =================
df = pd.DataFrame({
    "image": images,
    "label": labels
})

print("Total labeled images:", len(df))

#============= save dataset ==================
os.makedirs("dataset", exist_ok=True)

df.to_csv("dataset/landuse_dataset.csv", index=False)

print("Dataset saved to dataset/landuse_dataset.csv")

#============ train test split =================
train_df, test_df = train_test_split(
    df,
    test_size=0.4,
    random_state=42,
    stratify=df["label"]
)

train_df.to_csv("dataset/train.csv", index=False)
test_df.to_csv("dataset/test.csv", index=False)

print("Train size:", len(train_df))
print("Test size:", len(test_df))

#========== plot class distribution ================== 
plt.figure(figsize=(8,5))
sns.countplot(x="label", data=df)

plt.title("Land Use Class Distribution")
plt.xticks(rotation=30)

os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/class_distribution.png")

plt.show()