# AI for Sustainability (SRIP 2026)

This project implements an AI pipeline to analyze land-use patterns in the Delhi NCR airshed using satellite imagery and land-cover data.

The goal is to build a machine learning system that classifies land-use categories such as built-up areas, cropland, vegetation, water, and others from Sentinel-2 satellite image patches.

=================================

### Dataset

The dataset contains:

- Sentinel-2 RGB image patches (128×128 pixels, 10m resolution)
- ESA WorldCover 2021 land-cover raster
- Delhi NCR airshed boundary shapefile

Each image filename contains its center coordinates in the format:
Example: 28.2056_76.8558.png

These coordinates are used to extract corresponding land-cover patches from the ESA WorldCover raster.

=================================

### Project Pipeline

The pipeline consists of the following steps:

# 1. Spatial Grid Generation

The Delhi NCR region shapefile is plotted and a 60×60 km uniform grid is overlaid using GeoPandas.

# 2. Image Filtering

Satellite images are filtered by checking whether their center coordinates lie inside the Delhi NCR airshed boundary.

# 3. Label Construction

For each satellite image:

1. The corresponding 128×128 land-cover patch is extracted from the ESA WorldCover raster.
2. The dominant class (mode) in the patch is computed.
3. ESA class codes are mapped to simplified land-use categories.

Simplified categories used:

| ESA Code |  Category  |
|----------|------------|
| 10,20,30 | Vegetation |
| 40       | Cropland   |  
| 50       | Built-up   |
| 60       | Others     |
| 80       | Water      |

# 4. Dataset Preparation

The dataset is split into:

. 60% training set
. 40% testing set

Class distribution is visualized to understand dataset imbalance.

# 5. Model Training

A Convolutional Neural Network (CNN) is trained to classify land-use types from satellite images.

Architecture:

. 3 convolution layers
. ReLU activation
. MaxPooling
. Fully connected classifier

Input size: 128×128 RGB

# 6. Evaluation

Model performance is evaluated using:

. Accuracy
. Weighted F1 Score
. Confusion Matrix

============================================

## Results

Final model performance:

Accuracy: **~83–84%**

F1 Score: **~0.81–0.85**

Most classification errors occur between:

- **Cropland**
- **Vegetation**

These classes have similar spectral characteristics in RGB satellite imagery.

### Grid Map
![Grid Map](outputs/grid_map.png)

### Class Distribution
![Class Distribution](outputs/class_distribution.png)

### Confusion Matrix
![Confusion Matrix](outputs/confusion_matrix.png)

======================================

### Visualizations

The project generates the following outputs:
outputs/
grid_map.png
class_distribution.png
confusion_matrix.png

These visualizations help interpret spatial coverage, dataset imbalance, and model performance.

========================================

### Project Structure
earth-observation-srip/

data/
images/
delhi_airshed.geojson
worldcover_bbox_delhi_ncr_2021.tif

dataset/
train.csv
test.csv
landuse_dataset.csv

scripts/
grid_plot.py
filter_images.py
create_dataset.py
train_model.py

outputs/
grid_map.png
class_distribution.png
confusion_matrix.png

models/
landuse_cnn.pth

README.md
requirements.txt
report.pdf


====================================

### Technologies Used

. Python
. PyTorch
. GeoPandas
. Rasterio
. NumPy
. Pandas
. Matplotlib
. Seaborn
. Scikit-learn

=========================================

### Conclusion

This project demonstrates a full pipeline combining geospatial data processing and deep learning for land-use classification using satellite imagery.

The results show that CNN models can effectively identify land-use patterns in the Delhi NCR airshed, although confusion between vegetation and cropland remains a challenge due to spectral similarity.

Future work could incorporate multispectral Sentinel-2 bands and deeper architectures such as ResNet to further improve classification performance.

============================================

### Author

Omm Swarup  
### BS in Data Science Applications – IIT Madras (Hybrid)              (2024 - 2029)
### B Tech in Electronics and Instrumentation Engineering NIT Rourkela (2025 - 2029)
