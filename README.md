# Multimodal Housing Price Prediction (Images + Tabular Data)

A multimodal machine learning pipeline that predicts housing sale prices by
fusing **CNN-extracted visual features** from house exterior photos with
**structured tabular data** (bedrooms, bathrooms, square footage, city).

## Overview

Traditional housing price models rely solely on tabular features. This
project demonstrates that a house's visual characteristics — condition,
curb appeal, architectural style — carry additional predictive signal that
tabular data alone can't capture. A pretrained CNN extracts a feature
vector from each house photo, which is concatenated with tabular features
and passed through a regression head to predict price.

## Dataset

[SoCal Houses — Prices and Images](https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal)
(Kaggle) — ~15,000 Southern California homes, each with:
- **Tabular data**: `image_id`, `street`, `citi`, `n_citi`, `bed`, `bath`, `sqft`, `price`
- **Image data**: one exterior photo per house (`<image_id>.jpg`)

## Methodology

| Step | Approach |
|---|---|
| Data cleaning | Dropped rows with missing fields or no matching image; removed bottom/top 1% of prices (outlier filtering) |
| Feature engineering | City frequency encoding, bed-to-bath ratio |
| Target transform | Log-transform (`log1p`) + standard scaling, to handle the right-skewed price distribution |
| Image feature extraction | Pretrained **ResNet18** (ImageNet weights), classifier head removed → 512-dim feature vector per image, backbone frozen |
| Fusion | Concatenation of 512-dim image features + tabular features → fully-connected regression head (BatchNorm + Dropout) |
| Loss function | Huber loss (robust to outlier houses, unlike MSE) |
| Training stability | Gradient clipping, weight decay, `ReduceLROnPlateau` learning-rate scheduler |
| Early stopping | Stops once validation RMSE plateaus (with a minimum-epochs floor to avoid stopping on early noise) |
| Evaluation | MAE and RMSE on a held-out test set |

## Results

| Metric | Validation (best epoch) | Test set |
|---|---|---|
| MAE | ~$195,000 | **$195,301.55** |
| RMSE | ~$277,000 | **$273,925.56** |

Validation and test metrics are closely aligned, indicating the model
generalizes well and is not overfitting.

### Key insight

The model systematically **under-predicts luxury homes** (~$1.5M+). This is
a well-documented consequence of training on a right-skewed price
distribution: expensive homes are rare relative to mid-range homes, so the
model has comparatively few examples to learn what distinguishes them, and
defaults toward safer, more common price ranges. Since RMSE squares errors,
this handful of large misses on rare high-value homes disproportionately
inflates RMSE relative to MAE.



## Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

1. Go to the [SoCal Houses — Prices and Images dataset](https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal) page on Kaggle.
2. Sign in (free account required), then click **Download** to get the dataset as a `.zip` file.
   Alternatively, if you have the [Kaggle API](https://www.kaggle.com/docs/api) set up:
   ```bash
   kaggle datasets download -d ted8080/house-prices-and-images-socal
   ```
3. Unzip it — you should get a CSV file (`socal2.csv`) and a folder of house images (`socal_pics/`).
4. Place both in your project directory (or note their paths for the next step).

### 3. Configure paths and run

Open `housing_price_multimodal.ipynb` and update these two lines near the top with the paths to your downloaded files:

```python
CSV_PATH = "socal2.csv"
IMG_DIR = "socal_pics"
```

Then run all cells from top to bottom.