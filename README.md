# Divar Real Estate Price Predictor

An end-to-end tabular deep learning pipeline in PyTorch to predict residential property sale prices across nearly 1,000 Iranian cities using Divar listings, evaluated by **RMSLE**.

## Problem & Constraints
Real-world Iranian real estate listings present two major challenges:
1. **Temporal Distribution Shift:** Training data is sourced from historical 1403 (2024) Divar listings on Hugging Face, while the test set consists of late-2026 listings affected by significant inflation.
2. **Unseen Locations:** ~24% of test listings come from smaller cities not present in the training set, alongside a heavy share of `plot-old` and `house-villa-sell` listings with high size variance.

Per project constraints, the solution uses **only** a custom-trained neural network—strictly prohibiting tree ensembles (XGBoost, LightGBM, CatBoost, Random Forest), normalization layers (`BatchNorm`, `LayerNorm`), convolutions, attention mechanisms, and pretrained embeddings.

## Methodology
* **Target Formulation:** Predicts $\log(\text{price per m}^2)$ instead of total price to stabilize variance across properties ranging from $15\text{ m}^2$ apartments to $50{,}000\text{ m}^2$ plots.
* **Feature Engineering:**
  * Parsed Persian numerals, room counts, building age, and size ratios (`building_size / land_size`), plus binary missingness indicators.
  * **Out-of-Fold Smoothed Target Encoding** on `city_slug`, `neighborhood_slug`, and property-type interactions (`city × cat3`, `neighborhood × cat3`).
  * **Spatial Features:** Multi-resolution lat/lon grids (`~10km` fine and `~50km` coarse) crossed with property type, plus log-distances to 6 major Iranian urban hubs (Tehran, Mashhad, Isfahan, Shiraz, Tabriz, Rasht).
  * **Unseen-City Robustness:** Category-specific small-city fallbacks, hierarchical location fallbacks (`city → geo_fine → geo_coarse`), and 25% simulated unseen-city masking during training so the network learns to rely on spatial features.
* **Model Architecture (`ResPriceMLP`):**
  * Pure fully-connected Residual MLP (`hidden_dim=512`) with skip connections, `SiLU` activations, and `Dropout(0.15)`—no normalization layers.
  * Trained with **category-reweighted MSE loss** (matching the test set's `cat3_slug` distribution), `AdamW`, and `CosineAnnealingLR`.
* **Ensembling & Calibration:**
  * **5-Fold Cross-Validation** prediction averaging in log-space, followed by inflation multiplier calibration to reconstruct final Toman prices.

## Results
| Iteration | Key Changes | Val RMSLE |
| :--- | :--- | :---: |
| Baseline MLP | Basic cleaning + `city`/`neighborhood` TE | `1.0106` |
| + Target & Cleaning | Price-per-sqm target + outlier filtering | `0.7833` |
| + Spatial & ResMLP | Multi-res geo grids, hub distances, ResBlock + CosineAnnealing | `0.6417` |
| Final 5-Fold Model | Hierarchical unseen-city fallback + 25% masking + 5-fold averaging | `~0.64–0.66` |

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt

2. **Prepare input data:**
   Place `test.csv` in the project root directory. The training dataset (`divaroffical/real_estate_ads`, `residential-sell` split) is downloaded automatically via Hugging Face `datasets`.

3. **Run the pipeline:**
   Open `divar_price_predictor.ipynb` and run all cells top-to-bottom (GPU recommended). The notebook trains all 5 folds, logs out-of-fold validation diagnostics by property type, and outputs `submission.csv`.

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
