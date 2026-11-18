# Kelp Forest Extent Monitoring for Marine Conservation

An AI-driven computer vision and remote sensing project to detect, segment, and monitor coastal giant kelp (*Macrocystis pyrifera*) canopies from satellite imagery.

---

## 🌊 Marine Conservation Background

Giant kelp forests are among the most productive and biodiverse marine ecosystems on Earth, providing critical nursery habitat, food, and shelter for over 800 coastal species—including California sea otters, abalone, and rockfish. In recent years, kelp forests have suffered severe declines due to **marine heatwaves** (e.g., the Pacific "Warm Blob"), **trophic cascades** (explosions in purple sea urchin barrens following the loss of apex predators), and **coastal pollution**.

Manual boat-based surveys are labor-intensive, hazardous, and infrequent. Automated satellite monitoring enables marine biologists, conservation groups, and environmental managers to:
1. Track kelp forest canopy extent consistently across large coastal zones.
2. Identify rapid kelp loss events and prioritize restoration initiatives.
3. Quantify long-term recovery trends following marine protected area (MPA) designations.

---

## 🔬 Research Breakthrough: Annotation Quality & Consensus Ground Truth

In crowdsourced citizen-science data (Zooniverse Floating Forests), uncurated volunteer markings ($T \ge 1$) contain significant false positives from breaking surf, sun glint, and cloud outlines. 

To evaluate whether annotation curation improves AI segmentation:
1. **Original Model**: Trained on raw volunteer annotations ($T \ge 1$).
2. **Consensus Model ($T \ge 4$)**: Trained on high-confidence consensus polygons confirmed by $\ge 4$ independent volunteers, with 23 corrupted scenes (marine fog overcast, sensor saturation, and scenes lacking consensus) systematically documented and excluded.

### Verified Benchmark on 13 Strictly Held-Out Test Scenes:

| Metric | Original Model ($T=0.27$) | Consensus Model ($T=0.37$) | Performance Gain |
| :--- | :---: | :---: | :---: |
| **Dice Similarity (F1)** | 0.2456 | **0.4522** | **+84.1% relative gain** |
| **IoU (Jaccard Index)** | 0.1616 | **0.3227** | **2.0× spatial overlap** |
| **Precision (Kelp Correctness)** | 0.2274 | **0.4887** | **2.1× precision gain** |
| **Recall (Kelp Sensitivity)** | 0.5274 | **0.6784** | **+28.6% sensitivity** |
| **False Positive Rate (FPR)** | 0.146686 | **0.014391** | **10.2× reduction in false alarms** |
| **Mean Extent Discrepancy** | 9,547.6 px | **999.2 px** | **8.5× lower pixel error** |
| **Aggregate Coastline Extent Error** | +835.17% (Massive Over) | **+58.64%** | **Over-prediction eliminated** |

---

## 📁 Project Folder Structure

The project is organized in a clean, modular structure:

```text
Kelp-forest-Monitoring/
├── data/                    # Storage for raw and processed datasets
│   ├── images/              # 100 Landsat RGB satellite tiles (532x484 px)
│   ├── masks/               # 100 original binary kelp masks (T >= 1)
│   ├── masks_consensus/     # 77 high-confidence consensus masks (T >= 4)
│   ├── TRB_FloatingForests.gpkg  # Original GeoPackage vector annotations
│   ├── splits.json          # Original 70/15/15 train/val/test splits
│   └── splits_consensus.json# 52/12/13 leakage-free consensus splits
├── models/                  # Trained model checkpoints
│   ├── kelp_unet_consensus_best.pth # Recommended consensus model (Best Val Dice: 0.5879)
│   ├── kelp_unet_best.pth   # Original model checkpoint (Best Val Dice: 0.4475)
│   └── kelp_unet.pth        # Production weights
├── notebooks/               # Experimental scratchpad for data exploration
├── src/                     # Core modular Python source code
│   ├── model.py             # U-Net convolutional neural network architecture
│   ├── dataset.py           # PyTorch Dataset and data augmentation pipeline
│   ├── loss.py              # Combined BCEWithLogitsLoss + Soft Dice Loss
│   ├── baseline.py          # Classical remote sensing color-contrast baseline
│   ├── prepare_consensus_dataset.py # Vector-to-raster consensus extraction (T >= 4)
│   ├── train_consensus_model.py # Training pipeline for consensus U-Net
│   ├── train_model.py       # Training pipeline for original U-Net
│   ├── evaluate_consensus_comparison.py # Comparative benchmarking & metrics
│   ├── evaluate_model.py    # Baseline and original test evaluation
│   └── alignment_verifier.py# Satellite tile vs mask spatial alignment verification
├── dashboard/               # Interactive web application
│   └── app.py               # Multi-tab Streamlit dashboard with dual-model selector
├── outputs/                 # Evaluation figures, metrics, and temporal charts
│   ├── model_comparison_metrics.json # Scientific side-by-side benchmark metrics
│   ├── model_comparison_metrics.txt  # Human-readable comparison table
│   ├── model_comparison_predictions.png # Visual multi-scene prediction comparison
│   ├── mask_consensus_comparison.png # Comparison of T=1 vs T>=4 masks
│   ├── dataset_exclusions.json       # Documented criteria for excluded scenes
│   ├── training_curves_consensus.png # Consensus model training curves
│   ├── kelp_coastline_map.png        # Regional geographic distribution map
│   ├── kelp_extent_by_year.csv       # Annual kelp area from 1999 to 2013
│   └── kelp_extent_trend.png         # Published multi-year extent trend plot
├── PROJECT_REPORT.md        # Comprehensive scientific report
├── README.md                # Project documentation and user guide
└── requirements.txt         # Required Python dependencies
```

---

## 🛰️ Spatial Area Calibration Analysis

In standard remote sensing, Landsat is cited as $30\text{ m} \times 30\text{ m} = 900\text{ m}^2/\text{pixel}$. However, in this dataset:
- Raw Floating Forests tiles are $532 \times 484$ pixels across $\approx 11.93\text{ km} \times 10.90\text{ km}$ ($\approx 505\text{ m}^2/\text{pixel}$).
- Resampling down to $256 \times 256$ for model input means each pixel covers $\approx 46.6\text{ m} \times 42.6\text{ m} \approx \mathbf{1,984\text{ m}^2/\text{pixel}}$ (with $\sim 10\%$ aspect-ratio distortion).
- Applying naive $900\text{ m}^2$ to $256 \times 256$ pixels underestimates physical ground extent by $2.20\times$. 
- The Streamlit application presents both **Nominal Landsat Extent ($900\text{ m}^2$)** and **Resampled Grid Extent ($1,984\text{ m}^2$)** as geometric approximations, explicitly noting they are not in-situ ecological biomass measurements.

---

## 🚀 How to Run the Project

### 1. Set Up Environment
```bash
# Activate virtual environment
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Consensus Dataset Preparation & Quality Audit
```bash
python src/prepare_consensus_dataset.py
```
*Generates 77 clean consensus masks in `data/masks_consensus/` and logs exclusions to `outputs/dataset_exclusions.json`.*

### 3. Train the Models (CPU-Friendly, ~2 Minutes)
```bash
# Train Consensus Model (Recommended)
python src/train_consensus_model.py

# Or train Original Model
python src/train_model.py
```

### 4. Run the Comparative Scientific Evaluation
```bash
python src/evaluate_consensus_comparison.py
```
*Evaluates both models on strictly held-out test scenes, tunes decision thresholds on validation data, and exports `outputs/model_comparison_predictions.png` and `outputs/model_comparison_metrics.txt`.*

### 5. Launch the Interactive Streamlit Web Dashboard
```bash
streamlit run dashboard/app.py
```
Open `http://localhost:8501` in your browser.

---

## ⚠️ Scientific Limitations

1. **Surface Fronds Only**: Satellite imagery only captures the surface canopy of giant kelp. Subsurface kelp and understory species remain invisible from optical satellites.
2. **Marine Fog & Cloud Cover**: Central California coast frequently experiences marine stratus fog, obscuring optical satellite views.
3. **RGB vs Multispectral**: Without the raw Near-Infrared (NIR) band, breaking wave foam exhibits elevated brightness in RGB channels, occasionally triggering minor false alarms along shallow surf zones. Transitioning to Sentinel-2 (10m) with native RedEdge and NIR bands is recommended for operational management.
