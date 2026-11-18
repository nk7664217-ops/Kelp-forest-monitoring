# Comprehensive Project Report
## Kelp Forest Extent Monitoring for Marine Conservation

**Project Title**: Kelp Forest Extent Monitoring for Marine Conservation  
**Domain**: Computer Vision, Satellite Remote Sensing & Marine Conservation Biology  
**Architectures**: Lightweight Convolutional U-Net with Skip Connections  
**Frameworks**: PyTorch, Streamlit, GeoPandas, Rasterio, OpenCV, NumPy, Matplotlib, Pandas  
**Target Hardware**: Standard Laptop CPU (16 GB RAM, AMD Integrated Graphics)  

---

## 1. Executive Summary

Giant kelp (*Macrocystis pyrifera*) forests are critical marine biogenic structures that provide primary productivity, essential nursery habitat, and blue carbon sequestration along coastal ecosystems. In recent decades, marine heatwaves, sea urchin barrens caused by trophic cascades, and coastal degradation have triggered severe kelp die-offs along the Pacific Coast.

This project delivers a complete, end-to-end, CPU-efficient deep learning application to segment and monitor kelp forest canopy extent from satellite imagery. To address real-world challenges in citizen-science remote sensing, we designed, trained, and benchmarked two distinct models:
1. **Original Model**: Trained on raw volunteer annotations ($T \ge 1$), which contain noisy single-user markings, cloud outlines, and breaking surf artifacts.
2. **Consensus-Driven Model ($T \ge 4$)**: Trained on high-confidence consensus polygons extracted from `TRB_FloatingForests.gpkg`, with 23 severely compromised scenes systematically audited and excluded.

### Key Breakthrough:
Transitioning from noisy labels ($T \ge 1$) to consensus annotations ($T \ge 4$) yielded dramatic empirical gains on strictly held-out test scenes:
- **Dice Similarity Coefficient**: Increased from **0.2456** to **0.4522** (**+84% relative gain**).
- **Intersection-over-Union (IoU)**: Doubled from **0.1616** to **0.3227** (**+100% gain**).
- **Precision (Kelp Correctness)**: More than doubled from **0.2274** to **0.4887** (**+115% gain**).
- **False Positive Rate (FPR)**: Plummeted from **0.1467** to **0.0144** (**10× reduction in false alarms**).
- **Aggregate Extent Over-prediction**: Dropped from **835.2%** to **58.6%**.

The final application features an interactive **Streamlit dashboard** supporting dual-model side-by-side inspection, calibrated surface area calculations ($900\text{ m}^2$ nominal vs. $1,984\text{ m}^2$ resampled grid), diagnostic error overlays, and historical multi-year canopy trajectory analysis.

---

## 2. Marine Conservation Context & Ecological Motivation

Giant kelp is among the fastest-growing photosynthetic autotrophs on Earth, growing up to 30 cm per day under optimal conditions of cold, nutrient-rich upwelling. Anchoring to rocky substrates via holdfasts, it creates three-dimensional underwater forest canopies sheltering over 800 marine species, including the endangered southern sea otter (*Enhydra lutris nereis*), red abalone, and rockfish species.

### Threats to Kelp Ecosystems:
- **Marine Heatwaves (MHWs)**: Anomalous warm-water events (e.g., the 2014–2016 Pacific "Warm Blob") depress the thermocline, cutting off cold, nitrate-rich upwelling and inducing physiological starvation and canopy sloughing.
- **Trophic Cascades & Urchin Barrens**: The loss of apex predators (sea otters and sunflower sea stars afflicted by sea star wasting syndrome) has allowed purple sea urchins (*Strongylocentrotus purpuratus*) to explode exponentially, overgrazing lush kelp forests into barren rock fields.
- **Runoff & Sedimentation**: Agricultural and urban discharge introduces suspended sediment, reducing light penetration required by microscopic juvenile gametophytes.

Traditional boat surveys and scuba diver transects are expensive, hazardous, and cover only a fraction of coastline. Automated satellite remote sensing provides repeated, cost-effective monitoring across hundreds of kilometers of coast.

---

## 3. Dataset Audit, Annotation Consensus & Quality Filtering

### 3.1 Data Origin
The dataset was obtained from the **Zooniverse Floating Forests** project (Byrnes et al., 2016), containing Landsat 5, 7, and 8 imagery tiles covering the Central California coast (Latitude: ~36.41° N to 36.51° N, Longitude: ~-121.96° W to -121.82° W) across Monterey Bay, Carmel Bay, and Point Lobos.

### 3.2 Uncurated Annotations vs. Consensus Ground Truth
- **Original Masks ($T \ge 1$)**: Produced by rasterizing any polygon drawn by 1 or more volunteers. This included accidental single-click marks, whole-tile cloud outlines (e.g., scene `AKP00024fs` with 99.8% mask coverage), and turbid water plumes. Mean kelp coverage was an artificially inflated **8.06%**.
- **Consensus Masks ($T \ge 4$)**: Extracted directly from `data/TRB_FloatingForests.gpkg`, requiring at least 4 independent citizen-science volunteers to confirm each kelp polygon. Mean kelp coverage dropped to a realistic **1.51%** (train), **1.52%** (val), and **1.66%** (test), accurately tracing genuine coastal kelp fronds.

### 3.3 Systematic Dataset Exclusion Criteria
Rather than silently dropping images, all exclusions were codified and saved in `outputs/dataset_exclusions.json`:
1. **Severe Cloud Overcast**: 1 scene (`AKP00024fs`) with mean RGB brightness > 180 (opaque marine fog completely obscuring the sea surface).
2. **Near-Zero Contrast / Sensor Saturation**: 6 scenes (`AKP0000570`, `AKP000058m`, `AKP00005d6`, `AKP00005f7`, `AKP00005sd`, `AKP00005t6`) with standard deviation < 5.0 (corrupted imagery).
3. **No Consensus Markings ($T \ge 4$)**: 16 scenes where zero polygons met the consensus threshold.

**Final Usable Dataset**: **77 clean scenes** (52 Train / 12 Validation / 13 Held-Out Test). Zero scene leakage exists across splits. The 13 test scenes correspond identically to the uncorrupted subset of the original test set.

---

## 4. Spatial Resolution & Area Calibration Analysis

A frequent pitfall in remote sensing applications is naive surface area multiplication. We conducted a rigorous geometric audit:

| Dimension / Property | Raw Landsat Tile | Model Input Resampled Grid |
| :--- | :---: | :---: |
| **Pixel Dimensions** | $532 \times 484$ pixels | $256 \times 256$ pixels |
| **Geographic Coverage** | $\approx 11,931\text{ m} \times 10,896\text{ m}$ | $\approx 11,931\text{ m} \times 10,896\text{ m}$ |
| **Pixel Resolution** | $\approx 22.4\text{ m} \times 22.5\text{ m}$ | $\approx 46.6\text{ m} \times 42.6\text{ m}$ |
| **Physical Area per Pixel** | $\approx 505\text{ m}^2/\text{pixel}$ | $\mathbf{\approx 1,984\text{ m}^2/\text{pixel}}$ |
| **Nominal Landsat Standard** | $30\text{ m} \times 30\text{ m} = 900\text{ m}^2/\text{pixel}$ | $30\text{ m} \times 30\text{ m} = 900\text{ m}^2/\text{pixel}$ |

### Resampling Findings:
1. Resizing from $532 \times 484$ to $256 \times 256$ downsamples the image while introducing $\sim 10\%$ aspect-ratio distortion.
2. Directly applying nominal Landsat $900\text{ m}^2/\text{pixel}$ to $256 \times 256$ pixels **underestimates true surface area by a factor of $2.20\times$**.
3. The dashboard and analysis report both **Nominal Landsat Extent ($900\text{ m}^2$)** and **Resampled Grid Extent ($1,984\text{ m}^2$)** as geometric approximations, emphasizing that these are uncalibrated area estimates rather than in-situ ecological biomass measurements.

---

## 5. Model Architecture & Training Formulation

### 5.1 Lightweight U-Net Architecture
Designed for low-resource CPU inference (~480,000 parameters):
- **Encoder**: 3 contracting blocks with 16, 32, and 64 channels. Each block contains two $3\times3$ convolutions with Batch Normalization and ReLU, followed by $2\times2$ Max Pooling.
- **Bottleneck**: Double convolution with 128 channels.
- **Decoder**: 3 expanding blocks using $2\times2$ transposed convolutions with stride 2, skip connections concatenating corresponding encoder feature maps, and double convolutions.
- **Final Layer**: $1\times1$ convolution producing single-channel logits.

### 5.2 Combined Loss Function
To combat extreme foreground-background class imbalance (kelp occupies ~1.5% of pixels):
$$\mathcal{L}_{\text{total}} = 0.4 \cdot \mathcal{L}_{\text{BCEWithLogits}} + 0.6 \cdot \mathcal{L}_{\text{Dice}}$$
where positive class weighting is set to $2.0$.

### 5.3 Training Execution
- Optimizer: AdamW ($lr = 0.001$, weight decay $= 10^{-4}$).
- Scheduler: CosineAnnealingLR over 18 epochs on CPU.
- Checkpointing: Best model weights saved strictly when Validation Dice reached peak performance.
  - Original Model Peak Val Dice: **0.4475**
  - Consensus Model Peak Val Dice: **0.5879**

---

## 6. Validation-Tuned Decision Thresholds

Evaluating sigmoid output probabilities across validation scenes revealed distinct optimal decision thresholds:
- **Original Model**: Optimal threshold = **0.27** (reflecting a lower probability distribution caused by noisy background markings).
- **Consensus Model**: Optimal threshold = **0.37** (Validation Dice: **0.5510**), demonstrating that cleaner labels sharpen model confidence around true kelp fronds.
- **Scientific Protocol**: Decision thresholds were determined **strictly on the validation split**; the held-out test split was kept untouched until final benchmarking.

---

## 7. Comparative Scientific Benchmarks

Both models were evaluated on the **13 strictly held-out test scenes** against high-confidence consensus annotations ($T \ge 4$):

| Evaluation Metric | Original Model ($T=0.27$) | Consensus Model ($T=0.37$) | Absolute Change | Relative Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Dice Similarity (F1)** | 0.2456 | **0.4522** | **+0.2066** | **+84.1%** |
| **Mean IoU (Jaccard Index)** | 0.1616 | **0.3227** | **+0.1611** | **+99.7%** |
| **Mean Precision** | 0.2274 | **0.4887** | **+0.2612** | **+114.9%** |
| **Mean Recall** | 0.5274 | **0.6784** | **+0.1510** | **+28.6%** |
| **False Positive Rate (FPR)** | 0.146686 | **0.014391** | **-0.132295** | **10.2× reduction** |
| **False Negative Rate (FNR)** | 0.472614 | **0.321602** | **-0.151012** | **-31.9%** |
| **Mean Abs Extent Error (px/tile)** | 9,547.6 px | **999.2 px** | **-8,548.5 px** | **8.5× lower** |
| **Aggregate Extent Error (%)** | +835.17% (Extreme Over) | **+58.64%** | **-776.53%** | **Massive Improvement** |

### Benchmark Analysis:
1. **False Alarm Suppression**: The original model classified 14.7% of all background pixels as kelp because it learned to mimic noisy volunteer marks. The consensus model reduced the background false alarm rate to just 1.4%.
2. **Spatial Alignment**: The consensus model's IoU doubled (0.3227 vs 0.1616), proving that higher-quality annotations directly enable the network to learn genuine kelp morphology rather than coastal wave noise.
3. **Macro-Scale Conservation Utility**: For regional biomass estimation, the original model was unusable (+835% overprediction), whereas the consensus model brings extent error down to +58.6%.

---

## 8. Diagnostic Case Studies: Successes and Failure Modes

Generated in `outputs/prediction_analysis_cases.png` and `outputs/model_comparison_predictions.png`:
1. **High Success (Dense Coastal Beds)**:
   - *Example*: Sheltered kelp beds in Point Lobos and Carmel Bay (`AKP000050q`).
   - *Outcome*: Dice score reached **0.7416**, IoU **0.5893**, and Precision **81.1%**. The model accurately traced continuous ribbon beds hugging the coastline.
2. **Moderate Performance (Sparse Offshore Patches)**:
   - *Example*: Fragmented reef patches in `AKP000053z`.
   - *Outcome*: High precision (96.1%), but lower recall (22.0%). Small isolated patches (1–2 Landsat pixels wide) suffer from mixed-pixel attenuation.
3. **Known Limitation (Nearshore White Surf)**:
   - Without the multispectral Near-Infrared (NIR) band, breaking wave foam exhibits elevated brightness in RGB channels, occasionally triggering minor false positives along shallow reefs.

---

## 9. Interactive Streamlit Application Features

The dashboard (`dashboard/app.py`) provides:
1. **Interactive AI Kelp Detector**:
   - Upload custom coastal satellite images or select from pre-loaded California test scenes.
   - Live U-Net inference with interactive confidence threshold slider.
   - Side-by-side display: Original RGB, Ground Truth Mask, AI Binary Mask, Emerald Canopy Overlay.
   - Pixel Error Diagnostic Map: Color-coded True Positives (Green), False Alarms (Red), and Missed Kelp (Blue).
2. **Model Comparison Hub**:
   - Compare Original Model ($T \ge 1$) vs Consensus Model ($T \ge 4$) side-by-side.
   - Comprehensive comparative KPI cards and benchmark tables.
   - Visual comparison grids of mask cleaning and model predictions.
3. **Scientific Evaluation & Baseline**:
   - Complete held-out test set metrics vs Classical Remote Sensing Baseline.
   - Training and validation convergence curves.
4. **Geography & Multi-Year Extent Tracking**:
   - California Central Coast interactive geography map.
   - Annual canopy extent trends (1999–2013) with regional trajectory charts.
5. **Scientific Documentation & Caveats**:
   - Complete technical notes on spectral bands, resampling calibrations, and marine conservation limits.

---

## 10. Conclusion

This project demonstrates the power of clean, consensus-driven annotations in remote sensing deep learning. By transitioning from noisy citizen-science marks to $T \ge 4$ consensus ground truth and eliminating corrupted scenes, we doubled spatial overlap (IoU 0.1616 $\to$ 0.3227), increased Dice by +84% (0.2456 $\to$ 0.4522), and reduced background false alarms by 10×. Packaged in a CPU-optimized Streamlit application with rigorous spatial calibration, this project provides a reliable foundation for automated satellite kelp forest monitoring.
