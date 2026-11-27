# Oil Spill Detection from Sentinel-1 SAR Imagery

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-red)

An automated, two-stage machine-learning pipeline that detects oil spills in Sentinel-1 SAR (Synthetic Aperture Radar) imagery, estimates the affected area, and exports the result as GIS-ready shapefiles. It includes a Streamlit dashboard for exploring model performance, reviewing detections, and testing new scenes.

The pipeline was developed and validated on three Sentinel-1B scenes of the **Mauritius oil spill (August 2020)**.

![Final overlay](refined_visuals/<scene_name>_final_overlay.png)

## Table of Contents
- [Features](#features)
- [How It Works](#how-it-works)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Usage](#usage)
- [Training Details](#training-details)
- [Validation](#validation)
- [Troubleshooting](#troubleshooting)
- [Known Limitations](#known-limitations)
- [Future Work](#future-work)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Citation & Contact](#citation--contact)

---

## Features

- **Stage 1: pixel classifier.** Random Forest on 7 per-pixel SAR features, labelling each pixel as Oil, Water, or Land.
- **Stage 2: region verifier.** Candidate oil blobs are verified by a second Random Forest using region-mean features plus GLCM texture features.
- **Spatial post-processing.** A majority filter removes isolated oil pixels, and oil regions under 500 px are discarded.
- **Area estimation** in km² (10 m pixels assumed).
- **GIS export** of oil polygons as ESRI Shapefile, keeping the source CRS.
- **Leave-one-scene-out validation** with confusion matrices.
- **Streamlit dashboard** for metrics, results, and one-click inference on new GeoTIFFs.

![Dashboard screenshot](docs/dashboard.png)

## How It Works

```
Sentinel-1 GeoTIFF (VH, VV)
        |
        v
 7-feature extraction --> Stage 1: pixel Random Forest --> raw prediction
                                                              |
                                   5x5 majority filter on oil pixels
                                                              |
                          Stage 2: region-level GLCM Random Forest
                          (verifies each oil blob >= 500 px)
                                                              |
                              remove oil regions < 500 px
                                                              |
                         +----------------+-------------------+
                         v                v
                   Area (km2)      Shapefile / overlay figures
```

### Stage 1 features

| # | Feature | Description |
|---|---------|-------------|
| 1 | `VV` | VV backscatter |
| 2 | `VH` | VH backscatter |
| 3 | `VV/VH` | Polarisation ratio |
| 4 | `VV mean` | 5x5 local mean |
| 5 | `VH mean` | 5x5 local mean |
| 6 | `VV variance` | 5x5 local variance |
| 7 | `VH variance` | 5x5 local variance |

### Stage 2 features

The 7 base features averaged over the region, plus 4 GLCM texture features (contrast, homogeneity, energy, entropy) computed on the region's bounding-box crop of VV (32 gray levels, distance 1, angle 0).

### Classes

| Label | Class |
|-------|-------|
| 1 | Oil |
| 2 | Water |
| 3 | Land |

---

## Results

### Model performance

| Model | Overall accuracy | Oil F1 | Water F1 | Land F1 |
|-------|------------------|--------|----------|---------|
| Stage 1: pixel RF | <xx.xx%> | <x.xx> | <x.xx> | <x.xx> |
| Stage 2: region GLCM RF | <xx.xx%> | <x.xx> | <x.xx> | <x.xx> |

### Cross-scene validation (train on two scenes, test on the third)

| Test scene | Accuracy | Oil precision | Oil recall |
|------------|----------|---------------|------------|
| 10 Aug 2020 | <xx%> | <x.xx> | <x.xx> |
| 16 Aug 2020 | <xx%> | <x.xx> | <x.xx> |
| 22 Aug 2020 | <xx%> | <x.xx> | <x.xx> |

### Estimated spill area

| Scene | Oil area (km2) |
|-------|----------------|
| 10 Aug 2020 | <x.xxxx> |
| 16 Aug 2020 | <x.xxxx> |
| 22 Aug 2020 | <x.xxxx> |

![Raw vs refined](refined_visuals/<scene_name>_refinement_compare.png)

---

## Repository Structure

```
.
├── app.py                      # Streamlit dashboard
├── prediction_utils.py         # Reusable inference pipeline (used by the app)
├── refine_detections.py        # Batch run on the built-in scenes; saves figures + shapefiles
├── cross_scene_validation.py   # Leave-one-scene-out validation
├── base_7feature_model.pkl     # Stage 1 pixel model
├── region_glcm_model.pkl       # Stage 2 region model
├── model_metrics.json          # Metrics shown in the dashboard
├── requirements.txt
├── refined_visuals/            # Output figures from refine_detections.py
├── polygonized/                # Training polygons and exported shapefiles
├── TEST_scenes/                # Drop new .tif files here for the
