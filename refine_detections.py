import numpy as np
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import os
import pickle
import sys
import geopandas as gpd
from scipy.ndimage import uniform_filter, label
from skimage.feature import graycomatrix, graycoprops
from rasterio.features import shapes

# -----------------------------
# Configuration
# -----------------------------
pixel_model_path = "base_7feature_model.pkl"
region_model_path = "region_glcm_model.pkl"
tiffs_dir = r"Tiffs\Mauritius"
output_dir = "refined_visuals"
os.makedirs(output_dir, exist_ok=True)

# Scene list
scenes = [
    os.path.join(tiffs_dir, "Subset_S1B_IW_GRDH_1SDV_20200810T013755_20200810T013820_022854_02B625_672D_Orb_NR_Cal_Spk_TC.tif"),
    os.path.join(tiffs_dir, "Subset_S1B_IW_GRDH_1SDV_20200816T143630_20200816T143704_022949_02B902_CFE2_Orb_NR_Cal_Spk_TC.tif"),
    os.path.join(tiffs_dir, "Subset_S1B_IW_GRDH_1SDV_20200822T013755_20200822T013820_023029_02BB9D_3ED7_Orb_NR_Cal_Spk_TC.tif"),
]

# -----------------------------
# Feature Functions
# -----------------------------
def local_variance(img, size=5):
    mean = uniform_filter(img, size=size)
    mean_sq = uniform_filter(img**2, size=size)
    return mean_sq - mean**2

def extract_features(vv, vh):
    ratio = vv / (vh + 1e-10)
    vv_mean = uniform_filter(vv, size=5)
    vh_mean = uniform_filter(vh, size=5)
    vv_var = local_variance(vv, size=5)
    vh_var = local_variance(vh, size=5)
    return vv, vh, ratio, vv_mean, vh_mean, vv_var, vh_var

def compute_glcm_features(image, window_size=7, levels=32):
    """Computes basic GLCM texture features for a region crop."""
    h, w = image.shape
    if h < window_size or w < window_size:
        return [0, 0, 0, 0]
    img_min, img_max = np.nanmin(image), np.nanmax(image)
    if img_max == img_min: return [0, 0, 0, 0]
    img_norm = (image - img_min) / (img_max - img_min + 1e-10)
    img_quant = (img_norm * (levels - 1)).astype(np.uint8)
    glcm = graycomatrix(img_quant, distances=[1], angles=[0], levels=levels, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    p = glcm[:, :, 0, 0]
    entropy = -np.sum(p * np.log(p + 1e-10))
    return [contrast, homogeneity, energy, entropy]

def refine_regions_with_glcm(pred_map, vv, vh, region_model):
    """Stage 2: Proper Post-Processing using Region-based GLCM Verification."""
    print("Step 2: Performing Region-based GLCM Verification...")
    refined = pred_map.copy()
    oil_mask = (pred_map == 1)
    labeled_map, num_features = label(oil_mask)
    
    # Pre-extract base features for the whole scene
    feats = extract_features(vv, vh)
    
    # Optimization: Only process labels that have enough pixels
    unique_labels, counts = np.unique(labeled_map, return_counts=True)
    candidate_labels = unique_labels[(counts >= 500) & (unique_labels > 0)]
    print(f"Verifying {len(candidate_labels)} significant candidate regions...")
    
    for i in candidate_labels:
        region_mask = (labeled_map == i)
        coords = np.argwhere(region_mask)
        ymin, xmin = coords.min(axis=0)
        ymax, xmax = coords.max(axis=0) + 1
        vv_crop = vv[ymin:ymax, xmin:xmax]
        
        # 1. Mean base features for this blob
        mean_base = [np.nanmean(f[region_mask]) for f in feats]
        # 2. Proper GLCM for this specific blob
        glcm_feats = compute_glcm_features(vv_crop)
        
        X_region = np.array(mean_base + glcm_feats).reshape(1, -1)
        blob_class = region_model.predict(X_region)[0]
        
        if blob_class != 1:
            refined[region_mask] = blob_class
            
    return refined

# -----------------------------
# Post-Processing Filters (Spatial Consistency)
# -----------------------------
def refine_oil_majority_fast(pred_map, size=5):
    """
    Optimized majority-based spatial consistency filter targeting only Oil pixels.
    If an oil pixel (1) is surrounded by more water (2) than oil, reclassify as water.
    """
    pad = size // 2
    padded = np.pad(pred_map, pad, mode='reflect')
    output = pred_map.copy()
    
    # We focus only on oil pixel indices for speed
    oil_indices = np.where(pred_map == 1)
    
    for i, j in zip(oil_indices[0], oil_indices[1]):
        window = padded[i:i+size, j:j+size]
        water_count = np.sum(window == 2)
        oil_count = np.sum(window == 1)
        
        if water_count > oil_count:
            output[i, j] = 2  # convert to water
            
    return output

def remove_small_regions(pred_map, min_size=500):
    """Removes isolated clusters of oil smaller than min_size pixels."""
    refined = pred_map.copy()
    oil_mask = (pred_map == 1)
    
    labeled_map, num_features = label(oil_mask)
    
    for i in range(1, num_features + 1):
        region = (labeled_map == i)
        if np.sum(region) < min_size:
            refined[region] = 2 # convert small isolated oil to water
            
    return refined

def export_to_shapefile(pred_mask, transform, crs, output_path):
    """Layer 9: Vectorization Layer."""
    mask = (pred_mask == 1).astype(np.uint8)
    results = (
        {'properties': {'class': 'oil'}, 'geometry': s}
        for i, (s, v) in enumerate(shapes(mask, mask=mask, transform=transform))
    )
    # Using GeoDataFrame for proper vector export
    gdf = gpd.GeoDataFrame.from_features(list(results), crs=crs)
    if len(gdf) > 0:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        gdf.to_file(output_path)
        return len(gdf)
    return 0

if __name__ == "__main__":
    # Load Models
    with open(pixel_model_path, 'rb') as f:
        pixel_model = pickle.load(f)
    with open(region_model_path, 'rb') as f:
        region_model = pickle.load(f)
    print(f"Loaded Stage 1 and Stage 2 models.")

    # Colormap: 1:Blue(Oil), 2:Brown(Water), 3:Cyan(Land)
    custom_cmap = ListedColormap(['#1f77b4', '#8c564b', '#17becf'])

    for tif in scenes:
        name = os.path.basename(tif).split('.')[0]
        print(f"\n--- Processing: {name} ---")
        
        with rasterio.open(tif) as src:
            vh = src.read(1).astype(np.float32)
            vv = src.read(2).astype(np.float32)
            h, w = vv.shape
            
            # 1. PIXEL-LEVEL PREDICTION (Fast Stage 1)
            print("Step 1: Running Pixel Classifier (7 Features)...")
            tile_size = 512
            raw_pred = np.zeros(vv.shape, dtype=np.uint8)
            for y in range(0, h, tile_size):
                for x in range(0, w, tile_size):
                    y_end, x_end = min(y + tile_size, h), min(x + tile_size, w)
                    vh_t, vv_t = vh[y:y_end, x:x_end], vv[y:y_end, x:x_end]
                    # Stack features for prediction
                    X_tile = np.stack(extract_features(vv_t, vh_t), axis=-1).reshape(-1, 7)
                    valid = np.isfinite(X_tile).all(axis=1)
                    p_tile = np.zeros(X_tile.shape[0], dtype=np.uint8)
                    if np.any(valid):
                        p_tile[valid] = pixel_model.predict(X_tile[valid])
                    raw_pred[y:y_end, x:x_end] = p_tile.reshape(y_end-y, x_end-x)

            # 2. PROPER POST-PROCESSING (Proper GLCM & Morphology)
            print("Step 2: Cleaning Pixel Noise (Majority Filter)...")
            raw_pred = refine_oil_majority_fast(raw_pred, size=5)
            
            print("Step 3: Performing Region-based GLCM Verification (>500px)...")
            final_pred = refine_regions_with_glcm(raw_pred, vv, vh, region_model)
            final_pred = remove_small_regions(final_pred, min_size=500)

            # 4. AREA ESTIMATION
            pixel_size = 10 
            oil_pixel_count = np.sum(final_pred == 1)
            area_km2 = (oil_pixel_count * pixel_size * pixel_size) / 1e6
            print(f"Step 4: Verified Oil Area: {area_km2:.4f} km²")

            # 5. VECTORIZATION
            print("Step 5: Exporting GIS Shapefile...")
            shp_path = os.path.join("polygonized", f"{name}_properly_refined_spill.shp")
            export_to_shapefile(final_pred, src.transform, src.crs, shp_path)
            print(f"Success! Shapefile saved to {shp_path}")

            # --- SAVE VISUAL COMPARISON ---
            print("Exporting Comparison Visual...")
            fig, ax = plt.subplots(1, 2, figsize=(20, 10))
            
            # Raw Result
            ax[0].imshow(raw_pred, cmap=custom_cmap, vmin=1, vmax=3)
            ax[0].set_title(f"Raw Prediction (Noisy)")
            
            # Refined Result
            ax[1].imshow(final_pred, cmap=custom_cmap, vmin=1, vmax=3)
            ax[1].set_title(f"Refined Prediction (Spatial Filter + CC)")
            
            plt.savefig(os.path.join(output_dir, f"{name}_refinement_compare.png"), dpi=150)
            plt.close()

            # --- SAVE FINAL OIL OVERLAY ---
            plt.figure(figsize=(10, 10))
            plt.imshow(vv, cmap='gray')
            oil_mask = np.where(final_pred == 1, 1.0, np.nan)
            plt.imshow(oil_mask, cmap='autumn', alpha=0.7)
            plt.title(f"Refined Oil Detection Overlay: {name} ({area_km2:.4f} km²)")
            plt.savefig(os.path.join(output_dir, f"{name}_final_overlay.png"), dpi=150)
            plt.close()

    print("\n[SUCCESS] Refined visuals generated in 'refined_visuals/'.")
