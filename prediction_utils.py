import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import os
import pickle
from scipy.ndimage import uniform_filter, label
from skimage.feature import graycomatrix, graycoprops
from rasterio.features import shapes
import geopandas as gpd

# -----------------------------
# Configuration
# -----------------------------
pixel_model_path = "base_7feature_model.pkl"
region_model_path = "region_glcm_model.pkl"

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
    refined = pred_map.copy()
    oil_mask = (pred_map == 1)
    labeled_map, num_features = label(oil_mask)
    
    feats = extract_features(vv, vh)
    
    unique_labels, counts = np.unique(labeled_map, return_counts=True)
    candidate_labels = unique_labels[(counts >= 500) & (unique_labels > 0)]
    
    for i in candidate_labels:
        region_mask = (labeled_map == i)
        coords = np.argwhere(region_mask)
        ymin, xmin = coords.min(axis=0)
        ymax, xmax = coords.max(axis=0) + 1
        vv_crop = vv[ymin:ymax, xmin:xmax]
        
        mean_base = [np.nanmean(f[region_mask]) for f in feats]
        glcm_feats = compute_glcm_features(vv_crop)
        
        X_region = np.array(mean_base + glcm_feats).reshape(1, -1)
        blob_class = region_model.predict(X_region)[0]
        
        if blob_class != 1:
            refined[region_mask] = blob_class
            
    return refined

def refine_oil_majority_fast(pred_map, size=5):
    pad = size // 2
    padded = np.pad(pred_map, pad, mode='reflect')
    output = pred_map.copy()
    oil_indices = np.where(pred_map == 1)
    for i, j in zip(oil_indices[0], oil_indices[1]):
        window = padded[i:i+size, j:j+size]
        water_count = np.sum(window == 2)
        oil_count = np.sum(window == 1)
        if water_count > oil_count:
            output[i, j] = 2
    return output

def remove_small_regions(pred_map, min_size=500):
    refined = pred_map.copy()
    oil_mask = (pred_map == 1)
    labeled_map, num_features = label(oil_mask)
    for i in range(1, num_features + 1):
        region = (labeled_map == i)
        if np.sum(region) < min_size:
            refined[region] = 2
    return refined

def export_to_shapefile(pred_mask, transform, crs, output_path):
    mask = (pred_mask == 1).astype(np.uint8)
    results = (
        {'properties': {'class': 'oil'}, 'geometry': s}
        for i, (s, v) in enumerate(shapes(mask, mask=mask, transform=transform))
    )
    gdf = gpd.GeoDataFrame.from_features(list(results), crs=crs)
    if len(gdf) > 0:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # Using .shp extension
        gdf.to_file(output_path)
        return len(gdf)
    return 0

def run_prediction_pipeline(tif_path, pixel_model, region_model):
    """Executes the full 2-stage prediction pipeline on a TIFF."""
    with rasterio.open(tif_path) as src:
        vh = src.read(1).astype(np.float32)
        vv = src.read(2).astype(np.float32)
        h, w = vv.shape
        transform = src.transform
        crs = src.crs
        
        # Step 1: Pixel Classification
        tile_size = 512
        raw_pred = np.zeros(vv.shape, dtype=np.uint8)
        for y in range(0, h, tile_size):
            for x in range(0, w, tile_size):
                y_end, x_end = min(y + tile_size, h), min(x + tile_size, w)
                vh_t, vv_t = vh[y:y_end, x:x_end], vv[y:y_end, x:x_end]
                X_tile = np.stack(extract_features(vv_t, vh_t), axis=-1).reshape(-1, 7)
                valid = np.isfinite(X_tile).all(axis=1)
                p_tile = np.zeros(X_tile.shape[0], dtype=np.uint8)
                if np.any(valid):
                    p_tile[valid] = pixel_model.predict(X_tile[valid])
                raw_pred[y:y_end, x:x_end] = p_tile.reshape(y_end-y, x_end-x)

        # Step 2: Post-Processing
        refined_step1 = refine_oil_majority_fast(raw_pred, size=5)
        final_pred = refine_regions_with_glcm(refined_step1, vv, vh, region_model)
        final_pred = remove_small_regions(final_pred, min_size=500)
        
        # Area Estimation
        pixel_size = 10 
        oil_pixel_count = np.sum(final_pred == 1)
        area_km2 = (oil_pixel_count * pixel_size * pixel_size) / 1e6
        
        return {
            "vv": vv,
            "raw_pred": raw_pred,
            "final_pred": final_pred,
            "area_km2": area_km2,
            "transform": transform,
            "crs": crs
        }
