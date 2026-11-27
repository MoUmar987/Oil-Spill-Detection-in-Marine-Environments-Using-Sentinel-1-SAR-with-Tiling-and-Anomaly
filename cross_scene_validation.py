import numpy as np
import rasterio
import rasterio.features
import geopandas as gpd
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import os
import pickle
import sys
import matplotlib
matplotlib.use('Agg') # Non-interactive backend for server/script use
import matplotlib.pyplot as plt

# Change default output to UTF-8
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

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
    return np.stack([vv, vh, ratio, vv_mean, vh_mean, vv_var, vh_var], axis=-1)

def extract_pixels(tif_path, shp_path):
    print(f"Extracting: {os.path.basename(tif_path)}")
    with rasterio.open(tif_path) as src:
        vh = src.read(1).astype(np.float32)
        vv = src.read(2).astype(np.float32)
        transform = src.transform
        features = extract_features(vv, vh)
        gdf = gpd.read_file(shp_path)
        X_list, y_list = [], []
        for _, row in gdf.iterrows():
            mask_arr = rasterio.features.geometry_mask([row.geometry], transform=transform, invert=True, out_shape=vv.shape)
            pixels = features[mask_arr]
            X_list.append(pixels)
            y_list.append(np.full(pixels.shape[0], row["class"]))
        if not X_list: return np.array([]).reshape(0, 7), np.array([])
        X, y = np.vstack(X_list), np.hstack(y_list)
        valid = np.isfinite(X).all(axis=1)
        return X[valid], y[valid]

tiffs_dir = r"Tiffs\Mauritius"
shapes_dir = r"polygonized"
scenes = [
    (os.path.join(tiffs_dir, "Subset_S1B_IW_GRDH_1SDV_20200810T013755_20200810T013820_022854_02B625_672D_Orb_NR_Cal_Spk_TC.tif"), os.path.join(shapes_dir, "M_10_plg.shp")),
    (os.path.join(tiffs_dir, "Subset_S1B_IW_GRDH_1SDV_20200816T143630_20200816T143704_022949_02B902_CFE2_Orb_NR_Cal_Spk_TC.tif"), os.path.join(shapes_dir, "M_16_plg.shp")),
    (os.path.join(tiffs_dir, "Subset_S1B_IW_GRDH_1SDV_20200822T013755_20200822T013820_023029_02BB9D_3ED7_Orb_NR_Cal_Spk_TC.tif"), os.path.join(shapes_dir, "M_22_plg.shp")),
]

if __name__ == "__main__":
    report_file = "classification_results.txt"
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    class_names = ["Oil", "Water", "Land"]

    with open(report_file, "w", encoding="utf-8") as f_out:
        for i in range(len(scenes)):
            header = f"\nTESTING ON SCENE {i+1} ({os.path.basename(scenes[i][0])})"
            print(header)
            f_out.write(header + "\n" + "="*50 + "\n")
            
            X_train_list, y_train_list = [], []
            for j in range(len(scenes)):
                if j != i:
                    X, y = extract_pixels(scenes[j][0], scenes[j][1])
                    X_train_list.append(X); y_train_list.append(y)
            
            X_train, y_train = np.vstack(X_train_list), np.hstack(y_train_list)
            X_test, y_test = extract_pixels(scenes[i][0], scenes[i][1])
            
            model = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42, class_weight="balanced")
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            report = classification_report(y_test, y_pred)
            print(report)
            f_out.write(report + "\n")

            # Plot Confusion Matrix
            cm = confusion_matrix(y_test, y_pred, labels=[1, 2, 3])
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
            disp.plot(cmap='Blues', ax=axes[i], values_format='d', colorbar=False)
            axes[i].set_title(f"Scene {i+1} Confusion Matrix")

    plt.tight_layout()
    plt.savefig("cross_scene_confusion_matrices.png")
    print(f"\nVisual output saved as cross_scene_confusion_matrices.png")
    print(f"Text report saved as {report_file}")
