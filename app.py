import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from PIL import Image
import pickle
from matplotlib.colors import ListedColormap
from prediction_utils import run_prediction_pipeline, export_to_shapefile, pixel_model_path, region_model_path

# =========================
# CONFIGURATION
# =========================
st.set_page_config(page_title="Oil Spill Analytics", layout="wide")
metrics_file = "model_metrics.json"
visuals_dir = "refined_visuals"
test_scenes_dir = "TEST_scenes"

# Colormap: 1:Blue(Oil), 2:Brown(Water), 3:Cyan(Land)
custom_cmap = ListedColormap(['#1f77b4', '#8c564b', '#17becf'])

# =========================
# TITLES
# =========================
st.title("Oil Spill Detection Analytics Dashboard")
st.markdown("""
Professional automated oil spill detection pipeline using Sentinel-1 SAR imagery.
This dashboard visualizes **model performance**, **detection results**, and allows **testing new imagery**.
""")

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_metrics():
    if os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            return json.load(f)
    return None

metrics = load_metrics()

# Define built-in scenes
scenes = {
    "Aug 10": "Subset_S1B_IW_GRDH_1SDV_20200810T013755_20200810T013820_022854_02B625_672D_Orb_NR_Cal_Spk_TC",
    "Aug 16": "Subset_S1B_IW_GRDH_1SDV_20200816T143630_20200816T143704_022949_02B902_CFE2_Orb_NR_Cal_Spk_TC",
    "Aug 22": "Subset_S1B_IW_GRDH_1SDV_20200822T013755_20200822T013820_023029_02BB9D_3ED7_Orb_NR_Cal_Spk_TC"
}

# =========================
# TABS
# =========================
tab1, tab2, tab3 = st.tabs([" Model Performance", " Detection Results", " Test New Scene"])

with tab1:
    if metrics:
        st.header("Model Evaluation Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Pixel-Level Model (Stage 1)")
            p_rep = metrics["pixel"]["report"]
            st.metric("Overall Accuracy", f"{p_rep['accuracy']:.2%}")
            
            # Simple Metrics Table
            df_p = pd.DataFrame({
                "Class": ["Oil (1)", "Water (2)", "Land (3)"],
                "Precision": [p_rep["1"]["precision"], p_rep["2"]["precision"], p_rep["3"]["precision"]],
                "Recall": [p_rep["1"]["recall"], p_rep["2"]["recall"], p_rep["3"]["recall"]],
                "F1-Score": [p_rep["1"]["f1-score"], p_rep["2"]["f1-score"], p_rep["3"]["f1-score"]]
            })
            st.table(df_p)
            
            # Confusion Matrix Plot
            st.write("Confusion Matrix:")
            cm_p = np.array(metrics["pixel"]["cm"])
            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(cm_p, cmap='Blues')
            for i in range(len(cm_p)):
                for j in range(len(cm_p)):
                    ax.text(j, i, cm_p[i, j], ha="center", va="center", color="black")
            plt.colorbar(im)
            ax.set_xticks([0, 1, 2])
            ax.set_yticks([0, 1, 2])
            ax.set_xticklabels(["Oil", "Water", "Land"])
            ax.set_yticklabels(["Oil", "Water", "Land"])
            st.pyplot(fig)

        with col2:
            st.subheader("Region-Level GLCM Model (Stage 2)")
            r_rep = metrics["region"]["report"]
            st.metric("Overall Accuracy", f"{r_rep['accuracy']:.2%}")
            
            # Simple Metrics Table
            def get_m(rep, key, m): return rep[key][m] if key in rep else 0.0
            
            df_r = pd.DataFrame({
                "Class": ["Oil (1)", "Water (2)", "Land (3)"],
                "Precision": [get_m(r_rep, "1", "precision"), get_m(r_rep, "2", "precision"), get_m(r_rep, "3", "precision")],
                "Recall": [get_m(r_rep, "1", "recall"), get_m(r_rep, "2", "recall"), get_m(r_rep, "3", "recall")],
                "F1-Score": [get_m(r_rep, "1", "f1-score"), get_m(r_rep, "2", "f1-score"), get_m(r_rep, "3", "f1-score")]
            })
            st.table(df_r)
            
            # Confusion Matrix Plot
            st.write("Confusion Matrix:")
            cm_r = np.array(metrics["region"]["cm"])
            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(cm_r, cmap='Greens')
            for i in range(len(cm_r)):
                for j in range(len(cm_r)):
                    ax.text(j, i, cm_r[i, j], ha="center", va="center", color="black")
            plt.colorbar(im)
            ax.set_xticks([0, 1, 2])
            ax.set_yticks([0, 1, 2])
            ax.set_xticklabels(["Oil", "Water", "Land"])
            ax.set_yticklabels(["Oil", "Water", "Land"])
            st.pyplot(fig)
    else:
        st.warning("Model metrics not found. Run training script first.")

with tab2:
    st.header("Detection Results Across All Scenes")
    
    for scene_name, current_scene_id in scenes.items():
        st.markdown(f"###  Scene: {scene_name}")
        
        # Path to refined visual comparison
        compare_img_path = os.path.join(visuals_dir, f"{current_scene_id}_refinement_compare.png")
        overlay_img_path = os.path.join(visuals_dir, f"{current_scene_id}_final_overlay.png")
        
        if os.path.exists(compare_img_path):
            col_a, col_b = st.columns(2)
            with col_a:
                st.write("**Refinement Comparison**")
                st.image(compare_img_path, use_container_width=True)
            with col_b:
                st.write("**Final Overlay**")
                st.image(overlay_img_path, use_container_width=True)
            
            # Link to Shapefile
            shp_path = f"polygonized/{current_scene_id}_properly_refined_spill.shp"
            st.info(f" **GIS Vector Data**: Shapefile generated at `{shp_path}`")
        else:
            st.error(f"Visual results for {scene_name} missing.")
        
        st.divider()

with tab3:
    st.header(" Test on New Imagery")
    st.write(f"Analyze any GeoTIFF file placed in the `{test_scenes_dir}` directory.")
    
    if not os.path.exists(test_scenes_dir):
        os.makedirs(test_scenes_dir)
        
    test_files = [f for f in os.listdir(test_scenes_dir) if f.lower().endswith(".tif")]
    
    if not test_files:
        st.info("No test scenes found. Please place `.tif` files in the `TEST_scenes` folder.")
    else:
        selected_file = st.selectbox("Select a scene to test:", test_files)
        
        if st.button(" Run Detection Pipeline"):
            with st.spinner(f"Processing {selected_file}... (This may take a minute)"):
                tif_path = os.path.join(test_scenes_dir, selected_file)
                
                # Load models (uncached for freshness if they change)
                try:
                    with open(pixel_model_path, 'rb') as f:
                        pixel_model = pickle.load(f)
                    with open(region_model_path, 'rb') as f:
                        region_model = pickle.load(f)
                        
                    results = run_prediction_pipeline(tif_path, pixel_model, region_model)
                    
                    st.success("Detection Complete!")
                    st.metric("Estimated Oil Spill Area", f"{results['area_km2']:.4f} km²")
                    
                    col_res1, col_res2 = st.columns(2)
                    
                    with col_res1:
                        st.subheader("Raw vs Refined Prediction")
                        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
                        ax[0].imshow(results['raw_pred'], cmap=custom_cmap, vmin=1, vmax=3)
                        ax[0].set_title("Raw (Stage 1)")
                        ax[0].axis('off')
                        ax[1].imshow(results['final_pred'], cmap=custom_cmap, vmin=1, vmax=3)
                        ax[1].set_title("Refined (Stage 2)")
                        ax[1].axis('off')
                        st.pyplot(fig)
                        
                    with col_res2:
                        st.subheader("Final Detection Overlay")
                        fig2, ax2 = plt.subplots(figsize=(8, 8))
                        ax2.imshow(results['vv'], cmap='gray')
                        oil_mask = np.where(results['final_pred'] == 1, 1.0, np.nan)
                        ax2.imshow(oil_mask, cmap='autumn', alpha=0.7)
                        ax2.set_title(f"Overlay Result: {selected_file}")
                        ax2.axis('off')
                        st.pyplot(fig2)
                        
                    # Vectorization
                    shp_out = os.path.join("polygonized", f"TEST_{selected_file.split('.')[0]}_spill.shp")
                    count = export_to_shapefile(results['final_pred'], results['transform'], results['crs'], shp_out)
                    if count > 0:
                        st.info(f" Exported {count} oil polygons to `{shp_out}`")
                    else:
                        st.warning("No significant oil polygons detected to export.")
                        
                except Exception as e:
                    st.error(f"Error during processing: {e}")

# Footer
st.markdown("---")
st.markdown("Automated Oil Spill Detection Pipeline")
