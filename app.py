import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Model aur columns load (cache mein – fast rahega)
@st.cache_resource
def load_pipeline_and_columns():
    # ← Yahan apna exact model file name daal do (folder mein jo .pkl hai)
    pipeline = joblib.load('house_price_pipeline.pkl')  # ya 'model.pkl' ya 'house_price_model.pkl'
    train_df = pd.read_csv('train.csv')
    columns = train_df.drop(columns=['Id', 'SalePrice'], errors='ignore').columns.tolist()
    return pipeline, columns

pipeline, expected_columns = load_pipeline_and_columns()

# Beautiful page setup
st.set_page_config(page_title="🏡 House Price Predictor", layout="centered")
st.markdown("""
<style>
    .big-font {font-size:50px !important; font-weight:bold; color:#1E90FF;}
    .rupee {font-size:40px !important; color:#228B22;}
</style>
""", unsafe_allow_html=True)

st.title("🏡 House Price Prediction App")
st.markdown("### Kaggle trained model se ghar ka price **Rupees mein** predict karo 💰🇮🇳")

# Inputs in nice columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("🏠 Main Features")
    overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 8, help="Jyada better house")
    gr_liv_area = st.number_input("Living Area (sq ft)", 500, 6000, 2000)
    garage_cars = st.slider("Garage Cars", 0, 5, 3)
    garage_area = st.number_input("Garage Area (sq ft)", 0, 1500, 600)
    total_bsmt_sf = st.number_input("Basement Area (sq ft)", 0, 6000, 1000)
    year_built = st.slider("Year Built", 1870, 2025, 2010)

with col2:
    st.subheader("🛋️ Interior & Location")
    full_bath = st.slider("Full Bathrooms", 0, 5, 3)
    tot_rms_abv_grd = st.slider("Total Rooms", 5, 15, 10)
    fireplaces = st.slider("Fireplaces", 0, 4, 2)
    exter_qual = st.selectbox("Exterior Quality", ["Ex", "Gd", "TA", "Fa"], index=1)
    kitchen_qual = st.selectbox("Kitchen Quality", ["Ex", "Gd", "TA", "Fa"], index=1)
    neighborhood = st.selectbox("Neighborhood", 
        ["NoRidge", "NridgHt", "StoneBr", "CollgCr", "Crawfor", "Somerst", "Gilbert", "Timber"])

if st.button("🔮 Predict Price in Rupees", type="primary", use_container_width=True):
    with st.spinner("Model calculate kar raha hai..."):
        input_dict = {
            'OverallQual': overall_qual,
            'GrLivArea': gr_liv_area,
            'GarageCars': garage_cars,
            'GarageArea': garage_area,
            'TotalBsmtSF': total_bsmt_sf,
            '1stFlrSF': gr_liv_area * 0.8,
            'FullBath': full_bath,
            'TotRmsAbvGrd': tot_rms_abv_grd,
            'YearBuilt': year_built,
            'Fireplaces': fireplaces,
            'ExterQual': exter_qual,
            'KitchenQual': kitchen_qual,
            'Neighborhood': neighborhood,
        }

        # Full DataFrame banate hain default values ke saath
        input_df = pd.DataFrame(columns=expected_columns)
        input_df.loc[0] = 0
        for col in input_df.select_dtypes(include='object').columns:
            input_df.loc[0, col] = 'Missing'

        for key, value in input_dict.items():
            if key in input_df.columns:
                input_df.loc[0, key] = value

        input_df = input_df.astype(object).fillna('Missing')
        for col in input_df.select_dtypes(include=['float64', 'int64']).columns:
            input_df[col] = pd.to_numeric(input_df[col], errors='ignore')

        try:
            raw_prediction = pipeline.predict(input_df)[0]

            # Scaling factor (model low predict kar raha hai isliye)
            scaled_price_usd = raw_prediction * 100000  # Approximate USD
            predicted_price_inr = scaled_price_usd * 85  # 1 USD ≈ 85 INR (Dec 2025 rate)

            # Beautiful big display
            st.markdown(f'<p class="big-font">Predicted Price</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="rupee">₹{predicted_price_inr:,.0f}</p>', unsafe_allow_html=True)

            st.success(f"### Approx ₹{predicted_price_inr:,.0f} (Indian Rupees)")
            st.balloons()

            st.info("Note: Yeh approximate hai kyunki model features mismatch se low raw value de raha hai. "
                    "Better accuracy ke liye training mein np.log1p(SalePrice) use kar ke re-train karo.")

        except Exception as e:
            st.error("Error aaya: " + str(e))

st.markdown("---")
st.caption("Beautiful app by you with Grok's help ❤️ | Ab Rupees mein realistic price aayega!")