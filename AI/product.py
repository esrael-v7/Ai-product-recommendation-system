import streamlit as st
import pandas as pd
import altair as alt
import numpy as np
# Using a local TF-IDF recommender (no external AI)
from dotenv import load_dotenv
import os

load_dotenv()

# DASHBOARD CONFIGURATION
st.set_page_config(
    page_title="Product Recommender Dashboard", 
    layout="wide",  # Use full width
    initial_sidebar_state="expanded"
)

# CUSTOM CSS FOR DASHBOARD STYLING
st.markdown("""
<style>
    /* Main dashboard styling */
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
        margin-bottom: 1rem;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #667eea;
    }
    
    .metric-label {
        color: #666;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    
    .section-header {
        background: #f8f9fa;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        border-left: 4px solid #28a745;
        margin: 1.5rem 0 1rem 0;
    }
    
    .recommendation-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 4px 8px rgba(0,0,0,0.15);
    }
    
    .sidebar .sidebar-content {
        background: #f8f9fa;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>AI-Powered Product Recommendation Dashboard</h1>
    <p>Analyze customer behavior and generate intelligent product recommendations</p>
</div>
""", unsafe_allow_html=True)

# MAIN PAGE DATA UPLOAD SECTION
st.markdown('<div class="section-header"><h2>1. Data Source Initialization</h2></div>', unsafe_allow_html=True)
upload_col1, upload_col2 = st.columns(2)

with upload_col1:
    customer_file = st.file_uploader(
        "Upload Customer Purchase History (CSV)", 
        type="csv",
        help="Upload CSV file containing customer transaction data (must include CustomerID)"
    )

with upload_col2:
    product_file = st.file_uploader(
        "Upload New Product Catalog (CSV)", 
        type="csv",
        help="Upload CSV file containing new products for recommendation"
    )

st.markdown("---")


# SIDEBAR STYLING
st.sidebar.markdown("## Configuration Panel")
st.sidebar.markdown("---")

# Local recommender note
with st.sidebar.container():
    st.markdown("### Local Recommender")
    st.info("This app uses a local TF‑IDF recommender — no external AI key is required.")
    st.markdown("Tip: Select relevant product features to customize recommendations.")


# Local mode only: no external API key required
env_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path=env_path)
# Note: This app runs entirely locally using TF-IDF; no external AI key is needed.

# The app uses only the local recommender; no external AI client is configured or used

@st.cache_data
def read_csv_safely(file):
    try:
        return pd.read_csv(file, encoding="ISO-8859-1")
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None

def process_csv(file):
    df = read_csv_safely(file)
    if df is not None:
        df.columns = df.columns.map(lambda x: str(x).encode('ascii', 'ignore').decode().strip())
    return df

# ----------------------
# DATA VALIDATION HELPERS
# ----------------------

def _infer_column_type(series):
    """Infer a simple type for a pandas Series: 'Numeric', 'Category', or 'String'."""
    s = series.dropna()
    if s.empty:
        return "Unknown"

    # Try numeric conversion (allow some non-numeric characters like $ ,)
    numeric_conv = pd.to_numeric(s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors='coerce')
    if numeric_conv.notna().sum() / max(1, len(s)) >= 0.8:
        return "Numeric"

    unique_count = s.nunique(dropna=True)
    # Heuristic: low cardinality -> Category
    if unique_count <= 50:
        return "Category"

    return "String"


def validate_columns(df, columns):
    """Validate a list of columns in `df`.

    Returns a dict mapping column -> checks:
      - exists: bool
      - all_null: bool
      - inferred_type: str
      - unique_count: int or None
      - transform_preview: dict (shows dtype after a common transform)
    """
    results = {}
    for col in columns:
        info = {"exists": False, "all_null": True, "inferred_type": None, "unique_count": None, "transform_preview": {}}
        if col in df.columns:
            info["exists"] = True
            s = df[col]
            info["all_null"] = s.isna().all()
            info["unique_count"] = int(s.nunique(dropna=True))
            info["inferred_type"] = _infer_column_type(s)

            # Transform previews
            try:
                if info["inferred_type"] == "Numeric":
                    numeric = pd.to_numeric(s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors='coerce')
                    info["transform_preview"]["numeric_non_na_count"] = int(numeric.notna().sum())
                    info["transform_preview"]["numeric_dtype"] = str(numeric.dtype)
                elif info["inferred_type"] == "Category":
                    cat = s.astype("category")
                    info["transform_preview"]["category_dtype"] = str(cat.dtype)
                    info["transform_preview"]["category_unique"] = int(cat.nunique(dropna=True))
                else:
                    info["transform_preview"]["string_preview"] = str(s.astype(str).head(3).tolist())
            except Exception:
                info["transform_preview"]["error"] = "preview failed"

        results[col] = info
    # global check: which columns are completely null
    results["_all_null_columns"] = [c for c in df.columns if df[c].isna().all()]
    return results

# ----------------------
# LOCAL RECOMMENDER (TF-IDF)
# ----------------------

def _build_product_text(df, cols):
    """Concatenate selected product columns into a single text field."""
    return df[cols].fillna("").astype(str).agg(" ".join, axis=1)


def generate_local_recommendations(customer_df, product_df, selected_columns, customer_id, top_n=5):
    """Generate Top-N product recommendations locally using TF-IDF + cosine similarity.

    Returns a dict: { 'recs': [ {ProductID, Name, Score}, ... ], 'explanation': str }
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except Exception as e:
        return {"error": f"scikit-learn not available: {e}"}

    if not selected_columns:
        return {"recs": [], "explanation": "No feature columns selected"}

    corpus = _build_product_text(product_df, selected_columns)
    if corpus.empty:
        return {"recs": [], "explanation": "Product corpus empty"}

    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    prod_vectors = vectorizer.fit_transform(corpus)

    product_ids = product_df.get("ProductID", product_df.index.astype(str)).astype(str).tolist()

    # Build customer profile
    purchased = customer_df[customer_df["CustomerID"].astype(str) == str(customer_id)]
    if purchased.empty:
        return {"recs": [], "explanation": "No purchase history for this customer."}

    bought_ids = purchased["ProductID"].astype(str).unique().tolist() if "ProductID" in purchased.columns else []

    cust_vec = None
    if bought_ids and "ProductID" in product_df.columns:
        # Convert mask to numpy array so scipy sparse indexing works (pandas Series lacks nonzero)
        bought_mask = product_df["ProductID"].astype(str).isin(bought_ids).to_numpy()
        if bought_mask.sum() > 0:
            cust_vec = np.asarray(prod_vectors[bought_mask].mean(axis=0))

    if cust_vec is None:
        # Fallback: build a small profile from purchased product names/descriptions
        if "Product" in purchased.columns:
            cust_text = purchased["Product"].astype(str).agg(" ".join)
        else:
            cust_text = purchased.astype(str).agg(" ".join)
        cust_vec = vectorizer.transform([cust_text])

    sims = cosine_similarity(prod_vectors, cust_vec).ravel()

    # Exclude already purchased products
    candidate_idx = [i for i, pid in enumerate(product_ids) if pid not in bought_ids]
    ranked = sorted(candidate_idx, key=lambda i: sims[i], reverse=True)[:top_n]

    recs = []
    for idx in ranked:
        recs.append({
            "ProductID": product_ids[idx],
            "Name": str(product_df.iloc[idx].get("Name", "")),
            "Score": float(sims[idx]),
        })

    top_cats = purchased["Category"].value_counts().head(3).index.tolist() if "Category" in purchased.columns else []
    explanation = f"Customer preferences (top categories): {', '.join(top_cats)}. Recommendations are based on TF-IDF similarity across selected features."

    return {"recs": recs, "explanation": explanation}

if customer_file and product_file:
    customer_df = process_csv(customer_file)
    product_df = process_csv(product_file)

    if customer_df is None or product_df is None:
        st.stop()

    # DATA OVERVIEW SECTION
    st.markdown('<div class="section-header"><h2>Data Overview</h2></div>', unsafe_allow_html=True)
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(customer_df):,}</div>
            <div class="metric-label">Total Transactions</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        unique_customers = customer_df['CustomerID'].nunique() if 'CustomerID' in customer_df.columns else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{unique_customers:,}</div>
            <div class="metric-label">Unique Customers</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(product_df):,}</div>
            <div class="metric-label">New Products</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(product_df.columns)}</div>
            <div class="metric-label">Product Features</div>
        </div>
        """, unsafe_allow_html=True)

    # Data preview in tabs
    tab1, tab2 = st.tabs(["Customer Data", "Product Catalog"])
    
    with tab1:
        st.dataframe(customer_df.head(10), use_container_width=True)
        st.caption(f"Columns: {', '.join(customer_df.columns.tolist())}")
    
    with tab2:
        st.dataframe(product_df.head(10), use_container_width=True)
        st.caption(f"Columns: {', '.join(product_df.columns.tolist())}")

    if "CustomerID" not in customer_df.columns:
        st.error("'CustomerID' column not found in customer data.")
        st.stop()

    customer_df["CustomerID"] = customer_df["CustomerID"].astype(str).str.strip()

    # CUSTOMER ANALYSIS SECTION
    st.markdown('<div class="section-header"><h2>Customer Analysis</h2></div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        customer_input = st.text_input(
            "Customer ID", 
            placeholder="Enter customer ID to analyze...",
            help="Enter a customer ID to view their purchase history and get recommendations"
        )
    
    with col2:
        if st.button("Analyze Customer", type="primary"):
            if customer_input:
                st.session_state.analyze_customer = True

    if customer_input:
        customer_input = customer_input.strip()
        filtered_df = customer_df[customer_df["CustomerID"] == customer_input]

        if filtered_df.empty:
            st.warning("No records found for this Customer ID.")
        else:
            # CUSTOMER INSIGHTS
            st.success(f"Found {len(filtered_df)} transactions for Customer ID: {customer_input}")
            
            # Customer metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                total_spent = filtered_df.get('UnitPrice', pd.Series([0])).sum() if 'UnitPrice' in filtered_df.columns else 0
                st.metric("Total Spent", f"${total_spent:,.2f}")
            
            with col2:
                avg_order = total_spent / len(filtered_df) if len(filtered_df) > 0 else 0
                st.metric("Avg Order Value", f"${avg_order:,.2f}")
            
            with col3:
                unique_products = filtered_df.get('ProductID', filtered_df.get('Product', pd.Series())).nunique()
                st.metric("Unique Products", unique_products)

            # Purchase history in expandable section
            with st.expander("Customer Purchase History", expanded=False):
                st.dataframe(filtered_df, use_container_width=True)
                
                # Download button
                st.download_button(
                    label="Download Full History",
                    data=filtered_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"customer_{customer_input}_history.csv",
                    mime="text/csv"
                )

            # RECOMMENDATION ENGINE SECTION
            st.markdown('<div class="section-header"><h2>AI Recommendation Engine</h2></div>', unsafe_allow_html=True)
            
            # Feature selection with better UI
            st.markdown("#### Select Product Features for Analysis")
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                selected_columns = st.multiselect(
                    "Choose relevant product features:",
                    product_df.columns.tolist(),
                    default=product_df.columns.tolist()[:3],  # Select first 3 by default
                    help="Select features that are most relevant for product recommendations"
                )
            
            with col2:
                if st.button("Generate Recommendations", type="primary", disabled=not selected_columns):
                    st.session_state.generate_recs = True

            # ---- Validation checks for the selected columns (quick checklist) ----
            if selected_columns:
                st.markdown("#### Feature validation checks 🔍")
                validation = validate_columns(product_df, selected_columns)

                for c in selected_columns:
                    info = validation.get(c, {})
                    exists = info.get("exists", False)
                    all_null = info.get("all_null", True)
                    inferred = info.get("inferred_type")
                    unique_count = info.get("unique_count")

                    status_lines = []

                    # Column spelled correctly and exists
                    if exists:
                        status_lines.append((True, "Column exists in product catalog"))
                    else:
                        status_lines.append((False, "Column NOT found in product catalog"))

                    # No all-null column
                    if not all_null:
                        status_lines.append((True, "Not all-null"))
                    else:
                        status_lines.append((False, "All values are NULL"))

                    # Data type inference
                    if inferred:
                        status_lines.append((True, f"Inferred type: {inferred}"))
                    else:
                        status_lines.append((False, "Type inference unavailable"))

                    # Transform preview
                    tp = info.get("transform_preview", {})
                    tp_msgs = []
                    if "numeric_non_na_count" in tp:
                        tp_msgs.append(f"Numeric non-null: {tp['numeric_non_na_count']}")
                    if "category_unique" in tp:
                        tp_msgs.append(f"Category unique: {tp['category_unique']}")
                    if "string_preview" in tp:
                        tp_msgs.append(f"String sample: {tp['string_preview']}")
                    if not tp_msgs:
                        tp_msgs.append("No transform preview available")

                    # Render results
                    col_status = "\n".join([f"{'✅' if ok else '❌'} {msg}" for ok, msg in status_lines])

                    st.markdown(f"**{c}**")
                    st.text(col_status)
                    st.caption("; ".join(tp_msgs))

                # Global check for any all-null columns
                if validation.get("_all_null_columns"):
                    null_cols = validation.get("_all_null_columns")
                    if null_cols:
                        st.warning(f"Found all-null columns in product catalog: {', '.join(null_cols)}")
                    else:
                        st.success("No completely NULL columns in product catalog.")

            # ---- End validation ----

            if selected_columns and st.session_state.get('generate_recs', False):
                customer_text = filtered_df.head(20).to_string(index=False)
                selected_product_text = product_df[selected_columns].head(20).to_string(index=False)

                prompt = f"""
A customer has previously purchased the following items:

{customer_text}

Here are some new products available:

{selected_product_text}

Your task:

1. **Customer Profile**: Analyze this customer's purchasing behavior and preferences
2. **Product Matching**: Compare customer preferences with available products
3. **Top 5 Recommendations**: Recommend 5 products most likely to interest this customer
4. **Business Impact**: Explain the potential value of these recommendations

Format your response with clear sections using markdown headings.
"""

                with st.spinner("Generating recommendations..."):
                    try:
                        local_res = generate_local_recommendations(filtered_df, product_df, selected_columns, customer_input, top_n=5)

                        if local_res.get("error"):
                            st.error(local_res["error"])
                        else:
                            st.markdown(f"""
                            <div class="recommendation-box">
                                <h3>Recommendations</h3>
                                <p>Top {len(local_res['recs'])} recommendations generated locally (TF-IDF)</p>
                            </div>
                            """, unsafe_allow_html=True)

                            for r in local_res["recs"]:
                                st.write(f"**{r['Name']}** (ID: {r['ProductID']}) — score: {r['Score']:.3f}")

                            st.markdown(local_res.get("explanation", ""))

                    except Exception as e:
                        st.error(f"Unexpected error generating local recommendations: {e}")

                # ANALYTICS DASHBOARD
                st.markdown('<div class="section-header"><h2>Customer Analytics Dashboard</h2></div>', unsafe_allow_html=True)

                try:
                    # Create dashboard columns
                    chart_col1, chart_col2 = st.columns(2)

                    with chart_col1:
                        # Category analysis
                        if "Category" in filtered_df.columns:
                            st.subheader("Category Preferences")
                            top_categories = (
                                filtered_df["Category"].value_counts().head(10).reset_index(name="Count")
                                .rename(columns={"index": "Category"})
                            )
                            # Ensure columns have predictable dtypes for Altair; add guard if rename produced unexpected cols
                            if "Category" not in top_categories.columns and top_categories.shape[1] >= 1:
                                top_categories = top_categories.rename(columns={top_categories.columns[0]: "Category"})
                            top_categories["Category"] = top_categories["Category"].astype(str)
                            top_categories["Count"] = pd.to_numeric(top_categories["Count"], errors='coerce').fillna(0).astype(int)

                            chart1 = alt.Chart(top_categories).mark_bar(color='#667eea').encode(
                                x=alt.X("Count:Q", title="Number of Purchases"),
                                y=alt.Y("Category:N", sort='-x', title="Category"),
                                tooltip=[alt.Tooltip("Category:N"), alt.Tooltip("Count:Q")]
                            ).properties(height=400)
                            st.altair_chart(chart1, use_container_width=True) 

                    with chart_col2:
                        # Brand analysis
                        if "Brand" in filtered_df.columns:
                            st.subheader("Brand Loyalty")
                            brand_df = (
                                filtered_df["Brand"].value_counts().head(10).reset_index(name="Count")
                                .rename(columns={"index": "Brand"})
                            )
                            # Normalize dtypes for plotting; add guard if needed
                            if "Brand" not in brand_df.columns and brand_df.shape[1] >= 1:
                                brand_df = brand_df.rename(columns={brand_df.columns[0]: "Brand"})
                            brand_df["Brand"] = brand_df["Brand"].astype(str)
                            brand_df["Count"] = pd.to_numeric(brand_df["Count"], errors='coerce').fillna(0).astype(int) 

                            chart2 = alt.Chart(brand_df).mark_bar(color='#764ba2').encode(
                                x=alt.X("Count:Q", title="Number of Purchases"),
                                y=alt.Y("Brand:N", sort='-x', title="Brand"),
                                tooltip=[alt.Tooltip("Brand:N"), alt.Tooltip("Count:Q")]
                            ).properties(height=400)
                            st.altair_chart(chart2, use_container_width=True) 

                    # Time series analysis (full width)
                    if "Date" in filtered_df.columns:
                        st.subheader("Purchase Timeline")
                        try:
                            filtered_df_copy = filtered_df.copy()
                            filtered_df_copy["Date"] = pd.to_datetime(filtered_df_copy["Date"], errors="coerce")
                            time_df = (
                                filtered_df_copy.dropna(subset=["Date"])
                                .groupby(filtered_df_copy["Date"].dt.to_period("M")).size().reset_index(name="Purchases")
                            )
                            time_df["Date"] = time_df["Date"].astype(str)
                            
                            chart3 = alt.Chart(time_df).mark_line(point=True, color='#28a745', strokeWidth=3).encode(
                                x=alt.X("Date:T", title="Month"),
                                y=alt.Y("Purchases", title="Number of Purchases"),
                                tooltip=["Date", "Purchases"]
                            ).properties(height=300)
                            st.altair_chart(chart3, use_container_width=True)
                        except Exception as e:
                            st.info(f"Timeline analysis unavailable: {e}")

                    # Product feature distribution
                    if selected_columns:
                        st.subheader("New Product Feature Analysis")
                        
                        feature_cols = st.columns(min(len(selected_columns), 3))
                        
                        for idx, col in enumerate(selected_columns[:3]):  # Show max 3 features
                            with feature_cols[idx % 3]:
                                col_clean = col.strip()
                                
                                if col_clean == "UnitPrice":
                                    product_df_copy = product_df.copy()
                                    product_df_copy["UnitPrice"] = (
                                        product_df_copy["UnitPrice"].astype(str).str.replace(r"[^\d.]", "", regex=True)
                                    )
                                    product_df_copy["UnitPrice"] = pd.to_numeric(product_df_copy["UnitPrice"], errors="coerce")

                                    chart = alt.Chart(product_df_copy.dropna(subset=["UnitPrice"])).mark_bar(color='#ff6b6b').encode(
                                        x=alt.X("UnitPrice:Q", bin=alt.Bin(maxbins=20), title="Price Range"),
                                        y=alt.Y("count()", title="Count"),
                                        tooltip=["UnitPrice:Q"]
                                    ).properties(title="Price Distribution", height=250)
                                    st.altair_chart(chart, use_container_width=True)

                                elif product_df[col_clean].nunique() < 20:
                                    feature_df = (
                                        product_df[col_clean].value_counts().head(10).reset_index(name="Count")
                                        .rename(columns={"index": col_clean})
                                    )
                                    # Normalize types for plotting; add guard if rename didn't produce expected column name
                                    if col_clean not in feature_df.columns and feature_df.shape[1] >= 1:
                                        feature_df = feature_df.rename(columns={feature_df.columns[0]: col_clean})
                                    feature_df[col_clean] = feature_df[col_clean].astype(str)
                                    feature_df["Count"] = pd.to_numeric(feature_df["Count"], errors='coerce').fillna(0).astype(int)

                                    chart = alt.Chart(feature_df).mark_bar(color='#4ecdc4').encode(
                                        x=alt.X("Count:Q", title="Count"),
                                        y=alt.Y(f"{col_clean}:N", sort='-x', title=col_clean),
                                        tooltip=[alt.Tooltip(f"{col_clean}:N"), alt.Tooltip("Count:Q")]
                                    ).properties(title=f"{col_clean} Distribution", height=250)
                                    st.altair_chart(chart, use_container_width=True)
                except Exception as e:
                    st.error(f"Unexpected Error: {e}")

else:
    # Welcome screen with better styling
    st.markdown("""
    <div style="text-align: center; padding: 3rem;">
        <h2>Welcome to the Product Recommendation Dashboard</h2>
        <p style="font-size: 1.2rem; color: #666; margin: 2rem 0;">
            Upload your customer and product data to get started with AI-powered recommendations
        </p>
        <div style="background: #f8f9fa; padding: 2rem; border-radius: 10px; margin: 2rem 0;">
            <h4>What you need:</h4>
            <ul style="text-align: left; display: inline-block;">
                <li>Customer purchase history CSV file</li>
                <li>New product catalog CSV file</li>
                <li>The app uses a local TF-IDF recommender (no external API key required)</li>
            </ul>
        </div>
        <p style="color: #28a745; font-weight: bold;">
            Use the upload section above to get started!
        </p>
    </div>
    """, unsafe_allow_html=True)

# Reset session state flags
if 'generate_recs' not in st.session_state:
    st.session_state.generate_recs = False