# Product Recommendation Dashboard - Detailed Explanation

## 📋 Project Overview

This is an **AI-Powered Product Recommendation Dashboard** built with Streamlit. The application analyzes customer purchase history and generates personalized product recommendations using **TF-IDF (Term Frequency-Inverse Document Frequency)** and **cosine similarity** - a machine learning technique that works entirely locally without requiring external AI APIs.

---

## 🗂️ Project Structure

### Files in the Project:

1. **`product.py`** - Main application file (Streamlit dashboard)
2. **`requirements.txt`** - Python dependencies
3. **`hm_products_clean.csv`** - H&M product catalog (shoes)
4. **`sample_products.csv`** - Sample product catalog (electronics, accessories, etc.)
5. **`synthetic_customer_history.csv`** - Customer transaction history

---

## 🔍 Detailed Code Explanation

### **1. Imports and Setup (Lines 1-16)**

```python
import streamlit as st
import pandas as pd
import altair as alt
import numpy as np
from dotenv import load_dotenv
import os
```

- **Streamlit**: Creates the web dashboard interface
- **Pandas**: Handles CSV data loading and manipulation
- **Altair**: Creates interactive charts and visualizations
- **NumPy**: Performs numerical operations
- **dotenv**: Loads environment variables (though not used for AI keys in this app)

**Page Configuration:**
- Sets up a wide layout dashboard with an expanded sidebar

---

### **2. Custom CSS Styling (Lines 19-79)**

The application uses custom CSS to create a modern, professional look:

- **Main Header**: Purple gradient background with centered title
- **Metric Cards**: White cards with left border accent for displaying statistics
- **Section Headers**: Gray background with green left border
- **Recommendation Box**: Purple gradient box for displaying recommendations
- **Hides Streamlit branding**: Removes default Streamlit menu and footer

---

### **3. Data Upload Section (Lines 89-106)**

**Two file uploaders:**
1. **Customer Purchase History CSV**: Contains transaction data with CustomerID
2. **New Product Catalog CSV**: Contains products to recommend

Both use `st.file_uploader()` to allow users to upload CSV files directly through the web interface.

---

### **4. Data Processing Functions (Lines 127-139)**

**`read_csv_safely(file)`:**
- Uses `@st.cache_data` decorator to cache loaded data (improves performance)
- Reads CSV with ISO-8859-1 encoding (handles special characters)
- Returns None on error with error message

**`process_csv(file)`:**
- Cleans column names by removing non-ASCII characters
- Ensures column names are clean strings

---

### **5. Data Validation System (Lines 145-202)**

**`_infer_column_type(series)`:**
- Automatically detects if a column is:
  - **Numeric**: If 80%+ values can be converted to numbers
  - **Category**: If ≤50 unique values (low cardinality)
  - **String**: Otherwise

**`validate_columns(df, columns)`:**
- Comprehensive validation for selected columns:
  - Checks if column exists
  - Detects all-null columns
  - Infers data type
  - Counts unique values
  - Provides transform previews (shows how data will be processed)

**Purpose**: Ensures data quality before generating recommendations.

---

### **6. Core Recommendation Engine (Lines 208-275)**

#### **`_build_product_text(df, cols)` (Lines 208-210)**
- Concatenates selected product columns into a single text string
- Example: "Derby Shoes men_shoes_dressed H&M 49.99 Black"
- This creates a "document" for each product

#### **`generate_local_recommendations()` (Lines 213-275)**

This is the **heart of the recommendation system**. Here's how it works:

**Step 1: Build Product Corpus (Line 227)**
- Combines selected product features (Name, Category, Brand, etc.) into text strings
- Each product becomes a "document"

**Step 2: TF-IDF Vectorization (Lines 231-232)**
```python
vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
prod_vectors = vectorizer.fit_transform(corpus)
```

- **TF-IDF (Term Frequency-Inverse Document Frequency)**:
  - **TF**: How often a word appears in a product description
  - **IDF**: How rare/common a word is across all products
  - Creates a numerical representation of each product
- **max_features=2000**: Limits to top 2000 most important words
- **ngram_range=(1,2)**: Considers single words AND word pairs (e.g., "Derby Shoes")

**Step 3: Build Customer Profile (Lines 236-256)**
- Finds all products the customer has purchased
- Creates a customer vector by:
  - **Method 1**: Averaging vectors of purchased products (if ProductID matches)
  - **Method 2**: Converting purchase history text to TF-IDF vector (fallback)

**Step 4: Calculate Similarity (Line 258)**
```python
sims = cosine_similarity(prod_vectors, cust_vec).ravel()
```

- **Cosine Similarity**: Measures angle between customer vector and product vectors
- Returns similarity scores (0-1, where 1 = most similar)

**Step 5: Filter and Rank (Lines 260-262)**
- Excludes already-purchased products
- Ranks remaining products by similarity score
- Returns top N recommendations

**Step 6: Format Results (Lines 264-275)**
- Creates recommendation list with ProductID, Name, and Score
- Generates explanation based on customer's top categories

---

### **7. Main Dashboard Flow (Lines 277-633)**

#### **A. Data Overview Section (Lines 284-332)**

Displays key metrics:
- Total Transactions
- Unique Customers
- New Products Count
- Product Features Count

Shows data previews in tabs for both customer and product data.

#### **B. Customer Analysis Section (Lines 340-392)**

**Customer Input:**
- Text input for Customer ID
- "Analyze Customer" button

**Customer Metrics:**
- Total Spent (sum of UnitPrice)
- Average Order Value
- Unique Products Purchased

**Purchase History:**
- Expandable section showing all transactions
- Download button to export customer history

#### **C. Recommendation Engine Section (Lines 394-518)**

**Feature Selection:**
- Multi-select dropdown to choose product features
- Default: First 3 columns
- Features selected determine what the algorithm analyzes

**Validation Checks:**
- Shows validation status for each selected column:
  - ✅ Column exists
  - ✅ Not all-null
  - ✅ Type inference
  - Shows transform preview

**Generate Recommendations:**
- Button triggers recommendation generation
- Displays top 5 recommendations with:
  - Product Name
  - Product ID
  - Similarity Score (0-1)
- Shows explanation of why products were recommended

#### **D. Analytics Dashboard (Lines 520-632)**

**Visualizations:**

1. **Category Preferences Chart** (Lines 528-546)
   - Bar chart showing customer's top 10 categories
   - Uses Altair for interactive visualization

2. **Brand Loyalty Chart** (Lines 548-567)
   - Bar chart showing top 10 brands purchased
   - Helps identify brand preferences

3. **Purchase Timeline** (Lines 569-588)
   - Line chart showing purchases over time (monthly)
   - Requires "Date" column in customer data

4. **Product Feature Analysis** (Lines 590-630)
   - Shows distribution of selected features in new products
   - Special handling for UnitPrice (histogram)
   - Bar charts for categorical features

---

### **8. Welcome Screen (Lines 634-654)**

Displayed when no files are uploaded:
- Instructions for users
- Lists required files
- Notes that no external AI key is needed

---

## 📊 Data Files Explained

### **`synthetic_customer_history.csv`**
**Structure:**
- TransactionID, CustomerID, ProductID, Product, Date, UnitPrice, Quantity, Category, Brand
- Contains historical purchase transactions
- Each row = one transaction

**Example Row:**
```
T0001, CUST001, 0834333001, Derby Shoes, 2025-06-12, 49.99, 1, men_shoes_dressed, H&M
```

### **`hm_products_clean.csv`**
**Structure:**
- ProductID, Name, Category, Brand, UnitPrice, Color
- H&M shoe catalog
- Products available for recommendation

### **`sample_products.csv`**
**Structure:**
- Similar structure to hm_products_clean.csv
- Contains diverse products (electronics, accessories, home goods)
- Alternative product catalog for testing

---

## 🔬 How TF-IDF Recommendation Works

### **Conceptual Example:**

**Products:**
1. "Derby Shoes men_shoes_dressed H&M Black"
2. "Sneakers men_shoes_sneakers H&M White"
3. "Chelsea Boots men_shoes_boots H&M Black"

**Customer Purchased:**
- "Derby Shoes men_shoes_dressed H&M Black"
- "Chunky Derby Shoes men_shoes_dressed H&M Black"

**TF-IDF Process:**
1. **Vectorize Products**: Each product becomes a vector of word importance scores
2. **Create Customer Profile**: Average vectors of purchased products
   - Customer profile emphasizes: "Derby", "shoes", "dressed", "H&M", "Black"
3. **Compare**: Find products with similar word patterns
4. **Recommend**: Products with highest similarity scores

**Why it works:**
- Customers who buy "Derby Shoes" likely prefer similar formal footwear
- Algorithm finds products with overlapping features (category, brand, style)

---

## 🎯 Key Features

1. **No External AI Required**: Uses local scikit-learn library
2. **Interactive Dashboard**: Real-time analysis and visualization
3. **Data Validation**: Ensures data quality before processing
4. **Customizable**: Select which product features to analyze
5. **Comprehensive Analytics**: Multiple charts and metrics
6. **User-Friendly**: Clean UI with helpful tooltips

---

## 🚀 How to Use

1. **Upload Files**: 
   - Customer purchase history CSV
   - New product catalog CSV

2. **View Data Overview**: 
   - Check metrics and preview data

3. **Analyze Customer**:
   - Enter Customer ID
   - Click "Analyze Customer"

4. **Generate Recommendations**:
   - Select relevant product features
   - Click "Generate Recommendations"
   - View top 5 recommendations with scores

5. **Explore Analytics**:
   - View category preferences
   - Check brand loyalty
   - Analyze purchase timeline

---

## 📦 Dependencies (`requirements.txt`)

- **streamlit**: Web framework for dashboard
- **pandas**: Data manipulation
- **altair**: Charting library
- **python-dotenv**: Environment variable management
- **scikit-learn**: Machine learning (TF-IDF, cosine similarity)

---

## 💡 Technical Highlights

1. **Caching**: Uses `@st.cache_data` to avoid reloading data on every interaction
2. **Error Handling**: Try-except blocks prevent crashes
3. **Data Type Inference**: Automatically detects column types
4. **Encoding Handling**: Supports ISO-8859-1 encoding for international characters
5. **Responsive Design**: Uses Streamlit columns for flexible layouts
6. **Session State**: Manages user interactions across page refreshes

---

## 🎓 Presentation Points

### **What Makes This Special:**
- **Local AI**: No API costs, works offline
- **Explainable**: Shows similarity scores and explanations
- **Production-Ready**: Includes validation, error handling, and user feedback
- **Scalable**: Can handle large datasets with caching

### **Business Value:**
- Increases sales through personalized recommendations
- Improves customer experience
- Data-driven decision making
- No ongoing API costs

### **Technical Achievement:**
- Implements advanced ML technique (TF-IDF + cosine similarity)
- Full-stack application (frontend + backend logic)
- Professional UI/UX design
- Comprehensive data validation

---

## 🔧 Algorithm Complexity

- **Time Complexity**: O(n × m) where n = products, m = features
- **Space Complexity**: O(n × m) for TF-IDF matrix
- **Scalability**: Handles thousands of products efficiently

---

This dashboard demonstrates a complete end-to-end machine learning application for product recommendations, combining data science, web development, and user experience design.
