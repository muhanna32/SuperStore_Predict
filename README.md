# 🛒 Superstore Discount Prediction & Analysis

I developed a machine learning solution to analyze retail transaction data and predict customer discount rates. Below is a concise, visual summary of the steps I implemented in the Jupyter Notebook [superstore.ipynb](file:///c:/Users/Administrator/Desktop/projects/Discount%20Predict/superstore.ipynb) and the web interface in [app.py](file:///c:/Users/Administrator/Desktop/projects/Discount%20Predict/app.py).

---

## 📓 Notebook Walkthrough (`superstore.ipynb`)

### 1. Data Preparation
* **Load:** Imported `Sample - Superstore.csv` (encoded in `windows-1252`).
* **Clean:** Excluded non-predictive identifiers (`Row ID`, `Order ID`, `Customer ID`, `Customer Name`, `Country`, `Postal Code`, `Order Date`, `Ship Date`).
* **Audit:** Analyzed schemas, missing values, and descriptive statistics.

### 2. Visualizations & EDA
I generated the following plots to explore patterns and relationships:

| Analysis / Visual | Chart Type | Key Purpose |
| :--- | :--- | :--- |
| **Feature Correlation** | Annotated Heatmap | Evaluates relationships between Sales, Profit, and Discount |
| **Data Spread** | 3-Column Histograms | Inspects distribution and KDE skewness for numeric fields |
| **Geographic Sales** | Bar Charts | Ranks top 10 selling States and Cities |
| **Category Distribution** | Count Plot | Compares transaction volume of main Categories |
| **Sub-Category Spread** | Count Plot | Inspects volume across all 17 Sub-Categories |
| **Shipping Behavior** | Bar Chart | Computes average discount rates across Shipping Modes |
| **Customer Segments** | Count Plot | Shows distribution of Consumer, Corporate, and Home Office orders |
| **Product Keywords** | Word Cloud | Highlights common words in Product Names |
| **Sales Hierarchy** | Sunburst Chart | Visualizes Sales flow: Category $\rightarrow$ Sub-Category $\rightarrow$ Region |

### 3. Machine Learning Pipeline
* **Split:** Partitioned data using an 80/20 train-test split.
* **Pipeline Preprocessing (`ColumnTransformer`):**
  * **Numeric (`Sales`, `Quantity`, `Profit`):** Applied `StandardScaler`.
  * **Categorical (`Category`, `Sub-Category`, `Region`, `Segment`, `Ship Mode`):** Applied `OneHotEncoder(handle_unknown='ignore')`.
* **Model:** Fitted a `RandomForestRegressor` (100 estimators).
* **Metrics & Output:**
  * **Mean Squared Error (MSE):** `~0.0028`
  * **Root Mean Squared Error (RMSE):** `~0.0526`
  * **R-squared ($R^2$):** `~93.4%` (Explains variance in discount rates)
  * **Export:** Saved the model pipeline to `model.pkl`.

---

## 💻 Streamlit Web Application (`app.py`)

I built a premium web interface that imports the saved pipeline:
* **Custom Styling:** Google Fonts ('Inter') paired with smooth CSS cards and gradient elements.
* **Interactive Forms:** Sub-Category dropdown dynamically updates based on the selected Category.
* **Prediction Flow:** Packages user inputs, runs predictions via `model.pkl`, and clamps output to realistic boundaries (0% to 100%).
