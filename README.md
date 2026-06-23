# 🛒 Superstore Discount Prediction & Analysis

This project performs detailed exploratory data analysis (EDA) and builds a machine learning pipeline to predict transaction discount rates using the **Sample - Superstore** dataset. 

The core analysis and modeling are conducted in the Jupyter Notebook [superstore.ipynb](file:///c:/Users/Administrator/Desktop/projects/Discount%20Predict/superstore.ipynb), and a polished web interface is implemented in [app.py](file:///c:/Users/Administrator/Desktop/projects/Discount%20Predict/app.py).

---

## 📓 Notebook Analysis & Modeling Steps (`superstore.ipynb`)

Below is the step-by-step walkthrough of the data preparation, visualizations, and machine learning components I implemented in the notebook:

### 1. Data Preparation & Exploration
* **Libraries Setup:** I configured the python libraries (`pandas`, `numpy`, `matplotlib`, `seaborn`, `wordcloud`, `plotly.express`, `scikit-learn`, `pickle`) and customized the aesthetic theme with standard whitegrid styles (`sns.set_theme(style="whitegrid")`).
* **Data Load:** I read the raw retail transactions from `Sample - Superstore.csv` utilizing the `windows-1252` character encoding.
* **Feature Cleaning:** I dropped metadata and identifiers that do not contribute to generalization to prevent noise:
  * `Row ID`
  * `Order ID`
  * `Customer ID`
  * `Customer Name`
  * `Country`
  * `Postal Code`
  * `Order Date`
  * `Ship Date`
* **Data Auditing:** I inspected non-null record counts, column data types (`float64`, `int64`, `object`), and basic statistical summaries (means, standard deviations, range bounds, and quantiles).

### 2. Exploratory Data Analysis (EDA) & Data Visualizations
* **Correlation Heatmap:** I evaluated the Pearson correlation coefficient between `Sales`, `Profit`, and `Discount`, plotting a color-coded heatmap with annotations (`sns.heatmap`) using a `'coolwarm'` colormap.
* **Distribution Subplots:** I generated three side-by-side distribution plots (`sns.histplot`) with Kernel Density Estimate (KDE) lines to inspect data spread:
  * **Sales Distribution:** Visualized in blue.
  * **Profit Distribution:** Visualized in green.
  * **Discount Distribution:** Visualized in red.
* **Top States Ranking:** I plotted a horizontal bar chart (`sns.barplot`) detailing the top 10 states by total sales using the `'viridis'` palette.
* **Top Cities Ranking:** I plotted a horizontal bar chart (`sns.barplot`) showing the top 10 cities by total sales using the `'mako'` palette.
* **Category Distribution:** I generated a count plot (`sns.countplot`) mapping the frequency of the primary categories (`Furniture`, `Office Supplies`, `Technology`) sorted by volume using the `'Set2'` palette.
* **Sub-Category breakdown:** I created a horizontal count plot (`sns.countplot`) listing the distribution across the 17 product sub-categories using the `'Set3'` palette.
* **Ship Mode Analysis:** I calculated average discount rates grouped by Shipping Modes and visualized the relationships using a pastel bar chart (`sns.barplot`).
* **Customer Segment Count:** I visualized the transaction counts across the different segments (`Consumer`, `Corporate`, `Home Office`) using a `'coolwarm'` count plot.
* **Product Word Cloud:** I consolidated all unique product names into a text body and generated a `WordCloud` using a `'viridis'` color map to identify keywords such as "Staples", "Easy", "Telephone", and "Folder".
* **Interactive Sunburst Hierarchy:** I built an interactive, hierarchical Sunburst plot (`px.sunburst`) displaying sales contribution grouped by **Category** $\rightarrow$ **Sub-Category** $\rightarrow$ **Region**.

### 3. Pipeline Architecture & Model Training
* **Feature & Target Definition:** I selected predictor features and the target label:
  * **Features ($X$):** `Sales`, `Quantity`, `Profit`, `Category`, `Sub-Category`, `Region`, `Segment`, `Ship Mode`
  * **Target ($y$):** `Discount`
* **Train-Test Split:** I partitioned the dataset using an 80/20 train/test split.
* **Column Transformer Pipeline:** I setup a preprocessing layer using `ColumnTransformer` to handle inputs:
  * **Numerical Columns** (`Sales`, `Quantity`, `Profit`) scaled via `StandardScaler`.
  * **Categorical Columns** (`Category`, `Sub-Category`, `Region`, `Segment`, `Ship Mode`) encoded using `OneHotEncoder` with `handle_unknown='ignore'` to handle novel classes.
* **Model Selection:** I initialized a `RandomForestRegressor` with 100 decision trees.
* **Pipeline Integration:** I created a complete `Pipeline` coupling the preprocessing step directly to the regressor model.
* **Model Fitting:** I trained the model pipeline on the training split.
* **Performance Evaluation:** I evaluated metrics on the test partition:
  * **Mean Squared Error (MSE):** ~0.0028
  * **Root Mean Squared Error (RMSE):** ~0.0526
  * **R-squared ($R^2$) Score:** ~0.9344 (explaining ~93.4% of the target variance)
* **Model Serialization:** I exported the trained pipeline to `model.pkl` using python's `pickle` library.

---

## 💻 Streamlit Web Application (`app.py`)

I developed a clean, interactive user interface to leverage the trained model:
* **Custom Design System:** I styled the app with clean Google Font typography ('Inter') and custom CSS cards, hover states, and dynamic gradient elements.
* **Contextual Form Filtering:** I configured the Sub-Category dropdown option list to update dynamically to show only options belonging to the chosen Category.
* **Prediction Service:** I designed the app to receive inputs, structure them into a matching single-row Pandas DataFrame, perform predictions using the loaded `model.pkl` pipeline, and ensure outputs are correctly formatted as percentages bounded between 0% and 100%.
