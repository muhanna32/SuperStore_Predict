# 🛒 Superstore Discount Prediction

A Machine Learning project that analyzes the **Sample - Superstore** dataset and predicts the **discount percentage** applied to sales using a **Random Forest Regressor** built inside a scikit-learn `Pipeline`. Includes a full EDA notebook and a Streamlit web app for live predictions.

---

## 📂 Project Structure

```
├── Sample - Superstore.csv   # Dataset (9,994 retail transactions)
├── superstore.ipynb           # Full EDA + Model training notebook
├── model.pkl                  # Trained scikit-learn Pipeline
├── app.py                     # Streamlit web interface
└── README.md
```

---

## 📓 Notebook Walkthrough (`superstore.ipynb`)

| Step | Title | Description |
|------|-------|-------------|
| 1 | **Libraries** | Import pandas, numpy, matplotlib, seaborn, wordcloud, plotly, scikit-learn |
| 2 | **Read Data** | Load `Sample - Superstore.csv` |
| 3 | **Remove Extra Columns** | Drop irrelevant columns (Row ID, Order ID, Customer ID, etc.) |
| 4 | **Data Info** | Inspect schema, data types, and summary statistics |
| 7 | **Sales \| Profit \| Discount \| EDA** | Correlation heatmap and distribution plots |
| 8 | **Top 10 States by Sales** | Bar chart of highest-selling states |
| 9 | **Top 10 Cities by Sales** | Bar chart of highest-selling cities |
| 10 | **Count of Category** | Distribution of Furniture, Office Supplies, Technology |
| 11 | **Count of Sub-Category** | Distribution across 17 sub-categories |
| 12 | **Average of Ship Mode** | Average discount/sales/profit by shipping method |
| 13 | **Count of Segment** | Distribution of Consumer, Corporate, Home Office |
| 14 | **Words Cloud of Product** | Word cloud visualization of product names |
| 15 | **Sunburst** | Interactive hierarchical chart (Category → Sub-Category → Region) |
| 16 | **Build Model in Pipeline** | Train a `RandomForestRegressor` inside a `sklearn.pipeline.Pipeline` |

---

## 🤖 Model Details

- **Algorithm:** Random Forest Regressor (100 estimators)
- **Pipeline:** `ColumnTransformer` (StandardScaler for numeric + OneHotEncoder for categorical) → `RandomForestRegressor`
- **Target:** `Discount` (0.0 – 0.8)
- **Features:**

| Feature | Type |
|---------|------|
| Sales | Float |
| Profit | Float |
| Quantity | Integer |
| Category | Categorical |
| Sub-Category | Categorical |
| Region | Categorical |
| Segment | Categorical |
| Ship Mode | Categorical |

---

## 🚀 Streamlit Web App

A clean UI that loads `model.pkl` and lets users input sale details to get a predicted discount.

**Run it:**

```bash
pip install streamlit
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## ⚙️ Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
wordcloud
plotly
streamlit
```

Install all at once:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn wordcloud plotly streamlit
```
