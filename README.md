# 🚗 Car Price Prediction using Linear Regression

This project uses **Python** and **Linear Regression** to predict the prices of used cars based on various features such as year, present price, kilometers driven, fuel type, and seller type. The dataset is sourced from **Car Dekho (Kaggle)**.

---

## 📊 Dataset

**Source:** [CarDekho - Used Car Details Dataset (Kaggle)](https://www.kaggle.com/datasets/avikasliwal/used-cars-price-prediction)

**File Used:** `CAR DETAILS FROM CAR DEKHO.csv`

### Key Columns:
- `name` — Car model name  
- `year` — Year of manufacture  
- `selling_price` — Price the car is being sold for  
- `km_driven` — Total kilometers driven  
- `fuel` — Type of fuel (Petrol/Diesel/CNG)  
- `seller_type` — Individual or Dealer  
- `transmission` — Manual or Automatic  
- `owner` — Number of previous owners  

---

## 🧠 Model Used

We use **Linear Regression** from `scikit-learn` to model the relationship between car features and price.

### Steps:
1. Load and clean the dataset  
2. Convert categorical variables using `LabelEncoder`  
3. Split data into **training** and **testing** sets  
4. Train a **Linear Regression** model  
5. Predict car prices  
6. Visualize actual vs predicted prices using Matplotlib  

---

## 📈 Visualization

The project generates the following graphs:
- **Distribution of Selling Price**
- **Actual vs Predicted Prices Scatter Plot**
- **Correlation Heatmap**

These help understand the data trends and model accuracy visually.

---

## 🧰 Requirements

To run this project, install dependencies using:

```bash
pip install pandas numpy matplotlib scikit-learn seaborn
