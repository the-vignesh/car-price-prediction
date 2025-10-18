# 🚗 Car Price Prediction using Linear Regression
# Author: Vignesh V
# Project: Essentials of Data Science

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

print("✅ Program started... loading dataset...")

# Step 2: Load Dataset
df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")

print("\n📊 First 5 rows of the dataset:")
print(df.head())

# Step 3: Check for Missing Values
print("\n🔍 Missing values in each column:")
print(df.isnull().sum())

# Step 4: Clean and Preprocess Data
df.drop_duplicates(inplace=True)
df = df.drop('name', axis=1)

# Convert categorical variables into numeric using one-hot encoding
df = pd.get_dummies(df, drop_first=True)

# Step 5: Correlation Heatmap
print("\n📈 Generating correlation heatmap...")
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# Step 6: Split Data into Features and Target
X = df.drop('selling_price', axis=1)
y = df['selling_price']

# Step 7: Split into Training and Testing Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 8: Train Linear Regression Model
print("\n⚙️ Training Linear Regression Model...")
model = LinearRegression()
model.fit(X_train, y_train)

# Step 9: Make Predictions
y_pred = model.predict(X_test)

# Step 10: Evaluate Model
print("\n📊 Model Evaluation Results:")
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

# Step 11: Plot Actual vs Predicted Prices
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.5)
plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Car Prices")
plt.show()

print("\n✅ Program completed successfully!")

# Step 12: Interactive Car Price Prediction
print("\n🚗 Let's predict the selling price of a car based on your inputs!")

# Get input from user
year = int(input("Enter year of manufacture (e.g., 2017): "))
km_driven = int(input("Enter total kilometers driven: "))
fuel = input("Enter fuel type (Petrol/Diesel/CNG/LPG/Electric): ")
seller_type = input("Enter seller type (Individual/Dealer/Trustmark Dealer): ")
transmission = input("Enter transmission type (Manual/Automatic): ")
owner = input("Enter owner type (First Owner/Second Owner/Third Owner/Fourth & Above Owner/Test Drive Car): ")

# Create a sample input dictionary
input_dict = {
    'year': year,
    'km_driven': km_driven,
    'fuel_' + fuel: 1,
    'seller_type_' + seller_type: 1,
    'transmission_' + transmission: 1,
    'owner_' + owner: 1
}

# Create DataFrame matching model columns
input_df = pd.DataFrame([input_dict])
for col in X.columns:
    if col not in input_df.columns:
        input_df[col] = 0  # fill missing columns

input_df = input_df[X.columns]

predicted_price = model.predict(input_df)[0]
print(f"\n💰 Estimated Selling Price: ₹{predicted_price:,.2f}")
