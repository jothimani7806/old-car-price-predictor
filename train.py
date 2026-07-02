import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

# 1. Load the local dataset
df = pd.read_csv('used_car_price_prediction_dataset_1500.csv')

# 2. Convert text columns to numbers (exactly like your notebook)
categorical_cols = ['Brand', 'Model', 'Fuel_Type', 'Transmission', 'Owner']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# 3. Separate features and target
X = df_encoded.drop(columns=['Selling_Price'])
y = df_encoded['Selling_Price']

# 4. Train the model
model = LinearRegression()
model.fit(X, y)

# 5. Save fresh, perfectly compatible pickle files
with open('linear_regression_model.pkl', 'wb') as model_file:
    pickle.dump(model, model_file)

with open('model_columns.pkl', 'wb') as columns_file:
    pickle.dump(list(X.columns), columns_file)

print("✅ Fresh local model and columns saved successfully with no version mismatches!")