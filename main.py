import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor


class HousePriceAnalyzer:
    def __init__(self, target_column):
        self.target_column = target_column
        self.model = None
        self.feature_names = None

    def load_data(self, file_path):
        self.df = pd.read_csv(file_path)
        print(f"\nLoaded dataset: {self.df.shape}")

    def _build_pipeline(self, X):
        numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
        categorical_features = X.select_dtypes(include=["object"]).columns

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        return ColumnTransformer([
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features)
        ])

    def train(self):
        X = self.df.drop(columns=[self.target_column])
        y = self.df[self.target_column]

        preprocessor = self._build_pipeline(X)

        self.model = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=150, random_state=42))
        ])

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)

        print("\n📊 Model Performance:")
        print(f"MAE:  {mean_absolute_error(y_test, preds):,.2f}")
        print(f"RMSE: {np.sqrt(mean_squared_error(y_test, preds)):,.2f}")
        print(f"R²:   {r2_score(y_test, preds):.4f}")

    def predict_manual(self):
        print("\nEnter house details:")

        sample = {}
        for col in self.df.columns:
            if col == self.target_column:
                continue

            value = input(f"{col}: ")

            # try converting to float if numeric
            try:
                value = float(value)
            except:
                pass

            sample[col] = value

        df_input = pd.DataFrame([sample])
        prediction = self.model.predict(df_input)[0]

        print(f"\n🏠 Estimated Price: ${prediction:,.2f}")

    def save_model(self):
        joblib.dump(self.model, "model.joblib")
        print("Model saved!")

    def load_model(self):
        self.model = joblib.load("model.joblib")
        print("Model loaded!")


# ---------------- CLI MENU ----------------

def main():
    print("🏠 The MontyHouse Price Analyzer")

    target = input("Enter target column (e.g., SalePrice): ")
    analyzer = HousePriceAnalyzer(target)

    while True:
        print("\nOptions:")
        print("1. Load CSV")
        print("2. Train Model")
        print("3. Predict (manual input)")
        print("4. Save Model")
        print("5. Load Model")
        print("6. Exit")

        choice = input("Choose an option: ")

        if choice == "1":
            path = input("Enter CSV file path: ")
            analyzer.load_data(path)

        elif choice == "2":
            analyzer.train()

        elif choice == "3":
            analyzer.predict_manual()

        elif choice == "4":
            analyzer.save_model()

        elif choice == "5":
            analyzer.load_model()

        elif choice == "6":
            print("Goodbye!")
            break

        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()