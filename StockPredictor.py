import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression

class StockPredictor:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.model = LinearRegression()
    
    def generate_sample_data(self, days=100):
        # Generate synthetic stock data
        np.random.seed(42)
        dates = pd.date_range(start='2024-01-01', periods=days)
        trend = np.linspace(100, 150, days)
        noise = np.random.normal(0, 5, days)
        prices = trend + noise
        
        df = pd.DataFrame({
            'Date': dates,
            'Price': prices
        })
        return df
    
    def prepare_data(self, df, lookback=5):
        prices = df['Price'].values.reshape(-1, 1)
        scaled_prices = self.scaler.fit_transform(prices)
        
        X, y = [], []
        for i in range(lookback, len(scaled_prices)):
            X.append(scaled_prices[i-lookback:i, 0])
            y.append(scaled_prices[i, 0])
        
        X = np.array(X)
        y = np.array(y)
        
        split = int(0.8 * len(X))
        return X[:split], X[split:], y[:split], y[split:]
    
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        print("Model trained successfully!")
    
    def predict(self, X_test):
        predictions = self.model.predict(X_test)
        return self.scaler.inverse_transform(predictions.reshape(-1, 1))
    
    def visualize(self, actual, predicted):
        plt.figure(figsize=(12, 6))
        plt.plot(actual, label='Actual Prices', color='blue')
        plt.plot(predicted, label='Predicted Prices', color='red', linestyle='--')
        plt.xlabel('Days')
        plt.ylabel('Stock Price')
        plt.title('Stock Price Prediction')
        plt.legend()
        plt.grid(True)
        plt.show()


predictor = StockPredictor()
df = predictor.generate_sample_data(100)

X_train, X_test, y_train, y_test = predictor.prepare_data(df)
predictor.train(X_train, y_train)

predictions = predictor.predict(X_test)
actual = predictor.scaler.inverse_transform(y_test.reshape(-1, 1))

predictor.visualize(actual, predictions)

print(f"\nSample Predictions:")
for i in range(5):
    print(f"Actual: ${actual[i][0]:.2f}, Predicted: ${predictions[i][0]:.2f}")
