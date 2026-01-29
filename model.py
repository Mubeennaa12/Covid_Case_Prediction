import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


def prepare_country_data(df, country):
    country_df = df[df["Country/Region"] == country]

    if country_df.empty:
        raise ValueError(f"Country '{country}' not found in dataset.")

    cases_series = country_df.iloc[:, 4:].sum()
    cases = cases_series.values.reshape(-1, 1)

    X = np.arange(len(cases)).reshape(-1, 1)
    y = cases

    return X, y, cases_series


def train_model(df, country):
    X, y, cases_series = prepare_country_data(df, country)

    model = LinearRegression()
    model.fit(X, y)

    return model, X, y, cases_series


def predict_future(model, history_length, future_days):
    future_X = np.arange(history_length, history_length + future_days).reshape(-1, 1)
    predictions = model.predict(future_X)

    return predictions.flatten()


def evaluate_model(model, X, y):
    preds = model.predict(X)

    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))

    return {
        "MAE": float(mae),
        "RMSE": float(rmse)
    }
