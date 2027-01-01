import pandas as pd

def predict_future(model, df):

    features = model.feature_names_in_

    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    latest = df.dropna(subset=features).iloc[[-1]]

    X_latest = latest[features]

    y_pred = model.predict(X_latest)[0]

    dates = pd.date_range(
        start=latest["date"].iloc[0] + pd.Timedelta(days=1),
        periods=len(y_pred),
        freq="D"
    )

    predictions = pd.DataFrame({
        "date": dates,
        "predicted_price": y_pred
    })

    return predictions