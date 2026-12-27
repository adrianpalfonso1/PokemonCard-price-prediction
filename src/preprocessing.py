#Libraries
import pandas as pd
from sklearn.model_selection import train_test_split


#Datasettet
def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

#Håndtering av duplicates
def clean_data(df):

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df = df.drop_duplicates(subset=["date"])
    df = df.reset_index(drop=True)

    return df

#Lag Features (kun nummeriske features)
def create_features(df):

    df = df.copy()

    price = df["tcgplayer"]

    #Prisen for en dag siden, uke og måned siden.
    df["yesterday"] = price.shift(1)
    df["week"] = price.shift(7)
    df["month"] = price.shift(30)

    #Tar gjennomsnitt pris fra de siste 7 og 30 dagene.
    df["MA_7"] = price.rolling(7).mean()
    df["MA_30"] = price.rolling(30).mean()

    #Prosentvis endring de siste 7 og 30 dagene.
    df["return_7"] = price.pct_change(7, fill_method=None)
    df["return_30"] = price.pct_change(30, fill_method=None)

    #Standardavvik
    df["volatility_30d"] = price.pct_change(fill_method=None).rolling(30).std()

    return df

#Targets
def create_targest(df, horizon=30):

    df = df.copy()
    price = df["tcgplayer"]

    for day in range(1, horizon + 1):
        
        df[f"targets_{day}"] = price.shift(-day)

    return df 

#Split data
def split_data(df, horizon=30):
    train_val, test = train_test_split(
        df,
        test_size=0.15,
        shuffle=False
    )

    train, val = train_test_split(
        train_val,
        test_size=0.15/0.85,
        shuffle=False
    )

    train = train.iloc[: -horizon].copy()
    val = val.iloc[: -horizon].copy()

    return train, val, test 


#Features og targets
def separate_features_targets(df, horizon=30):

    features = [
        "tcgplayer",
        "yesterday",
        "week",
        "month",
        "MA_7",
        "MA_30",
        "return_7",
        "return_30",
        "volatility_30d"
    ]

    targets = [
        f"targets_{day}" for day in range(1, horizon + 1)
    ]

    df = df.dropna(subset=features + targets)

    X = df[features]
    y = df[targets]

    return X, y

def main():

    file_path = "data/raw/dragapult ex_twilight masquerade_price_history.csv"

    df = load_data(file_path)

    df = clean_data(df)
    df = create_features(df)
    df = create_targest(df, horizon=30)

    df.to_csv(
        "data/processed/dragapult_processed_data.csv",
        index=False
    )

    #Sjekk
    print(df.tail(7))
    print(df.isna().sum())

if __name__ == "__main__":
    main()


