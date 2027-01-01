#Libraries
import pandas as pd
from pathlib import Path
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

def save_processed_data(raw_path, horizon=30):

    df = load_data(raw_path)

    df = clean_data(df)
    df = create_features(df)
    df = create_targest(df, horizon)

    processed_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    filename = Path(raw_path).stem.replace(
        "price_history", "processed_data"
    )

    processed_path = processed_dir / f"{filename}.csv"

    df.to_csv(processed_path, index=False)

    return processed_path

def main():

    save_processed_data("data/raw/pikachu ex_surging sparks_219_price_history.csv")

if __name__ == "__main__":
    main()


