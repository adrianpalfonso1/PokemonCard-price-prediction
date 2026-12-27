from preprocessing import load_data
from preprocessing import split_data
from preprocessing import separate_features_targets
from evaluate import evaluate_model
from visualization import plot_predictions
from collect_data import get_cardImage

from sklearn.linear_model import LinearRegression

import matplotlib.pyplot as plt

file_path = "data/processed/dragapult_processed_data.csv"

def train_model_LinearRegression(X_train, y_train):

    model = LinearRegression()

    model.fit(X_train, y_train)

    return model 

def main():
    
    df = load_data(file_path)

    train, val, test = split_data(df)

    X_train, y_train = separate_features_targets(train)
    X_val, y_val = separate_features_targets(val)

    model = train_model_LinearRegression(X_train, y_train)

    y_pred = model.predict(X_val)

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)
    print("y_pred:", y_pred.shape)

    results = evaluate_model(y_val, y_pred)

    for metric, value in results.items():
        print(f"{metric}: {value}")


    image_url = df["image_url"].iloc[0]
    image = get_cardImage(image_url)


    plot_predictions(y_val, y_pred, image, observation=0)
    plt.show()

if __name__ == "__main__":
    main()


    