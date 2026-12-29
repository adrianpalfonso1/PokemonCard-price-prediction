import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import OffsetImage, AnnotationBbox 
import seaborn as sns

def plot_predictions(y, y_pred, image, observation=0):

    days = np.arange(1, y.shape[1] + 1)

    real = y.iloc[observation]
    predicted = y_pred[observation]

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(days, real, label = "Actual price")
    ax.plot(days, predicted, label= "Predicted price")

    # Pokemon card image
    card_image = OffsetImage(image, zoom=0.2)

    annotation = AnnotationBbox(
        card_image,
        (0.98, 0.95),
        xycoords="axes fraction",
        box_alignment=(1, 1),
        frameon=False
    )

    ax.add_artist(annotation)
    ax.legend(loc="upper left")
    ax.grid()
    ax.set_xlabel("Days")
    ax.set_ylabel("Price (USD)")
    ax.set_title("30-day price prediction")

    ax.legend()
    ax.grid()

    return fig, ax 

def plot_learning_curve(samples, train_errors, val_errors):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(samples, train_errors, label="Training MAE")
    ax.plot(samples, val_errors, label="Validation MAE")

    ax.set_xlabel("Numbers of samples")
    ax.set_ylabel("MAE (USD)")
    ax.set_title("Learning curve")

    ax.legend()
    ax.grid(alpha=0.3)

    return fig, ax

def plot_correlation_matrix(X_train):
    correlation = X_train.corr()

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=1,
        vmax=1
    )

    plt.show()

    return





                     