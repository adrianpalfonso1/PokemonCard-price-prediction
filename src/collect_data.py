import pandas as pd
import requests
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage , AnnotationBbox
from PIL import Image
from io import BytesIO
from pathlib import Path

#Brukeren sender en forespørsel om spesifikt pokemon-kort, tar inn både navn, set og variant
#Bør implementers en søke mekansime slik at brukeren får opp bilde av koret.
def get_card(card_name, pkmn_set):

    url = "https://pokemon.cardcorpus.com/v1/sets/english.json"

    response = requests.get(url)
    response.raise_for_status()

    data = response.json()
    df = pd.DataFrame(data["sets"])

    matching_set = df[
        df["name"].str.lower() == pkmn_set.lower()
    ]

    if matching_set.empty:
        raise ValueError("Pokemon set not found")

    set_id = matching_set["id"].iloc[0]

    url = f"https://pokemon.cardcorpus.com/v1/sets/{set_id}.json"

    response = requests.get(url)
    response.raise_for_status()

    data = response.json()
    df = pd.DataFrame(data["cards"])

    matching_card = df[
        df["name"].str.lower() == card_name.lower()
    ].reset_index(drop=True)

    if matching_card.empty:
        raise ValueError("Card not found")
    elif len(matching_card) == 1:
        selected_card = matching_card.iloc[0]
    else:
        print(matching_card[["name", "rarity", "id"]])

        choice = int(input("Select rarity: "))

        selected_card = matching_card.iloc[choice]

    card_id = selected_card["id"]

    variant = selected_card["picture"]["front"]["of"]["id"]

    image_id = selected_card["picture"]["front"]["image"]

    image_url =  f"https://img.cardcorpus.com/s1/480/{image_id}.avif"

    rarity = selected_card["rarity"]

    artists = selected_card["artists"]
    artist = artists[0]["name"]

    catData = {
        "rarity" : rarity,
        "artist" : artist,
        "image_url": image_url
    }

    return set_id, card_id, image_url, variant, catData


#Henter pris historikken fra Cardcorpus.com/ 
def get_price_history(set_id, card_id):

    url = f"https://prices.cardcorpus.com/history/{set_id}/{card_id}.json"

    response = requests.get(url)
    response.raise_for_status()

    return response.json()


#Lager dataFrame
def create_dataFrame(data, variant, catData):
    df = pd.DataFrame({
        "date" : pd.to_datetime(data["days"]),
        "cardmarket" : data["copies"][variant]["cardmarket"],
        "tcgplayer": data["copies"][variant]["tcgplayer"]
        })

    df["rarity"] = catData["rarity"]
    df["artist"] = catData["artist"]
    df["image_url"] = catData["image_url"]
    df["variant"] = variant

    return df
    
#Visualisering (skal legge til visualisering i jupyternotebook)
def get_cardImage(image_url):

    response = requests.get(image_url)
    response.raise_for_status()

    image = Image.open(BytesIO(response.content))

    return image

def save_raw_data(card_name, set_name):
    set_id, card_id, image_url, variant, catData = get_card(
        card_name, set_name
    )

    history = get_price_history(set_id, card_id)

    df = create_dataFrame(history, variant, catData)

    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    file_path = raw_dir / f"{card_name}_{set_name}_{card_id}_price_history.csv"

    df.to_csv(file_path, index=False)

    return file_path

def plot_price_history(df, image):

    fig, ax = plt.subplots(figsize=(12,6))

    ax.plot(df["date"], df["tcgplayer"], label="TCGplayer")

    card_iamge = OffsetImage(image, zoom=0.2)

    annotion = AnnotationBbox(
        card_iamge,
        (0.98, 0.95),
        xycoords="axes fraction",
        box_alignment=(1,1),
        frameon=False
    )

    ax.add_artist(annotion)

    ax.set_xlabel("Dates")
    ax.set_ylabel("Price (USD)")
    ax.set_title("Pokemon Card Price History (USD)")

    ax.legend(loc="upper left")
    ax.grid()
    ax.patch.set_facecolor("#242B38")
    ax.set_facecolor("#242B38")

    ax.plot(
        df["date"],
        df["tcgplayer"],
        color = "#00D4FF",
        linewidth=2,
        label="TCGplayer"
    )

    plt.show()

def main():

    card_name = "pikachu ex"
    set_name = "surging sparks"

    save_raw_data(card_name, set_name)

if __name__ == "__main__":
    main()
