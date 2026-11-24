import numpy as np
import joblib
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow import keras

import cacao_utils
from cacao_utils import NOMS_CLASSES, IMG

# Les couches personnalisées doivent être connues de Keras avant le chargement du réseau
from cacao_couches import EspacesCouleur, LuminositeAleatoire, PositionApprise, ANFIS  # noqa: F401

st.set_page_config(page_title="Classification des fèves de cacao", layout="wide")
st.title("Classification des fèves de cacao en 3 catégories")


@st.cache_resource
def charger_modeles():
    return keras.models.load_model("modeles/modele_final_DL.keras"), joblib.load("modeles/modele_final_ML.joblib")


reseau, ml = charger_modeles()
modele_choisi = st.sidebar.radio("Modèle de prédiction", ["Réseau de neurones", "Machine Learning (caractéristiques)"])
fichier = st.file_uploader("Charger une image de fève (jpg, png)", type=["jpg", "jpeg", "png"])

if fichier is not None:
    image = Image.open(fichier).convert("RGB")
    img01 = np.asarray(image.resize((IMG, IMG))).astype("float32") / 255.0
    if modele_choisi == "Réseau de neurones":
        proba = reseau.predict(img01[None], verbose=0)[0]
    else:
        v = cacao_utils.vecteur_caracteristiques(img01, ml["espaces"], ml["caracteristiques"])
        proba = ml["modele"].predict_proba(v[None])[0]

    esp = cacao_utils.convertir_espaces(img01)
    c1, c2 = st.columns([1, 2])
    c1.image(image, caption="Image chargée", width=240)
    classe = int(np.argmax(proba))
    c1.success(f"Catégorie prédite : {NOMS_CLASSES[classe]} (probabilité {proba[classe]:.1%})")
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(NOMS_CLASSES, proba, color=["#4c72b0", "#dd8452", "#55a868"]); ax.set_ylim(0, 1); ax.set_ylabel("Probabilité")
    for i, p in enumerate(proba): ax.text(i, p + 0.02, f"{p:.2f}", ha="center")
    c2.pyplot(fig)

    st.subheader("Conversions d'espaces de couleur")
    colonnes = st.columns(9)
    noms = [("RGB", "R", 0), ("RGB", "G", 1), ("RGB", "B", 2), ("HSV", "H", 0), ("HSV", "S", 1), ("HSV", "V", 2), ("LAB", "L*", 0), ("LAB", "a*", 1), ("LAB", "b*", 2)]
    for col, (e, nom, k) in zip(colonnes, noms):
        canal = esp[e][..., k]
        canal = (canal - canal.min()) / (canal.max() - canal.min() + 1e-9)
        col.image(canal, caption=f"{e} : {nom}", clamp=True, use_container_width=True)
