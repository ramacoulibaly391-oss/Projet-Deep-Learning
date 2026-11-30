"""Application de classification des fèves de cacao – Projet 2, Master 2 Data Science et IA (UFHB).

Lancement (depuis le dossier du projet) :  streamlit run app_streamlit.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

import cacao_couches  # noqa: F401  (enregistre les couches personnalisées avant le chargement du réseau)
import cacao_utils
from cacao_utils import IMG, NOMS_CLASSES

DOSSIER = Path(__file__).resolve().parent
RES_PRE = 48                       # taille d'entrée de ResNet50 dans l'étude
SEUIL_CONFIANCE = 0.60
COULEURS = ["#A0522D", "#5B4B8A", "#E0A030"]          # brun, violet, orangé : teintes des trois catégories
DESCRIPTIONS = [
    ("Category 1", "Fèves brunes à violacées, la classe la plus nombreuse (42,9 %). Aspect hétérogène, des fèves pâles aux fèves très sombres."),
    ("Category 2", "Fèves brunes à violacées, en moyenne plus sombres, avec parfois des reflets bleutés (37,5 %). Proche de la Category 1."),
    ("Category 3", "Fèves claires, orangées ou beiges, à surface plus lisse (19,6 %). La catégorie la plus facile à reconnaître."),
]

st.set_page_config(page_title="Classification des fèves de cacao", page_icon="🫘", layout="wide")

st.markdown("""
<style>
#MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #2B1B12 0%, #5A2E14 55%, #8A4B22 100%); color: #fff; border-radius: 18px; padding: 28px 34px; margin-bottom: 18px;
       box-shadow: 0 6px 22px rgba(43,27,18,.25);}
.hero h1 {margin: 0 0 6px 0; font-size: 2.05rem; color: #fff; line-height: 1.2;}
.hero p {margin: 0; color: #EAD9C8; font-size: 1.02rem;}
.chips {margin-top: 14px;} .chip {display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); color: #fff;
        border-radius: 999px; padding: 4px 13px; margin: 0 8px 6px 0; font-size: .85rem;}
.card {background: #fff; border: 1px solid #E8DACB; border-radius: 16px; padding: 18px 20px; box-shadow: 0 2px 10px rgba(43,27,18,.06); min-height: 330px;}
.card h4 {margin: 0 0 10px 0; color: #5A2E14; font-size: 1.02rem; letter-spacing: .2px;}
.badge {display: inline-block; color: #fff; font-weight: 700; font-size: 1.5rem; padding: 6px 18px; border-radius: 12px; margin: 2px 0 6px 0;}
.conf {color: #6B5A4E; font-size: .95rem; margin-bottom: 10px;}
.barrow {display: flex; align-items: center; margin: 7px 0; font-size: .92rem; color: #2B1B12;}
.barlabel {width: 92px; flex: none;} .bartrack {flex: 1; background: #EFE5DA; border-radius: 8px; height: 17px; overflow: hidden;}
.barfill {height: 100%; border-radius: 8px;} .barval {width: 62px; text-align: right; flex: none; font-variant-numeric: tabular-nums; font-weight: 600;}
.verdict {border-radius: 14px; padding: 14px 18px; margin: 14px 0; font-size: 1.02rem;}
.ok {background: #E7F3E4; border: 1px solid #B9DDB1; color: #1F4D1A;} .ko {background: #FFF1DC; border: 1px solid #F0D096; color: #6B4300;}
.warn {background: #FFF1DC; border: 1px solid #F0D096; color: #6B4300; border-radius: 10px; padding: 8px 12px; font-size: .9rem; margin-top: 8px;}
.desc {border-left: 6px solid; padding: 8px 14px; margin: 8px 0; background: #fff; border-radius: 0 10px 10px 0; font-size: .93rem;}
.legend {color: #7A685B; font-size: .85rem; margin-top: 4px;}
div[data-testid="stTabs"] button {font-size: 1rem; font-weight: 600;}
div[data-testid="stImage"] img {border-radius: 12px;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- modèles
def construire_resnet50():
    """ResNet50 d'inférence : même architecture que M2 du notebook (sans l'augmentation, inactive en prédiction)."""
    entree = keras.Input((IMG, IMG, 3))
    x = layers.Resizing(RES_PRE, RES_PRE)(entree)
    x = layers.Lambda(lambda t: keras.applications.resnet50.preprocess_input(t * 255.0), output_shape=(RES_PRE, RES_PRE, 3))(x)
    base = keras.applications.ResNet50(include_top=False, weights=None, input_shape=(RES_PRE, RES_PRE, 3))
    x = layers.GlobalAveragePooling2D()(base(x))
    d1, d2 = layers.Dense(32, activation="relu"), layers.Dense(3, activation="softmax")
    return keras.Model(entree, d2(d1(x)), name="ResNet50"), base, [d1, d2]


@st.cache_resource(show_spinner="Chargement des modèles…")
def charger_modeles():
    ml_chemin = DOSSIER / "modeles" / "modele_final_ML.joblib"
    if not ml_chemin.exists():
        return None
    ml = joblib.load(ml_chemin)
    reseaux = {}
    r50 = DOSSIER / "modeles" / "modele_final_ResNet50.joblib"
    if r50.exists():
        poids = joblib.load(r50)
        modele, base, denses = construire_resnet50()
        base.set_weights([w.astype("float32") for w in poids["base"]])
        k = 0
        for d in denses:
            n = len(d.get_weights()); d.set_weights([w.astype("float32") for w in poids["tete"][k:k + n]]); k += n
        reseaux["ResNet50 (réseau pré-entraîné)"] = modele
    m8 = DOSSIER / "modeles" / "M8_graine42.keras"
    if m8.exists():
        reseaux["M8 CNN-Transformer-ANFIS (réseau neuro-flou)"] = keras.models.load_model(m8)
    return ml, reseaux


def vecteur_ml(img01, ml):
    return cacao_utils.vecteur_caracteristiques(img01, ml["espaces"], ml["caracteristiques"])


# ----------------------------------------------------------------------------- éléments d'interface
def barres(proba):
    html = ""
    for i, p in enumerate(proba):
        html += (f'<div class="barrow"><div class="barlabel">{NOMS_CLASSES[i]}</div><div class="bartrack">'
                 f'<div class="barfill" style="width:{max(p * 100, 0.8):.1f}%; background:{COULEURS[i]}"></div></div>'
                 f'<div class="barval">{pct(p)}</div></div>')
    return html


def pct(p):
    return f"{p * 100:.1f} %".replace(".", ",")


def carte_modele(titre, sous_titre, proba):
    k = int(np.argmax(proba))
    alerte = ('<div class="warn">Confiance faible : la décision est incertaine (les catégories 1 et 2 se ressemblent).</div>'
              if proba[k] < SEUIL_CONFIANCE else "")
    st.markdown(f"""<div class="card"><h4>{titre}</h4><div style="color:#7A685B;font-size:.82rem;margin:-6px 0 8px 0">{sous_titre}</div>
        <span class="badge" style="background:{COULEURS[k]}">{NOMS_CLASSES[k]}</span>
        <div class="conf">Confiance : <b>{pct(proba[k])}</b></div>{barres(proba)}{alerte}</div>""", unsafe_allow_html=True)


def charger_image():
    source = st.radio("Source", ["📤 Importer une image", "🖼️ Choisir un exemple"], horizontal=True, label_visibility="collapsed")
    if source.startswith("📤"):
        fichier = st.file_uploader("Déposez une image de fève (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])
        if fichier is None:
            return None, None
        try:
            return Image.open(fichier).convert("RGB"), fichier.name
        except Exception:
            st.error("Ce fichier n'est pas une image lisible.")
            return None, None
    exemples = sorted((DOSSIER / "exemples").glob("*.jp*g")) + sorted((DOSSIER / "exemples").glob("*.png"))
    if not exemples:
        st.info("Aucun exemple disponible (dossier `exemples/` absent).")
        return None, None
    if "exemple" not in st.session_state or st.session_state["exemple"] not in [p.name for p in exemples]:
        st.session_state["exemple"] = exemples[0].name
    for debut in range(0, len(exemples), 3):
        for col, p in zip(st.columns(3), exemples[debut:debut + 3]):
            col.image(Image.open(p).convert("RGB"), width=95)
            etiquette = f"Cat. {p.stem.split('_')[0][-1]}"
            if col.button(etiquette, key="b_" + p.stem, type="primary" if st.session_state["exemple"] == p.name else "secondary"):
                st.session_state["exemple"] = p.name
                st.rerun()
    chemin = DOSSIER / "exemples" / st.session_state["exemple"]
    return Image.open(chemin).convert("RGB"), chemin.name


# ----------------------------------------------------------------------------- page
st.markdown("""
<div class="hero"><h1>🫘 Classification des fèves de cacao</h1>
<p>Fusion multi-espaces de couleur, apprentissage profond et systèmes neuro-flous · Master 2 Data Science et IA – UFHB · Projet 2</p>
<div class="chips"><span class="chip">3 catégories</span><span class="chip">4 470 images de 60 × 60 pixels</span>
<span class="chip">RGB · HSV · LAB</span><span class="chip">Réseau de neurones + SVM</span><span class="chip">F1 macro ≈ 0,93 sur le test</span></div></div>
""", unsafe_allow_html=True)

charge = charger_modeles()
if charge is None or not charge[1]:
    st.error("Modèles introuvables : le dossier `modeles/` doit contenir `modele_final_ML.joblib` et au moins un réseau "
             "(`modele_final_ResNet50.joblib` ou `M8_graine42.keras`), générés par le notebook (partie 9).")
    st.stop()
ml, reseaux = charge

with st.sidebar:
    st.markdown("### ⚙️ Paramètres")
    nom_reseau = st.selectbox("Réseau de neurones", list(reseaux), help="Le réseau retenu par la règle de validation est ResNet50.")
    principal = st.radio("Résultat mis en avant", ["Réseau de neurones", "Machine Learning (SVM)"])
    palette = st.toggle("Canaux en fausses couleurs", value=False, help="Affiche chaque canal avec une palette de couleurs plutôt qu'en niveaux de gris.")
    st.markdown("---")
    st.markdown(f"**Machine Learning** : {ml['algo']} · espace {ml['espaces'][0]} · {ml['caracteristiques']}")
    st.caption("Outil pédagogique : un F1 macro d'environ 0,93 sur le jeu de test ne garantit pas les mêmes résultats sur des photos prises dans d'autres conditions.")

reseau = reseaux[nom_reseau]
onglet_classer, onglet_aide = st.tabs(["🔍 Classer une fève", "📖 À propos"])

with onglet_classer:
    gauche, droite = st.columns([1, 1.9], gap="large")
    with gauche:
        st.markdown("#### 1. Choisir l'image")
        image, nom_image = charger_image()

    if image is None:
        with droite:
            st.markdown("#### 2. Résultat")
            st.info("Importez une image de fève ou choisissez un exemple : la catégorie prédite apparaîtra ici.")
            st.markdown("#### Les trois catégories")
            for i, (nom, texte) in enumerate(DESCRIPTIONS):
                st.markdown(f'<div class="desc" style="border-color:{COULEURS[i]}"><b>{nom}.</b> {texte}</div>', unsafe_allow_html=True)
    else:
        if min(image.size) < 30:
            st.warning("Image très petite : elle sera redimensionnée en 60 × 60 pixels, la prédiction peut être peu fiable.")
        img01 = np.asarray(image.resize((IMG, IMG))).astype("float32") / 255.0
        with st.spinner("Analyse en cours…"):
            p_dl = reseau.predict(img01[None], verbose=0)[0]
            p_ml = ml["modele"].predict_proba(vecteur_ml(img01, ml)[None])[0]
        masque, _ = cacao_utils.segmenter(img01)
        if masque.mean() < 0.20:
            masque = np.ones((IMG, IMG), bool)

        with gauche:
            st.image(image, caption=f"{nom_image} · {image.size[0]} × {image.size[1]} px", width=300)

        with droite:
            st.markdown("#### 2. Résultat")
            k1, k2 = int(np.argmax(p_dl)), int(np.argmax(p_ml))
            ordre = [(nom_reseau.split(" (")[0], "Réseau de neurones · lit directement l'image", p_dl),
                     ("SVM", "Machine Learning · lit les caractéristiques de couleur et de texture", p_ml)]
            if principal.startswith("Machine"):
                ordre.reverse()
            c1, c2 = st.columns(2)
            with c1:
                carte_modele(*ordre[0])
            with c2:
                carte_modele(*ordre[1])
            if k1 == k2:
                st.markdown(f'<div class="verdict ok">✅ Les deux modèles s’accordent : <b>{NOMS_CLASSES[k1]}</b>.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="verdict ko">⚠️ Désaccord : le réseau prédit <b>{NOMS_CLASSES[k1]}</b>, le SVM prédit <b>{NOMS_CLASSES[k2]}</b>. '
                            'La confusion entre les catégories 1 et 2 est la plus fréquente : cette fève est à examiner avec prudence.</div>', unsafe_allow_html=True)

    if image is not None:
        st.markdown("---")
        t_canaux, t_seg, t_detail = st.tabs(["🎨 Espaces de couleur", "✂️ Segmentation", "📊 Détails et export"])
        esp = cacao_utils.convertir_espaces(img01)
        with t_canaux:
            st.caption("Chaque canal est étiré entre son minimum et son maximum. Les canaux **H** (teinte) et **b\\*** (axe jaune-bleu) sont les plus discriminants entre catégories.")
            blocs = st.columns(3)
            for bloc, (e, noms) in zip(blocs, [("RGB", ["R", "G", "B"]), ("HSV", ["H", "S", "V"]), ("LAB", ["L*", "a*", "b*"])]):
                bloc.markdown(f"<div style='font-weight:700;color:#5A2E14;margin-bottom:4px'>{e}</div>", unsafe_allow_html=True)
                for col, k, nom in zip(bloc.columns(3), range(3), noms):
                    canal = esp[e][..., k]
                    canal = (canal - canal.min()) / (canal.max() - canal.min() + 1e-9)
                    if palette:
                        import matplotlib
                        canal = matplotlib.colormaps["viridis"](canal)[..., :3]
                    col.image(canal, caption=nom, clamp=True, width=100)
        with t_seg:
            s1, s2, s3 = st.columns(3)
            s1.image(img01, caption="Image normalisée 60 × 60", clamp=True, width=220)
            s2.image((masque * 255).astype("uint8"), caption="Masque de la fève", clamp=True, width=220)
            s3.image(img01 * masque[..., None], caption=f"Fève isolée ({masque.mean():.0%} de l'image)", clamp=True, width=220)
            st.caption("Les caractéristiques de couleur et de texture du SVM sont calculées uniquement sur la fève isolée ; si la segmentation échoue (moins de 20 % de l'image), l'image entière est utilisée.")
        with t_detail:
            tableau = pd.DataFrame({nom_reseau.split(" (")[0]: p_dl, "SVM": p_ml}, index=NOMS_CLASSES)
            st.dataframe(tableau.style.format("{:.1%}"))
            st.download_button("⬇️ Télécharger les probabilités (CSV)", tableau.round(4).to_csv().encode("utf-8"), "probabilites.csv", "text/csv")

with onglet_aide:
    st.markdown("""
#### Comment fonctionne l'application ?
1. L'image est redimensionnée en **60 × 60 pixels** et ses valeurs sont ramenées entre 0 et 1.
2. Deux modèles la classent **en parallèle** :
   - un **réseau de neurones** qui lit directement les pixels (ResNet50 pré-entraîné, retenu par la règle de validation, ou le réseau neuro-flou M8) ;
   - un **SVM** qui lit un vecteur de caractéristiques de **couleur et de texture** calculées dans l'espace LAB sur la fève segmentée.
3. L'application affiche la catégorie prédite, la confiance, les probabilités des trois catégories et les conversions **RGB / HSV / LAB**.

#### Comment lire le résultat ?
- Une **confiance faible** (moins de 60 %) ou un **désaccord** entre les deux modèles signale une fève ambiguë, presque toujours entre les catégories 1 et 2.
- La Category 3 est reconnue presque parfaitement ; la frontière entre les catégories 1 et 2 est la vraie difficulté du problème.

#### Limites
Les modèles ont été entraînés sur les images 60 × 60 du jeu de données du projet. Des photos d'une autre origine (fond, éclairage, résolution) peuvent donner des résultats peu fiables.
""")
    st.markdown("#### Les trois catégories")
    for i, (nom, texte) in enumerate(DESCRIPTIONS):
        st.markdown(f'<div class="desc" style="border-color:{COULEURS[i]}"><b>{nom}.</b> {texte}</div>', unsafe_allow_html=True)
