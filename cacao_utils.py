"""Fonctions de prétraitement et d'extraction de caractéristiques (copiées du notebook) pour l'application."""
import numpy as np
from scipy import ndimage as ndi
from skimage import color, filters, morphology
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.filters import gabor

IMG = 60
NOMS_CLASSES = ["Category 1", "Category 2", "Category 3"]
noms_canaux = {"RGB": ["R", "G", "B"], "HSV": ["H", "S", "V"], "LAB": ["L*", "a*", "b*"]}
BORNES_HIST = {"RGB": [(0, 1)] * 3, "HSV": [(0, 1)] * 3, "LAB": [(0, 100), (-128, 127), (-128, 127)]}
THETAS = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
FREQS = [0.1, 0.2, 0.3]


def segmenter(img01):
    """Renvoie un masque booléen (True = fève) pour une image RGB à valeurs 0..1."""
    lab = color.rgb2lab(img01)
    cadre = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3), lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)])
    fond = np.median(cadre, axis=0)                               # couleur du fond
    distance = np.linalg.norm(lab - fond, axis=2)                  # écart de couleur à ce fond
    masque = distance > filters.threshold_otsu(distance)           # seuil d'Otsu
    masque = morphology.binary_opening(masque, morphology.disk(1))
    masque = morphology.binary_closing(masque, morphology.disk(2))
    masque = ndi.binary_fill_holes(masque)
    etiq, n = ndi.label(masque)
    if n > 1:                                                      # garder seulement la plus grande région
        masque = etiq == (1 + np.argmax(ndi.sum(masque, etiq, range(1, n + 1))))
    return masque, distance


def stats_canal(v):
    m, s = v.mean(), v.std()
    z = (v - m) / (s + 1e-9)
    return [m, v.var(), s, v.min(), v.max(), (z ** 3).mean(), (z ** 4).mean() - 3]


def caracteristiques_couleur(arr_espace, masque, espace):
    """21 statistiques + 24 valeurs d'histogramme (8 classes x 3 canaux) pour une image dans un espace donné."""
    vals = []
    for ch in range(3):
        v = arr_espace[..., ch][masque]
        vals += stats_canal(v)
    for ch in range(3):
        v = arr_espace[..., ch][masque]; lo, hi = BORNES_HIST[espace][ch]
        vals += list(np.histogram(v, bins=8, range=(lo, hi))[0] / len(v))
    return vals


def caracteristiques_texture(canal, masque):
    """GLCM (12) + LBP (10) + Gabor (24) + HOG (144) pour un canal d'intensité."""
    c = np.where(masque, canal, np.median(canal[masque]))              # fond remplacé par la médiane de la fève
    c01 = (c - c.min()) / (c.max() - c.min() + 1e-9)
    c8 = (c01 * 31).astype("uint8")                                    # 32 niveaux de gris pour la GLCM
    glcm = graycomatrix(c8, distances=[1, 2, 4], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=32, symmetric=True, normed=True)
    f_glcm = [graycoprops(glcm, p).mean(axis=1) for p in ["contrast", "homogeneity", "energy", "correlation"]]
    f_glcm = list(np.concatenate(f_glcm))                              # 4 propriétés x 3 distances
    lbp = local_binary_pattern(c8, P=8, R=1, method="uniform")
    f_lbp = list(np.histogram(lbp[masque], bins=10, range=(0, 10))[0] / masque.sum())
    f_gab = []
    for f in FREQS:
        for t in THETAS:
            re, im = gabor(c01, frequency=f, theta=t); mag = np.hypot(re, im)[masque]
            f_gab += [mag.mean(), mag.std()]
    f_hog = list(hog(c01, orientations=9, pixels_per_cell=(20, 20), cells_per_block=(2, 2), feature_vector=True))
    return f_glcm + f_lbp + f_gab + f_hog


def convertir_espaces(img01):
    """Image RGB (0..1) -> dictionnaire des trois espaces."""
    return {"RGB": img01, "HSV": color.rgb2hsv(img01).astype("float32"), "LAB": color.rgb2lab(img01).astype("float32")}

def vecteur_caracteristiques(img01, espaces_utilises, type_carac):
    """Vecteur de caractéristiques d'une image, dans le même ordre que les colonnes du modèle."""
    esp = convertir_espaces(img01)
    masque, _ = segmenter(img01)
    if masque.mean() < 0.20: masque = np.ones((IMG, IMG), bool)
    v = []
    for e in espaces_utilises:
        if type_carac in ("couleur", "couleur+texture"): v += caracteristiques_couleur(esp[e], masque, e)
        if type_carac in ("texture", "couleur+texture"):
            canal = {"RGB": img01.mean(axis=2), "HSV": esp["HSV"][..., 2], "LAB": esp["LAB"][..., 0]}[e]
            v += caracteristiques_texture(canal, masque)
    return np.array(v, dtype="float32")
