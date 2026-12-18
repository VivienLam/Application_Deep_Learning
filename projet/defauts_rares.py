import sys
from pathlib import Path

import numpy as np
import torch.nn as nn
from PIL import Image
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "outils"))
import tp_utils as tp

# Même validation et même test que la brique 1 (charger_neu avec n_val_par_classe=20, n_test_par_classe=100).
# Les défauts courants ont 100 images d'entraînement : c'est la situation de l'usine, où ils sont fréquents.
(images_train, y_train, images_val, y_val, images_test, y_test, noms) = tp.charger_neu(n_train_par_classe=100, n_val_par_classe=20, n_test_par_classe=100)

# Le type de défaut rare : réduit à 15 images, dans l'entraînement seulement (la validation et le test gardent tout)
RARE = noms.index("pitted_surface")
_rng = np.random.default_rng(0)
_i_rare = _rng.choice(np.flatnonzero(np.asarray(y_train) == RARE), 15, replace=False)
_i_reduit = sorted(set(_i_rare.tolist()) | set(np.flatnonzero(np.asarray(y_train) != RARE).tolist()))
print("type rare :", noms[RARE], "| entraînement :", len(images_train), "images ->", len(_i_reduit), "après réduction")


# Copié de la brique 1
def descripteurs_classiques(image):
    """image : PIL.Image -> vecteur numpy de longueur 1812 (HOG + histogrammes de couleur)."""
    # TODO 2
    #1.
    image = image.convert("RGB").resize((128, 128))
    #2
    v_hog = hog(np.asarray(image.convert("L")) / 255.0, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    #3.
    rgb = np.asarray(image)
    histos = []

    for c in range(3):
        h, _ = np.histogram(rgb[:, :, c], bins=16, range=(0, 256))
        histos.append(h / h.sum())


    #4.
    return np.concatenate([v_hog] + histos)


def retirer_tete(modele):
    """Remplace la couche de classification par nn.Identity() et renvoie le modèle."""
    # TODO 1 : trouvez la tête de classification et remplacez-la par nn.Identity().
    # La même fonction doit marcher pour les trois modèles.

    #donc on a plus qu'à distinguer les cas en fonction du nom de la tête
    if (hasattr(modele, "fc")):
        modele.fc=nn.Identity()
    elif (hasattr(modele, "head")):
        modele.head=nn.Identity()
    elif (hasattr(modele, "classifier")):
        modele.classifier=nn.Identity()
    return modele


# Solution 1 : augmenter les 15 images rares. Une texture d'acier n'a ni haut ni bas,
# donc les symétries et les rotations de 90° donnent de nouvelles images plausibles.
def augmenter(chemin):
    image = Image.open(chemin).convert("RGB")
    return [image.transpose(t) for t in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
                                         Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)]

images_aug = [im for i in _i_rare for im in augmenter(images_train[i])]
y_aug = [RARE] * len(images_aug)


# Les descripteurs (baseline) et les embeddings (EfficientNet-B0, comme la brique 1) sont calculés une seule fois
_m = retirer_tete(tp.charger_modele("efficientnet_b0"))
def _embeddings(images, y):
    return tp.extraire_embeddings(_m, tp.DatasetImages(images, y, tp.transformation(224)))
def _descripteurs(images, y):
    _ds = tp.DatasetImages(images, y, transform=lambda x: x)
    return np.stack([descripteurs_classiques(_ds.image_brute(i)) for i in range(len(_ds))])

_X = {"baseline": {}, "deep": {}}
for _nom, _calcul in (("baseline", _descripteurs), ("deep", _embeddings)):
    _X[_nom]["train"] = _calcul(images_train, y_train)
    _X[_nom]["aug"] = _calcul(images_aug, y_aug)
    _X[_nom]["val"] = _calcul(images_val, y_val)
    _X[_nom]["test"] = _calcul(images_test, y_test)

def _classifieur(nom, poids):
    """Le classifieur de la brique 1 : SVM pour la baseline, régression logistique sur les embeddings pour le deep.
    poids='balanced' : chaque erreur sur le type rare compte d'autant plus qu'il a peu d'images."""
    if nom == "baseline":
        return make_pipeline(StandardScaler(), SVC(C=1, class_weight=poids))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight=poids))

def _entrainer(nom, version):
    """Entraîne une version : 'complet' (100 images du type rare), 'rare' (15 images), et les solutions."""
    X, y = _X[nom]["train"], np.asarray(y_train)
    if version != "complet":
        X, y = X[_i_reduit], y[_i_reduit]
    if "augmentation" in version:
        X, y = np.concatenate([X, _X[nom]["aug"]]), np.concatenate([y, y_aug])
    poids = "balanced" if "poids" in version else None
    return _classifieur(nom, poids).fit(X, y)

def _mesurer(clf, nom, partie, y):
    pred, y = clf.predict(_X[nom][partie]), np.asarray(y)
    return float(np.mean(pred[y == RARE] == RARE)), float(np.mean(pred == y))   # rappel du type rare, accuracy


# Choix de la solution sur la validation : le meilleur rappel sur le type rare, puis la meilleure accuracy
_versions = ["complet", "rare", "rare + poids", "rare + augmentation", "rare + augmentation + poids"]
_retenue = {}
for _nom in ("baseline", "deep"):
    print(f"\n{_nom} - validation (rappel {noms[RARE]} | accuracy) :")
    _res = {}
    for _v in _versions:
        _res[_v] = _mesurer(_entrainer(_nom, _v), _nom, "val", y_val)
        print(f"  {_v:<28} {_res[_v][0]:.0%} | {_res[_v][1]:.1%}")
    _retenue[_nom] = max(_versions[2:], key=lambda v: _res[v])
    print("  solution retenue :", _retenue[_nom])


# Test, une seule fois : le système complet, le système avec 15 images, et la solution retenue
for _nom in ("baseline", "deep"):
    print(f"\n{_nom} - TEST (rappel {noms[RARE]} | accuracy) :")
    for _v in ("complet", "rare", _retenue[_nom]):
        _clf = _entrainer(_nom, _v)
        _r, _a = _mesurer(_clf, _nom, "test", y_test)
        print(f"  {_v:<28} {_r:.0%} | {_a:.1%}")
    print(classification_report(y_test, _clf.predict(_X[_nom]["test"]), target_names=noms))


# Les coûts et le seuil de doute, comme dans la brique 1 : une erreur de type qui passe sans contrôle coûte 10,
# une image envoyée à un opérateur coûte 1. Le seuil est choisi sur la validation, puis appliqué tel quel au test.
COUT_ERREUR, COUT_VERIF = 10, 1

def _bilan_cout(clf, partie, y, seuil):
    """Images envoyées à l'opérateur, erreurs non vues (dont celles sur le type rare) et coût total."""
    proba, y = clf.predict_proba(_X["deep"][partie]), np.asarray(y)
    envoyees = proba.max(axis=1) < seuil
    erreurs = (proba.argmax(axis=1) != y) & ~envoyees
    return int(envoyees.sum()), int(erreurs.sum()), int((erreurs & (y == RARE)).sum()), int(COUT_ERREUR * erreurs.sum() + COUT_VERIF * envoyees.sum())

print("\ndeep - coût avec un seuil de doute (erreur non vue = 10, vérification = 1) :")
for _v in ("complet", "rare", _retenue["deep"]):
    _clf = _entrainer("deep", _v)
    _seuils = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    _s = min(_seuils, key=lambda s: _bilan_cout(_clf, "val", y_val, s)[3])
    _sans, _avec = _bilan_cout(_clf, "test", y_test, 0.0), _bilan_cout(_clf, "test", y_test, _s)
    print(f"  {_v:<28} seuil {_s} (validation) | test sans seuil : {_sans[1]} erreurs, coût {_sans[3]} | "
          f"test avec seuil : {_avec[0]} images à l'opérateur, {_avec[1]} erreurs non vues dont {_avec[2]} sur {noms[RARE]}, coût {_avec[3]}")
