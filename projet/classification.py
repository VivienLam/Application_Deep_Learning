__generated_with = "0.25.1"

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "outils"))
import tp_utils as tp

plt.rcParams["figure.dpi"] = 90


# Chargement et découpage des données. Exemple pour les images NEU (voir outils/tp_utils.py) :
# (images_train, y_train, images_val, y_val, images_test, y_test,
#  noms) = tp.charger_neu(n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)
dossier_donnees = tp.DONNEES
(images_train, y_train, images_val, y_val, images_test, y_test, noms) = tp.charger_neu(n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)

print ("types de défaut :", noms)
print("Train :", len(images_train))
print("Validation :", len(images_val))
print("Test :", len(images_test))



from skimage.feature import hog
from skimage.feature import local_binary_pattern
import time
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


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


_ds_tr = tp.DatasetImages(images_train, y_train, transform=lambda x: x)
_ds_va = tp.DatasetImages(images_val, y_val, transform=lambda x: x)
_t = time.perf_counter()
_f_tr = np.stack([descripteurs_classiques(_ds_tr.image_brute(i)) for i in range(len(_ds_tr))])
_f_va = np.stack([descripteurs_classiques(_ds_va.image_brute(i)) for i in range(len(_ds_va))])
_ms = (time.perf_counter() - _t) / (len(_f_tr) + len(_f_va)) * 1000
# Le réglage C du SVM se choisit lui aussi sur la validation : une baseline équitable est une baseline réglée.
_meilleur = None
for _C in (1, 10, 100):
    _svm = make_pipeline(StandardScaler(), SVC(C=_C, kernel="rbf")).fit(_f_tr, y_train)
    _acc = float(np.mean(_svm.predict(_f_va) == np.asarray(y_val)))
    if _meilleur is None or _acc > _meilleur[0]:
        _meilleur = (_acc, _C, _svm)
_acc_va, _C, svm_classique = _meilleur
C_baseline=_C
resultat_classique = {"méthode": f"HOG + couleur + SVM (classique, C = {_C})",
                      "accuracy validation": round(_acc_va, 3),
                      "dimension": _f_tr.shape[1], "ms / image (lecture et prétraitement compris)": round(_ms, 1), "paramètres du backbone (M)": "—"}

# Essai demandé au point 1 : remplacer la couleur par un descripteur de texture (LBP)
from skimage.feature import local_binary_pattern

def descripteurs_lbp(image):
    image_gris = np.asarray(image.convert("L").resize((128, 128))) / 255.0
    v_hog = hog(image_gris, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    lbp = local_binary_pattern(image_gris, 8, 1, method="uniform")
    h, _ = np.histogram(lbp, bins=10, range=(0, 10))
    return np.concatenate([v_hog, h / h.sum()])

_f_tr_lbp = np.stack([descripteurs_lbp(_ds_tr.image_brute(i)) for i in range(len(_ds_tr))])
_f_va_lbp = np.stack([descripteurs_lbp(_ds_va.image_brute(i)) for i in range(len(_ds_va))])
_acc_lbp = max(float(np.mean(make_pipeline(StandardScaler(), SVC(C=_c)).fit(_f_tr_lbp, y_train).predict(_f_va_lbp) == np.asarray(y_val))) for _c in (1, 10, 100))
print(f"Essai HOG + LBP : accuracy de validation = **{_acc_lbp:.1%}** (meilleur C parmi 1, 10 et 100).")

_f_te = np.stack([descripteurs_classiques(tp.DatasetImages(images_test, y_test, transform=lambda x: x).image_brute(i)) for i in range(len(images_test))])
score_baseline = float(np.mean(svm_classique.predict(_f_te) == np.asarray(y_test)))
print(f"Baseline classique : accuracy de validation = **{_acc_va:.1%}** (C = {_C}, choisi sur la validation parmi 1, 10 et 100).")



#A :feature extraction
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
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

_ds_tr = tp.DatasetImages(images_train, y_train, tp.transformation(224))
_ds_va = tp.DatasetImages(images_val, y_val, tp.transformation(224))
_m = retirer_tete(tp.charger_modele("efficientnet_b0"))
_e_tr = tp.extraire_embeddings(_m, _ds_tr)
_e_va = tp.extraire_embeddings(_m, _ds_va)
clf_retenu = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(_e_tr, y_train)
_acc_deep = np.mean(clf_retenu.predict(_e_va) == np.asarray(y_val))


_e_te = tp.extraire_embeddings(_m, tp.DatasetImages(images_test, y_test, tp.transformation(224)))
score_modele = float(np.mean(clf_retenu.predict(_e_te) == np.asarray(y_test)))


# B : couches plus basses (étages 0 à 5)
_m_bas = nn.Sequential(tp.charger_modele("efficientnet_b0").features[:6], nn.AdaptiveAvgPool2d(1), nn.Flatten())
_e_tr_bas = tp.extraire_embeddings(_m_bas, _ds_tr)
_e_va_bas = tp.extraire_embeddings(_m_bas, _ds_va)
_acc_bas = np.mean(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(_e_tr_bas, y_train).predict(_e_va_bas) == np.asarray(y_val))

#C : finetuning
def geler_backbone(modele, n_etages_degeles):
    """Gèle tout sauf les n derniers étages de modele.features et modele.classifier. Renvoie le modèle."""
    # TODO 3
    for p in modele.parameters():
        p.requires_grad = False

    for i in range(9 - n_etages_degeles, 9):
        for p in modele.features[i].parameters():
            p.requires_grad = True

    for p in modele.classifier.parameters():
        p.requires_grad = True

    return modele

def creer_optimiseur(modele, lr_tete, lr_backbone):
    """Renvoie un AdamW avec un learning rate pour la tête et un autre pour le backbone dégelé."""
    # TODO 4
    opt=torch.optim.AdamW([
        {"params": modele.classifier.parameters(), "lr": lr_tete},
        {"params": [p for p in modele.features.parameters() if p.requires_grad],"lr": lr_backbone},
    ], weight_decay=1e-4)

    return opt

def entrainer_une_epoque(modele, chargeur, optimiseur, critere, appareil):
    """Entraîne le modèle sur un passage complet du chargeur. Renvoie la perte moyenne (float)."""
    # TODO 5
    modele.train()
    perte_moy=0.0
    n=0
    for x,y in chargeur :
        x = x.to(appareil)
        y = y.to(appareil)
        optimiseur.zero_grad()
        perte=critere(modele(x),y)
        perte.backward()
        optimiseur.step()
        perte_moy += perte.item() * len(y)
        n += len(y)
    return perte_moy/n

_ds_tr = tp.DatasetImages(images_train, y_train, tp.transformation(224, augmentation=True))
_ds_va = tp.DatasetImages(images_val, y_val, tp.transformation(224), pre_redim=256)
_chargeur = torch.utils.data.DataLoader(_ds_tr, batch_size=32, shuffle=True, num_workers=0)
_dev = tp.appareil()

_dossier = tp.RACINE / "projet" / "poids"
_dossier.mkdir(parents=True, exist_ok=True)

resultats_ft = []
modeles_ft = {}  

for _n in (0, 1, 2):
    _m = tp.charger_modele("efficientnet_b0")
    _m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(noms)))
    _chemin = _dossier / f"brique1_ft_{_n}etages.pt"

    if _chemin.exists():
        _m.load_state_dict(torch.load(_chemin, map_location="cpu"))
    else:
        tp.fixer_graine(0)
        _m = geler_backbone(_m, _n).to(_dev)
        _opt = creer_optimiseur(_m, 3e-3, 3e-4)
        _crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        for _ep in range(3):
            entrainer_une_epoque(_m, _chargeur, _opt, _crit, _dev)
        torch.save({k: v.cpu() for k, v in _m.state_dict().items()}, _chemin)
    _m = _m.to(_dev).eval()
    _pred, _ = tp.predire(_m, _ds_va)
    _acc = float(np.mean(_pred == np.asarray(y_val)))
    modeles_ft[_n] = _m
    resultats_ft.append({"étages dégelés": _n, "accuracy validation": round(_acc, 3)})


print([{"méthode": "A : feature extraction (sortie finale)", "accuracy validation": round(float(_acc_deep), 3)},
            {"méthode": "B : feature extraction (features[:6])", "accuracy validation": round(float(_acc_bas), 3)}]
           + [{"méthode": f"C : fine-tuning, {r['étages dégelés']} étage(s) dégelé(s)",
               "accuracy validation": r["accuracy validation"]} for r in resultats_ft])


# Une ligne par méthode, la même métrique pour toutes ; ajoutez ensuite vos figures et vos cas d'échec.

# Accuracy de validation selon le nombre d'images d'entraînement par type (10, 30, 100).
_tailles = [10, 30, 100]
_acc_classique, _acc_deep = [], []

_m = retirer_tete(tp.charger_modele("efficientnet_b0"))
_ds_va = tp.DatasetImages(images_val, y_val, tp.transformation(224))
_e_va = tp.extraire_embeddings(_m, _ds_va)
_f_va = np.stack([descripteurs_classiques(_ds_va.image_brute(i)) for i in range(len(_ds_va))])

for _k in _tailles:
    _im_tr, _y_tr, _v1, _v2, _t1, _t2, _noms = tp.charger_neu(n_train_par_classe=_k, n_val_par_classe=20, n_test_par_classe=100)
    _ds_tr = tp.DatasetImages(_im_tr, _y_tr, tp.transformation(224))
    _f_tr = np.stack([descripteurs_classiques(_ds_tr.image_brute(i)) for i in range(len(_ds_tr))])
    _svm = make_pipeline(StandardScaler(), SVC(C=C_baseline)).fit(_f_tr, _y_tr)
    _acc_classique.append(float(np.mean(_svm.predict(_f_va) == np.asarray(y_val))))
    _e_tr = tp.extraire_embeddings(_m, _ds_tr)
    _clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(_e_tr, _y_tr)
    _acc_deep.append(float(np.mean(_clf.predict(_e_va) == np.asarray(y_val))))

_fig, _ax = plt.subplots(figsize=(5, 3))
_ax.plot(_tailles, _acc_classique, marker="o", label="Baseline HOG + couleur + SVM")
_ax.plot(_tailles, _acc_deep, marker="o", label="EfficientNet-B0 (feature extraction)")
_ax.set_xlabel("images d'entraînement par type")
_ax.set_ylabel("accuracy de validation")
_ax.legend()
_fig.tight_layout()
_fig.savefig(tp.SORTIES / "brique1_courbe_nb_images.png", dpi=150)

_pred_va = clf_retenu.predict(_e_va) 
_matrice, _fig_conf = tp.matrice_confusion(y_val, _pred_va, noms)
_fig_conf.savefig(tp.SORTIES / "brique1_matrice_confusion.png")
# Résultats type par type sur la validation : une accuracy globale peut cacher un type mal reconnu
from sklearn.metrics import classification_report
print("Baseline, validation :")
print(classification_report(y_val, svm_classique.predict(_f_va), target_names=noms))
print("EfficientNet-B0, validation :")
print(classification_report(y_val, _pred_va, target_names=noms))

# Hypothèse de coût : une erreur de type qui passe sans contrôle coûte 10 fois plus
# qu'une image envoyée à un opérateur pour vérification.
COUT_ERREUR, COUT_VERIF = 10, 1

_proba_va = clf_retenu.predict_proba(_e_va)
_conf_va = _proba_va.max(axis=1)                      # confiance du modèle dans le type qu'il prédit
_faux_va = _proba_va.argmax(axis=1) != np.asarray(y_val)

def cout_seuil(conf, faux, s):
    """Coût total avec le seuil s : sous le seuil, l'image part à un opérateur."""
    envoyees = conf < s
    erreurs = faux & ~envoyees                        # erreurs acceptées sans contrôle
    return COUT_ERREUR * erreurs.sum() + COUT_VERIF * envoyees.sum()

# Le seuil se choisit sur la validation
_seuils = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
for _s in _seuils:
    print(f"Seuil {_s} : coût {cout_seuil(_conf_va, _faux_va, _s)}")
seuil_doute = min(_seuils, key=lambda s: cout_seuil(_conf_va, _faux_va, s))
print("Seuil retenu sur la validation :", seuil_doute)

_ds_gc = tp.DatasetImages(images_val, y_val, tp.transformation(224))
_pred_gc, _ = tp.predire(modeles_ft[2], _ds_gc)

def grad_cam(modele, couche, image, classe=None):
    """image : tenseur (1, 3, H, W). Renvoie une carte numpy (h, w) dans [0, 1] pour `classe`
    (par défaut, la classe prédite)."""
    # TODO 7

    stock={}
    def g(gradient):
        stock["gradient"]=gradient
    def f(module, entree, sortie):
        stock["activations"]=sortie
        sortie.register_hook(g)
    crochet= couche.register_forward_hook(f)

    #1
    scores=modele(image)
    if classe is None:
        classe=int(scores.argmax())

    #2.
    modele.zero_grad()
    scores[0,classe].backward()
    crochet.remove()
    A=stock["activations"][0]
    G=stock["gradient"][0]

    #3.
    poids=G.mean(dim=(1,2))

    #4.
    carte=(poids[:, None, None]*A).sum(dim=0)
    carte=torch.relu(carte)
    carte = (carte - carte.min()) / (carte.max() - carte.min() + 1e-8)

    return carte.detach().numpy()

for _p in modeles_ft[2].parameters():
    _p.requires_grad_(True)  # nécessaire si une partie du réseau était gelée
_y, _pr = np.asarray(y_val), np.asarray(_pred_gc)
_rng = np.random.default_rng(0)  # des exemples tirés au hasard, pas seulement les premières races
_justes = _rng.permutation(np.flatnonzero(_y == _pr))[:4]
_fausses = _rng.permutation(np.flatnonzero(_y != _pr))[:4]
_dev = tp.appareil()
_imgs, _titres = [], []
for _i in list(_justes) + list(_fausses):
    _x, _ = _ds_gc[_i]
    _carte = grad_cam(modeles_ft[2], modeles_ft[2].features[-1], _x[None].to(_dev))
    _imgs.append(tp.superposer(tp.denormaliser(_x), _carte))
    _etat = "juste" if _y[_i] == _pr[_i] else "erreur"
    _titres.append(f"{_etat}\nréel {noms[_y[_i]]}\nprédit {noms[_pr[_i]]}")
_fig_gc = tp.grille(_imgs, _titres, n_col=4, taille=2.4)

# Mesure sur le test, une seule fois, avec les réglages choisis sur la validation
print(f"Test - baseline : accuracy {score_baseline:.1%}")
print(f"Test - EfficientNet-B0 : accuracy {score_modele:.1%}")
print("Baseline, test :")
print(classification_report(y_test, svm_classique.predict(_f_te), target_names=noms))
print("EfficientNet-B0, test :")
print(classification_report(y_test, clf_retenu.predict(_e_te), target_names=noms))

_proba_te = clf_retenu.predict_proba(_e_te)
_conf_te = _proba_te.max(axis=1)
_faux_te = _proba_te.argmax(axis=1) != np.asarray(y_test)
_env = _conf_te < seuil_doute
print(f"Test, seuil {seuil_doute} : {_env.sum()} images envoyées à l'opérateur sur {len(_env)}, "
      f"{(_faux_te & ~_env).sum()} erreurs non vues, coût {cout_seuil(_conf_te, _faux_te, seuil_doute)}")


_fig_gc.savefig(tp.SORTIES / "brique1_gradcam.png")