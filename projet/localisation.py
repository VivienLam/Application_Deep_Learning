import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "outils"))
import tp_utils as tp

_cible = tp.DONNEES / "neu-yolo-projet"
_config = _cible / "config.yaml" if (_cible / "config.yaml").exists() else tp.voc_vers_yolo(tp.DONNEES / "NEU", _cible, tp.NEU_CLASSES, parties=tp.decoupage_neu())


def iou(boite_a, boite_b):
    """IoU entre deux boîtes [x1, y1, x2, y2]. Renvoie un float dans [0, 1]."""
    # TODO 1
    x1=max(boite_a[0], boite_b[0])
    y1=max(boite_a[1], boite_b[1])
    x2=min(boite_a[2], boite_b[2])
    y2=min(boite_a[3], boite_b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    aire_a=(boite_a[2]-boite_a[0])*(boite_a[3]-boite_a[1])
    aire_b=(boite_b[2]-boite_b[0])*(boite_b[3]-boite_b[1])
    union=aire_a+aire_b-inter
    if union <=0:
        return 0.0
    return float(inter/union)


def boites_depuis_masque(masque, aire_min):
    """Une boîte [x1, y1, x2, y2] par composante connexe d'au moins aire_min pixels."""
    # TODO 3

    n, etiquettes, stats, centres = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
    boites=[]
    for i in range(1,n):
        if stats[i][4]>=aire_min:
            boites.append([stats[i][0], stats[i][1], stats[i][0]+stats[i][2], stats[i][1]+stats[i][3]])

    return boites


def evaluer_detections(predictions, verites, seuil_iou=0.5):
    """predictions : liste de (boite, score) ; verites : liste de boîtes. Renvoie tp, fp, fn, precision, rappel."""
    # TODO 4
    predictions = sorted(predictions, key=lambda p: p[1], reverse=True)
    associe=[False]*len(verites)
    tp, fp=0, 0
    for boite, score in predictions :
        meilleur_iou, meilleur_j=0.0,-1
        for j, verite in enumerate(verites):
            if not associe[j]:
                v=iou(boite, verite)
                if v>meilleur_iou:
                    meilleur_iou, meilleur_j=v,j
        if meilleur_j>=0 and meilleur_iou>=seuil_iou:
            tp+=1
            associe[meilleur_j]=True
        else:
            fp+=1
    fn = len(verites)-tp
    precision=tp/(tp+fp) if tp + fp > 0 else 0.0
    rappel = tp/(tp+fn) if tp + fn > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "rappel": rappel}


_dossier = tp.RACINE / "projet" / "poids"
_dossier.mkdir(parents=True, exist_ok=True)
_chemin = _dossier / "brique2_yolov8n.pt"

if not _chemin.exists():
    _modele = tp.charger_yolo("yolov8n.pt")
    _modele.train(data=str(_config), epochs=20, imgsz=320, batch=16, workers=0, plots=False, amp=False, seed=0,
                  project=str(tp.SORTIES / "yolo"), name="brique2", exist_ok=True, verbose=False)
    shutil.copy(Path(_modele.trainer.save_dir) / "weights" / "best.pt", _chemin)
_modele = YOLO(str(_chemin))
_r = _modele.val(data=str(_config), split="test", imgsz=320, workers=0, plots=False, verbose=False)

# Même mesure pour les deux méthodes : une boîte est correcte si son IoU avec un défaut annoté atteint 0,3,
# quel que soit le type de défaut (la baseline ne sait pas le nommer).
def _compter(images, predictions):
    """Additionne vrais positifs, fausses alertes et oublis sur une liste d'images."""
    total = [0, 0, 0]
    for chemin, boites_scores in zip(images, predictions):
        res = evaluer_detections(boites_scores, list(tp.lire_annotations(chemin)[0]), seuil_iou=0.3)
        for k, cle in enumerate(("tp", "fp", "fn")):
            total[k] += res[cle]
    return total

def _garder(brutes, seuil):
    """Ne garde que les boîtes de YOLO dont le score atteint le seuil."""
    return [[(b, s) for b, s in zip(bx, sc) if s >= seuil] for bx, sc, _ in brutes]

def _baseline(images, sigma=25, k=2.0, aire=150):
    """Écart au fond local (flou gaussien d'écart-type sigma, en pixels), seuil à moyenne + k écarts-types,
    fermeture (dilatation puis érosion : bouche les petits trous, relie les morceaux proches), composantes."""
    sorties = []
    for chemin in images:
        gris = cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY).astype(np.float32)
        ecart = np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma))
        masque = cv2.morphologyEx((ecart > ecart.mean() + k * ecart.std()).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        sorties.append([(b, 1.0) for b in boites_depuis_masque(masque, aire)])
    return sorties

def _pr(c):
    return f"{c[0] / max(1, c[0] + c[1]):.1%} | {c[0] / max(1, c[0] + c[2]):.1%}"

# Hypothèse de coût : un défaut qui passe sans être vu coûte 10 fois plus
# qu'une fausse alerte envoyée à un opérateur pour vérification.
COUT_OUBLI, COUT_FAUSSE_ALERTE = 10, 1

def _cout(c):
    return COUT_OUBLI * c[2] + COUT_FAUSSE_ALERTE * c[1]


# Les réglages se choisissent sur la validation (coût le plus bas), puis on mesure une fois sur le test.
# La NMS de YOLO est ici agnostique (toutes les boîtes comparées entre elles, quelle que soit leur classe) :
# le comptage ignore le type de défaut, deux boîtes de types différents
# sur le même défaut compteraient sinon comme une fausse alerte.
_images_val, _images_neu = tp.lister_images(_cible, "val"), tp.lister_images(_cible, "test")
_brutes_val = tp.predictions_yolo(_modele, _images_val, conf=0.01, taille=320, agnostique=True)
_brutes_test = tp.predictions_yolo(_modele, _images_neu, conf=0.01, taille=320, agnostique=True)
_seuil = min([round(0.05 * k, 2) for k in range(1, 20)], key=lambda s: _cout(_compter(_images_val, _garder(_brutes_val, s))))
_reglages = [(s, k, a) for s in (5, 10, 25) for k in (1.5, 2.0, 2.5, 3.0) for a in (50, 150, 400)]
_reglage = min(_reglages, key=lambda r: _cout(_compter(_images_val, _baseline(_images_val, *r))))
_c_baseline = _compter(_images_neu, _baseline(_images_neu, *_reglage))
_c_yolo = _compter(_images_neu, _garder(_brutes_test, _seuil))

print(f"Baseline classique (écart au fond local, flou {_reglage[0]}, seuil {_reglage[1]} écarts-types, aire {_reglage[2]} px) : {_pr(_c_baseline)}")
print(f"YOLOv8n, 20 époques, 320 px, seuil de confiance {_seuil:.2f} : {_pr(_c_yolo)} | mAP@0.5 {_r.box.map50:.3f}")

print(f"Coût sur le test : baseline {_cout(_c_baseline)}, YOLO {_cout(_c_yolo)}")
for c, ap in zip(_r.box.ap_class_index, _r.box.ap50):
    print(tp.NEU_CLASSES[c], round(float(ap), 3))

# Le rappel type par type au seuil retenu (le type est celui de l'image, donné par le nom du fichier)
_pred_baseline, _pred_yolo = _baseline(_images_neu, *_reglage), _garder(_brutes_test, _seuil)
print("\nType | rappel baseline | rappel YOLO | fausses boîtes YOLO par image")
for _t in tp.NEU_CLASSES:
    _i = [k for k, chemin in enumerate(_images_neu) if Path(chemin).stem.startswith(_t)]
    _b = _compter([_images_neu[k] for k in _i], [_pred_baseline[k] for k in _i])
    _y = _compter([_images_neu[k] for k in _i], [_pred_yolo[k] for k in _i])
    print(f"{_t:<15} | {_b[0] / (_b[0] + _b[2]):.0%} | {_y[0] / (_y[0] + _y[2]):.0%} | {_y[1] / len(_i):.1f}")
print(f"Toutes : {_c_yolo[1] / len(_images_neu):.1f} fausses boîtes par image, {_c_yolo[2]} défauts oubliés sur {_c_yolo[0] + _c_yolo[2]}")

# Une image de test par type, tirée au hasard : défauts annotés en vert, boîtes de YOLO en rouge
import matplotlib.pyplot as plt
_rng = np.random.default_rng(0)
_fig, _axes = plt.subplots(2, 3, figsize=(8, 5.6))
for _ax, _t in zip(_axes.ravel(), tp.NEU_CLASSES):
    _k = int(_rng.choice([k for k, chemin in enumerate(_images_neu) if Path(chemin).stem.startswith(_t)]))
    _ax.imshow(tp.lire_image_rgb(_images_neu[_k]))
    for _boites, _couleur in ((list(tp.lire_annotations(_images_neu[_k])[0]), "lime"), ([b for b, _ in _pred_yolo[_k]], "red")):
        for x1, y1, x2, y2 in _boites:
            _ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=_couleur, linewidth=1.5))
    _ax.set_title(_t, fontsize=10)
    _ax.axis("off")
_fig.tight_layout()
_fig.savefig(tp.SORTIES / "brique2_exemples.png", dpi=150)
