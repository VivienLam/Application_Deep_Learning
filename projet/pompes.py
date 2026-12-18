import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "outils"))
import tp_utils as tp


class AutoencodeurConv(nn.Module):
    def __init__(self, canaux):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),   # longueur divisée par 2
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),       # encore divisée par 2
            nn.Conv1d(32, 8, 3, padding=1))                             # le code : 8 canaux
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),   # longueur multipliée par 2
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, canaux, 3, padding=1))

    def forward(self, x):                   # x : (lot, temps, canaux)
        code = self.encodeur(x.transpose(1, 2))
        return self.decodeur(code).transpose(1, 2)


def erreur_reconstruction(modele, X):
    """Une erreur quadratique moyenne par fenêtre : tableau numpy de forme (N,)."""
    # TODO 7
    parametres = list(modele.parameters())
    appareil = parametres[0].device if parametres else "cpu"
    x = torch.as_tensor(X, dtype=torch.float32).to(appareil)
    with torch.no_grad():
        reconstruction = modele(x)
    erreur = ((reconstruction - x) ** 2).mean(dim=(1, 2))
    return erreur.cpu().numpy()


def precision_rappel(scores, etiquettes, seuil):
    """Renvoie (precision, rappel) pour les alertes scores > seuil."""
    # TODO 8
    alertes = scores > seuil
    vrais_positifs = (alertes & (etiquettes == 1)).sum()
    n_alertes = alertes.sum()
    n_anomalies = (etiquettes == 1).sum()
    precision = vrais_positifs / n_alertes if n_alertes > 0 else 0
    rappel = vrais_positifs / n_anomalies if n_anomalies > 0 else 0
    return precision, rappel


skab = tp.charger_skab()
print("anomalies dans les 400 premières secondes :", [int(df["anomaly"][:400].sum()) for df in skab["valve1"] + skab["valve2"] + skab["other"]])
_T, _pas = 32, 4

def _fenetres(df, debut=0, fin=None, stats=None):
    _v = df[tp.SKAB_CAPTEURS].to_numpy(dtype=np.float32)
    _mu, _sd = stats
    _x = tp.fenetres_glissantes(((_v - _mu) / _sd)[debut:fin], _T, _pas)
    _y = tp.fenetres_glissantes(df["anomaly"].to_numpy()[debut:fin], _T, _pas).mean(axis=1) > 0.5
    return _x, _y.astype(int)


# Protocole B : le « normal » est le début de chaque expérience (400 premières secondes)
def _protocole_b(experiences):
    _tr, _te, _ye = [], [], []
    for _df in experiences:
        _v = _df[tp.SKAB_CAPTEURS].to_numpy(dtype=np.float32)
        _s = (_v[:400].mean(0), _v[:400].std(0) + 1e-8)
        _tr.append(_fenetres(_df, 0, 400, _s)[0])
        _x, _y = _fenetres(_df, 400, None, _s)
        _te.append(_x)
        _ye.append(_y)
    return _tr, _te, _ye

# Validation : valve1. Test : valve2 et other.
_tr_va, _te_va, _ye_va = _protocole_b(skab["valve1"])
_exp_te = [("valve2", i, df) for i, df in enumerate(skab["valve2"])] + [("other", i, df) for i, df in enumerate(skab["other"])]
# Les expériences dont l'anomalie commence avant 400 s ne peuvent pas servir au protocole B : on les écarte
_exp_te = [e for e in _exp_te if e[2]["anomaly"][:400].sum() == 0]
_tr_te, _te_te, _ye_te = _protocole_b([df for _, _, df in _exp_te])
_noms_te = [f"{g} n°{i + 1}" for g, i, _ in _exp_te]

def _comparer(X_train, X_val, X_test):
    tp.fixer_graine(0)
    _ae, _ = tp.entrainer_autoencodeur(AutoencodeurConv(X_train.shape[2]), X_train, epoques=30)
    _scores_va = {"Autoencodeur (deep learning)": erreur_reconstruction(_ae, X_val), **tp.scores_classiques(X_train, X_val)}
    _scores_te = {"Autoencodeur (deep learning)": erreur_reconstruction(_ae, X_test), **tp.scores_classiques(X_train, X_test)}
    return _scores_va, _scores_te

_scores_va, _scores_te = _comparer(np.concatenate(_tr_va + _tr_te), np.concatenate(_te_va), np.concatenate(_te_te))
_y_va, _y_te = np.concatenate(_ye_va), np.concatenate(_ye_te)

for _n in _scores_va:
    print(_n, "| validation :", tp.bilan_detection(_scores_va[_n], _y_va))


# Hypothèse de coût : une fausse alerte (déplacement d'un technicien) coûte 5, une panne non détectée coûte 100.
COUT_ALERTE, COUT_OUBLI = 5, 100

def _par_experience(scores, etiquettes, seuil):
    """Une expérience : anomalie vue ou non, nombre de fausses alertes, délai avant la première alerte (en s)."""
    alertes = scores > seuil
    fausses = (alertes & (etiquettes == 0)).astype(int)
    _bords = np.diff(np.concatenate([[0], fausses, [0]]))
    _debuts, _fins = np.flatnonzero(_bords == 1), np.flatnonzero(_bords == -1)
    n_fausses = int(np.ceil((_fins - _debuts) * _pas / 60).sum())   # une alarme sur du normal compte une fois par minute commencée
    if etiquettes.sum() == 0:
        return None, n_fausses, None
    vues = np.flatnonzero(alertes & (etiquettes == 1))
    if len(vues) == 0:
        return False, n_fausses, None
    return True, n_fausses, int((vues[0] - np.flatnonzero(etiquettes == 1)[0]) * _pas)

def _cout_total(scores_par_exp, etiquettes_par_exp, seuil):
    """Coût sur un groupe d'expériences : chaque fausse alerte coûte COUT_ALERTE, chaque anomalie manquée COUT_OUBLI."""
    cout = 0
    for s, y in zip(scores_par_exp, etiquettes_par_exp):
        vue, n_fausses, _ = _par_experience(s, y, seuil)
        cout += COUT_ALERTE * n_fausses + (COUT_OUBLI if vue is False else 0)
    return cout

def _decouper(scores, morceaux):
    """Redécoupe les scores mis bout à bout en une liste, une entrée par expérience."""
    return np.split(scores, np.cumsum([len(m) for m in morceaux])[:-1])

_centiles = np.arange(1, 100)
_detail = {}
for _n in _scores_va:
    _sv, _st = _decouper(_scores_va[_n], _te_va), _decouper(_scores_te[_n], _te_te)
    # Le seuil est choisi sur la validation (valve1), avec le coût
    _candidats = np.percentile(_scores_va[_n], _centiles)
    _couts_va = [_cout_total(_sv, _ye_va, s) for s in _candidats]
    _i = int(np.argmin(_couts_va))
    _seuil = _candidats[_i]
    # Puis on l'applique tel quel au test, une seule fois
    _detail[_n] = [_par_experience(s, y, _seuil) for s, y in zip(_st, _ye_te)]
    _vues = [d[0] for d in _detail[_n] if d[0] is not None]
    _delais = [d[2] for d in _detail[_n] if d[2] is not None]
    _p, _r = precision_rappel(_scores_te[_n], _y_te, _seuil)
    print(f"{_n} : centile {_centiles[_i]}, coût validation {_couts_va[_i]}")
    print(f"    test : {sum(_vues)}/{len(_vues)} anomalies vues, {sum(d[1] for d in _detail[_n])} fausses alertes, "
          f"délai médian {np.median(_delais) if _delais else float('nan'):.0f} s, coût {_cout_total(_st, _ye_te, _seuil)} | "
          f"AP {tp.bilan_detection(_scores_te[_n], _y_te)['précision moyenne (AP)']}, précision {_p:.0%}, rappel {_r:.0%} (par fenêtre)")

# Le détail, expérience par expérience (vue ou non, fausses alertes, délai en secondes)
print("\nexpérience   | " + " | ".join(_detail))
for _k, _nom in enumerate(_noms_te):
    print(f"{_nom:<12} | " + " | ".join(f"{'vue' if d[_k][0] else ('—' if d[_k][0] is None else 'MANQUÉE')}, "
                                         f"{d[_k][1]} fausse(s), délai {d[_k][2] if d[_k][2] is not None else '—'}"
                                         for d in _detail.values()))