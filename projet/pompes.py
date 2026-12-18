import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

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

_X_train, _X_val, _X_test = np.concatenate(_tr_va + _tr_te), np.concatenate(_te_va), np.concatenate(_te_te)
_y_va, _y_te = np.concatenate(_ye_va), np.concatenate(_ye_te)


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

def _choisir_seuil(scores):
    """Le seuil (un centile des scores de validation) qui donne le coût le plus bas sur valve1."""
    candidats = np.percentile(scores, _centiles)
    couts = [_cout_total(_decouper(scores, _te_va), _ye_va, s) for s in candidats]
    i = int(np.argmin(couts))
    return candidats[i], int(_centiles[i]), couts[i]


# Les deux références classiques (mêmes calculs que tp.scores_classiques, mais avec des réglages à choisir)
_a = _X_train.reshape(len(_X_train), -1)

def _scores_acp(variance):
    """Erreur de reconstruction par une ACP qui garde cette part de la variance : scores de validation et de test."""
    pca = PCA(variance, random_state=0).fit(_a)
    print(f"   ACP, {variance:.0%} de la variance : {pca.n_components_} composantes")
    return [((b - pca.inverse_transform(pca.transform(b))) ** 2).mean(1)
            for b in (_X_val.reshape(len(_X_val), -1), _X_test.reshape(len(_X_test), -1))]

def _scores_iforest(n_arbres, taille):
    """Score d'anomalie d'une Isolation Forest : scores de validation et de test."""
    foret = IsolationForest(n_estimators=n_arbres, max_samples=taille, random_state=0).fit(_a)
    return [-foret.score_samples(b) for b in (_X_val.reshape(len(_X_val), -1), _X_test.reshape(len(_X_test), -1))]

# Réglage des références sur la validation seulement (valve1), avec le coût
_scores_va, _scores_te = {}, {}
for _n, _fonction, _reglages in (("ACP (classique)", _scores_acp, [(0.1,), (0.2,), (0.3,), (0.5,), (0.7,), (0.8,), (0.9,), (0.95,), (0.99,)]),
                                 ("Isolation Forest (classique)", _scores_iforest, [(200, 256), (200, 1024), (500, 256), (500, 1024)])):
    _essais = {r: _fonction(*r) for r in _reglages}
    _couts = {r: _choisir_seuil(_essais[r][0])[2] for r in _reglages}
    print(_n, "| coût de validation selon le réglage :", _couts)
    _r = min(_couts, key=_couts.get)
    print("   réglage retenu :", _r)
    _scores_va[_n], _scores_te[_n] = _essais[_r]

tp.fixer_graine(0)
_ae, _ = tp.entrainer_autoencodeur(AutoencodeurConv(_X_train.shape[2]), _X_train, epoques=30)
_scores_va["Autoencodeur (deep learning)"] = erreur_reconstruction(_ae, _X_val)
_scores_te["Autoencodeur (deep learning)"] = erreur_reconstruction(_ae, _X_test)

# L'autoencodeur dépend du tirage de départ : on regarde de combien, sur la validation seulement (on garde la graine 0)
_couts = []
for _graine in range(5):
    tp.fixer_graine(_graine)
    _essai, _ = tp.entrainer_autoencodeur(AutoencodeurConv(_X_train.shape[2]), _X_train, epoques=30)
    _couts.append(_choisir_seuil(erreur_reconstruction(_essai, _X_val))[2])
print("Autoencodeur | coût de validation avec 5 graines différentes :", _couts)

for _n in _scores_va:
    print(_n, "| validation :", tp.bilan_detection(_scores_va[_n], _y_va))

# Deux repères : une alarme allumée en permanence, et pas d'alarme du tout
print("Repères sur le test : toujours alerter = coût", _cout_total([np.ones(len(y)) for y in _ye_te], _ye_te, 0.5),
      "| ne jamais alerter = coût", _cout_total([np.zeros(len(y)) for y in _ye_te], _ye_te, 0.5))

def _analyse_alarmes(scores_par_exp, etiquettes_par_exp, seuil):
    """Part du temps normal passée en alarme, avant et après l'anomalie, et délai quand l'alarme ne sonnait pas déjà."""
    avant, apres, deja, delais = [], [], 0, []
    for s, y in zip(scores_par_exp, etiquettes_par_exp):
        alertes, anomalie = s > seuil, np.flatnonzero(y == 1)
        debut, fin = anomalie[0], anomalie[-1]
        avant += alertes[:debut].tolist()
        apres += alertes[fin + 1:].tolist()
        vues = np.flatnonzero(alertes & (y == 1))
        if debut > 0 and alertes[debut - 1]:
            deja += 1                       # l'alarme sonnait déjà : le délai de 0 s ne veut rien dire
        elif len(vues) > 0:
            delais.append(int((vues[0] - debut) * _pas))
    return np.mean(avant), np.mean(apres), deja, delais

_detail = {}
for _n in _scores_va:
    _st = _decouper(_scores_te[_n], _te_te)
    # Le seuil est choisi sur la validation (valve1), avec le coût, puis appliqué tel quel au test
    _seuil, _centile, _cout_va = _choisir_seuil(_scores_va[_n])
    _detail[_n] = [_par_experience(s, y, _seuil) for s, y in zip(_st, _ye_te)]
    _vues = [d[0] for d in _detail[_n] if d[0] is not None]
    _p, _r = precision_rappel(_scores_te[_n], _y_te, _seuil)
    _avant, _apres, _deja, _delais = _analyse_alarmes(_st, _ye_te, _seuil)
    print(f"{_n} : centile {_centile}, coût validation {_cout_va}")
    print(f"    test : {sum(_vues)}/{len(_vues)} anomalies vues, {sum(d[1] for d in _detail[_n])} minutes de fausse alerte, "
          f"coût {_cout_total(_st, _ye_te, _seuil)} | "
          f"AP {tp.bilan_detection(_scores_te[_n], _y_te)['précision moyenne (AP)']}, précision {_p:.0%}, rappel {_r:.0%} (par fenêtre)")
    print(f"    temps normal en alarme : {_avant:.0%} avant l'anomalie, {_apres:.0%} après | alarme déjà active au début de "
          f"l'anomalie : {_deja} fois | délai médian sinon : {np.median(_delais) if _delais else float('nan'):.0f} s")

# Le détail, expérience par expérience (vue ou non, fausses alertes, délai en secondes)
print("\nexpérience   | " + " | ".join(_detail))
for _k, _nom in enumerate(_noms_te):
    print(f"{_nom:<12} | " + " | ".join(f"{'vue' if d[_k][0] else ('—' if d[_k][0] is None else 'MANQUÉE')}, "
                                         f"{d[_k][1]} min de fausse alerte, délai {d[_k][2] if d[_k][2] is not None else '—'}"
                                         for d in _detail.values()))

# La méthode retenue est celle qui coûte le moins cher sur la validation.
# Son score dans le temps : une expérience bien détectée et celle qui est ratée
import matplotlib.pyplot as plt
_n = min(_scores_va, key=lambda n: _choisir_seuil(_scores_va[n])[2])
print("\nMéthode retenue sur la validation :", _n)
_seuil, _st = _choisir_seuil(_scores_va[_n])[0], _decouper(_scores_te[_n], _te_te)
_fig, _axes = plt.subplots(1, 2, figsize=(8, 2.8))
for _ax, _nom in zip(_axes, ("other n°10", "other n°13")):
    _k = _noms_te.index(_nom)
    _t = 400 + np.arange(len(_st[_k])) * _pas
    _ax.plot(_t, _st[_k], linewidth=1.2, label="score")
    _ax.axhline(_seuil, color="red", linestyle="--", linewidth=1, label="seuil d'alerte")
    _anomalie = np.flatnonzero(_ye_te[_k] == 1)
    _ax.axvspan(_t[_anomalie[0]], _t[_anomalie[-1]], color="orange", alpha=0.25, label="anomalie réelle")
    _ax.set_yscale("log")
    _ax.set_title(_nom, fontsize=10)
    _ax.set_xlabel("temps (s)")
_axes[0].set_ylabel("erreur de reconstruction")
_axes[0].legend(fontsize=7)
_fig.tight_layout()
_fig.savefig(tp.SORTIES / "brique3_scores.png", dpi=150)
