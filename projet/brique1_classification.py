import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique à nommer",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    # Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return mo, np, plt, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique 1 : classification

    **Groupe :** ... · **Membres :** ...

    **Mode d'emploi de ce modèle**

    - Copiez ce fichier dans `projet/` (par exemple sous le nom indiqué à la fin du TD,
      `brique1_classification.py` ; le sujet est dans `projet/SUJET.md`),
      puis ouvrez la copie : `marimo edit projet/brique1_classification.py`.
    - Les fonctions fournies restent accessibles par `tp.` (chargement des données, affichage, cache).
      Les fonctions que vous avez écrites dans un TD ne s'importent pas d'un notebook à l'autre : copiez dans
      une cellule de cette brique celles dont vous avez besoin.
    - Dans une cellule, une variable dont le nom commence par un tiret bas reste locale à la cellule.
    - Fixez les graines (`tp.fixer_graine(0)`) et gardez les résultats des calculs longs
      (`tp.sauver_cache`, `tp.charger_cache`) pour ne pas les relancer à chaque ouverture.
    - Ne réglez rien sur le jeu de test : gardez une partie des données pour la validation, et ne mesurez sur
      le test qu'une fois vos choix faits.
    - Remplacez les `...` par votre travail et supprimez ce mode d'emploi avant le rendu.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. La question et les données

    Quelle question métier cette brique traite-t-elle ? Quelles données, en quelle quantité, comment
    sont-elles découpées (entraînement, validation, test) ?

    Le besoin métier est de pouvoir détecter automatiquement les défauts sur les tôles d'une usine grâce à un modèle de vision. Pour ce faire, on a 900 images de tôles, dont 600 en test, 120 en validation et 180 en entraînement.
    """)
    return


@app.cell
def _(tp):
    # Chargement et découpage des données. Exemple pour les images NEU (voir outils/tp_utils.py) :
    # (images_train, y_train, images_val, y_val, images_test, y_test,
    #  noms) = tp.charger_neu(n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)
    dossier_donnees = tp.DONNEES
    (images_train, y_train, images_val, y_val, images_test, y_test, noms) = tp.charger_neu(n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)

    print ("types de défaut :", noms)
    print("Train :", len(images_train))
    print("Validation :", len(images_val))
    print("Test :", len(images_test))
    return images_test, images_train, images_val, noms, y_test, y_train, y_val


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. La baseline classique

    Une méthode sans réseau de neurones, raisonnable pour ce problème : laquelle, pourquoi, quel score ?

    On a utilisé un HOG + histogrammes de couleur, puis un SVM. On a testé le LBP à la place de l'histogramme de couleurs mais les résultats étaient moins satisfaisants (77,5% d'accuracy de validation pour le LBP contre 84,2% pour les couleurs) donc on est restés sur la méthode du TODO

    //à vérifier
    """)
    return


@app.cell
def _(
    images_test,
    images_train,
    images_val,
    mo,
    np,
    tp,
    y_test,
    y_train,
    y_val,
):
    # Votre baseline : remplacez cette ligne par votre code ; réglez-la sur la validation,
    # puis gardez son score sur le test, mesuré une seule fois.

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
    _f_tr = np.stack([descripteurs_classiques(_ds_tr.image_brute(i)) for i in mo.status.progress_bar(range(len(_ds_tr)), title="Descripteurs (entraînement)")])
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
    mo.output.append(mo.md(f"Essai HOG + LBP : accuracy de validation = **{_acc_lbp:.1%}** (meilleur C parmi 1, 10 et 100)."))

    _f_te = np.stack([descripteurs_classiques(tp.DatasetImages(images_test, y_test, transform=lambda x: x).image_brute(i)) for i in range(len(images_test))])
    score_baseline = float(np.mean(svm_classique.predict(_f_te) == np.asarray(y_test)))
    mo.output.append(mo.md(f"Baseline classique : accuracy de validation = **{_acc_va:.1%}** (C = {_C}, choisi sur la validation parmi 1, 10 et 100)."))
    return (
        C_baseline,
        SVC,
        StandardScaler,
        descripteurs_classiques,
        make_pipeline,
        score_baseline,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. L'approche par deep learning

    Quel modèle, quelle stratégie d'adaptation, quels réglages essayés (comparés sur la validation) ?

    On a utilisé EfficientNetB0 parce qu'on a vu que c'était le moins lourd en TD, et on essayé la feature extraction, d'abord avec un réseau figé, puis en coupant le réseau plus tôt, et enfin on a testé le fine-tuning. Pour ce dernier, on a testé sur 3 epochs avec un learning rate de 3e-3 pour la tête et 3e-4 pour le backbone. On est passé de 160 pixels à 224 pixels comme le feature extraction pour avoir de meilleurs résultats. Mais on garde quand même la feature extraction qui obtient de meilleurs résultats (0.975 d'accuracy de validation)
    """)
    return


@app.cell
def _(
    StandardScaler,
    images_test,
    images_train,
    images_val,
    make_pipeline,
    mo,
    noms,
    np,
    torch,
    tp,
    y_test,
    y_train,
    y_val,
):
    # Votre modèle : remplacez cette ligne par votre code ; réglez-le sur la validation,
    # puis gardez son score sur le test, mesuré une seule fois.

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
            for _ep in mo.status.progress_bar(range(3), title=f"Fine-tuning, {_n} étage(s) dégelé(s)"):
                entrainer_une_epoque(_m, _chargeur, _opt, _crit, _dev)
            torch.save({k: v.cpu() for k, v in _m.state_dict().items()}, _chemin)
        _m = _m.to(_dev).eval()
        _pred, _ = tp.predire(_m, _ds_va)
        _acc = float(np.mean(_pred == np.asarray(y_val)))
        modeles_ft[_n] = _m
        resultats_ft.append({"étages dégelés": _n, "accuracy validation": round(_acc, 3)})


    tp.tableau([{"méthode": "A : feature extraction (sortie finale)", "accuracy validation": round(float(_acc_deep), 3)},
                {"méthode": "B : feature extraction (features[:6])", "accuracy validation": round(float(_acc_bas), 3)}]
               + [{"méthode": f"C : fine-tuning, {r['étages dégelés']} étage(s) dégelé(s)",
                   "accuracy validation": r["accuracy validation"]} for r in resultats_ft], mo)
    return (
        LogisticRegression,
        clf_retenu,
        modeles_ft,
        retirer_tete,
        score_modele,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Résultats et analyse

    Tableau comparatif (mêmes données, même métrique pour toutes les méthodes), cas d'échec, seuil ou réglage
    retenu et sa justification en termes de coût métier.

    Sur les images de test, la baseline a 87,8% d'accuracy et l'efficientNet 98,8%. Sur les 120 images de validation on a que 3 erreurs, qui correspondent surtout à des inclusions prises pour des scratches (voir matrice de confusion). On ne choisit pas de seuil, le modèle prend le type le plus probable. Tous les réglages ont été choisis sur validation.
    """)
    return


@app.cell
def _(
    C_baseline,
    LogisticRegression,
    SVC,
    StandardScaler,
    clf_retenu,
    descripteurs_classiques,
    images_val,
    make_pipeline,
    mo,
    modeles_ft,
    noms,
    np,
    plt,
    retirer_tete,
    score_baseline,
    score_modele,
    torch,
    tp,
    y_val,
):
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
    mo.output.append(_fig)

    _pred_va = clf_retenu.predict(_e_va) 
    _matrice, _fig_conf = tp.matrice_confusion(y_val, _pred_va, noms)
    mo.output.append(_fig)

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

    tableau_final = [
        {"méthode": "baseline classique", "score sur le test": score_baseline},
        {"méthode": "deep learning", "score sur le test": score_modele},
    ]


    mo.vstack([_fig, _fig_conf, _fig_gc, tp.tableau(tableau_final, mo)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Fiche de décision

    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Reconnaître le type de défaut d'une tôle |
    | Baseline classique et son score | HOG + couleur + SVM, 87,8 % en test |
    | Modèle retenu et pourquoi | EfficientNetB0 en feature extraction car meilleur en validation |
    | Métrique principale et score obtenu | Accuracy de test : 98,8% |
    | Seuil ou réglage retenu, justification métier | Pas de seuil, réglages choisis sur validation |
    | Coût (annotation, entraînement, inférence, matériel) | 30 images annotés par type, pas d'entraînement du réseau, pas de grosses contraintes CPU |
    | Principaux cas d'échec | Inclusions prises pour des scratches |
    | Le deep learning est-il justifié ici ? | Oui car on a +11% sur le test par rapport à la baseline |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Non, parce que le modèle reconnait le type de défaut mais ne le localise pas forcément sur la tôle |
    """)
    return


if __name__ == "__main__":
    app.run()
