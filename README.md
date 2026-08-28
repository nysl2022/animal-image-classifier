# Classification d'images multi-classes : ce que coûte vraiment un CNN entraîné from scratch

Classification de 90 espèces animales à partir de photographies, avec une question posée dès le départ : sur un jeu de données de cette taille, est-ce que construire un réseau convolutif de zéro peut rivaliser avec un modèle pré-entraîné ?

La réponse est mesurée, pas supposée. Trois modèles sont entraînés dans des conditions strictement identiques, puis comparés sur huit axes : exactitude, F1, top-k, écart train/validation, nombre de paramètres, taille sur disque, temps d'inférence et zones d'attention visualisées par Grad-CAM.

**Résultat principal : 39,72 % pour le CNN entraîné de zéro, 86,94 % pour MobileNetV2 en transfer learning, avec six fois moins de paramètres entraînables et un temps d'inférence plus court.**

---

## Le problème

Le jeu de données contient environ 5 400 images réparties sur 90 classes, soit à peu près 60 images par espèce. C'est un régime de données faible pour de la vision : le nombre de classes est élevé, le nombre d'exemples par classe est bas, et plusieurs espèces se ressemblent visuellement.

Dans cette configuration, l'intuition courante consiste à ajouter de la régularisation et de l'augmentation de données pour combattre le surapprentissage. Ce projet teste cette intuition et montre où elle s'arrête.

## Données

| | |
|---|---|
| Source | Animal Image Dataset - 90 Different Animals (Kaggle, `iamsouravbanerjee`) |
| Classes | 90 espèces |
| Répartition | 80 % entraînement / 20 % validation, `seed = 123` |
| Volume | 135 lots d'entraînement, 34 lots de validation (taille de lot 32) |
| Résolution | 224 × 224 × 3 |

Le partitionnement est fixé par une graine unique et réutilisé à l'identique pour les trois modèles. Sans cela, la comparaison n'aurait aucune valeur : un écart de quelques points pourrait venir du découpage et non de l'architecture.

Le pipeline `tf.data` applique `shuffle → cache → prefetch` avec `AUTOTUNE`, et le mélange n'est jamais appliqué au jeu de validation.

## Les trois modèles

### V1 - CNN from scratch

Quatre blocs convolutifs (32/64, 128/128, 256/256, 512/512), chacun terminé par un `MaxPooling`. Trois choix méritent d'être explicités :

- **Une `BatchNormalization` après chaque couche de convolution**, pas une sur deux. Normaliser un bloc sur deux laisse les activations dériver dans la couche non normalisée et annule une partie du bénéfice.
- **Un dropout progressif** (0,15 → 0,25 → 0,30 → 0,40) qui augmente avec la profondeur. Les premiers blocs apprennent des motifs bas niveau, contours et textures, qu'il n'y a aucun intérêt à perturber. Le risque de mémorisation se situe dans les couches profondes et dans la tête dense, c'est là que la régularisation est concentrée.
- **`GlobalAveragePooling2D` plutôt qu'un `Flatten`** avant la tête dense. Un `Flatten` sur une carte 14 × 14 × 512 produirait plus de cent mille entrées vers la première couche dense et ferait exploser le nombre de paramètres sans gain d'information.

Trois rappels encadrent l'entraînement : arrêt anticipé sur `val_accuracy` avec `patience = 15` et restauration des meilleurs poids, réduction du taux d'apprentissage par moitié après cinq époques sans progrès, et sauvegarde automatique du meilleur état.

Total : 5 092 762 paramètres, dont 5 087 962 entraînables.

### V2 - Le même réseau, avec augmentation de données

Architecture identique au bit près, à laquelle s'ajoute en tête un bloc d'augmentation : retournement horizontal, rotation, zoom, translation, luminosité et contraste aléatoires. 

Isoler une seule variable entre V1 et V2 est ce qui rend la comparaison interprétable : l'écart observé ne peut venir que de l'augmentation.

### V3 - MobileNetV2 en transfer learning

MobileNetV2 pré-entraîné sur ImageNet, tête de classification retirée, poids gelés. Une tête dense personnalisée est greffée dessus (512 → 256 → 90) avec normalisation et dropout.

Un détail conditionne tout le reste : `preprocess_input` est appliqué avant le réseau. MobileNetV2 attend des valeurs dans l'intervalle [-1, 1], pas [0, 1]. Réutiliser le `Rescaling(1./255)` des modèles V1 et V2 aurait alimenté le réseau avec une distribution différente de celle sur laquelle il a été entraîné, et dégradé silencieusement les performances sans lever la moindre erreur.

Total : 3,07 millions de paramètres, dont seulement 0,81 million entraînable.

---

## Résultats

Tous les chiffres proviennent des sorties d'exécution du notebook, sur GPU Tesla T4, TensorFlow 2.20.

| Modèle | Exactitude val. | F1 macro | F1 pondéré | Top-3 | Top-5 | Écart train/val | Paramètres | Entraînables | Taille | Inférence (lot de 8) |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN V1, sans augmentation | 39,72 % | 0,3861 | 0,3907 | 56,94 % | 66,94 % | +36,00 pts | 5,09 M | 5,09 M | 61,2 Mo | 108,8 ± 8,5 ms |
| CNN V2, avec augmentation | 35,56 % | 0,3405 | 0,3482 | 54,72 % | 65,28 % | +25,60 pts | 5,09 M | 5,09 M | 61,2 Mo | 110,4 ± 4,5 ms |
| **MobileNetV2, transfer learning** | **86,94 %** | **0,8621** | **0,8680** | **96,30 %** | **97,69 %** | **−3,87 pts** | 3,07 M | **0,81 M** | **19,4 Mo** | **90,5 ± 5,6 ms** |

Meilleure époque : 70 pour V1, 86 pour V2, **15 pour V3**.

### Ce que ces chiffres racontent

**L'augmentation de données a fait baisser l'exactitude.** V2 perd 4,16 points par rapport à V1. C'est contre-intuitif, et c'est le résultat le plus instructif du projet.

L'explication apparaît dans la colonne de l'écart train/validation. V1 atteint 75,7 % en entraînement pour 39,7 % en validation, soit 36 points d'écart : le réseau mémorise. V2 tombe à 61,2 % en entraînement pour 35,6 % en validation, soit 25,6 points. L'augmentation a donc bien fait ce qu'on lui demandait, elle a réduit le surapprentissage de plus de dix points.

Mais elle l'a fait en rendant la tâche d'entraînement plus difficile, et avec 60 images par classe le réseau n'avait pas la marge nécessaire pour absorber cette difficulté supplémentaire. L'augmentation traite un symptôme, le surapprentissage, sans traiter la cause, qui est le manque de données. Sur ce jeu, les deux effets se compensent et le solde est négatif.

**L'écart négatif de V3 n'est pas une anomalie.** MobileNetV2 affiche 83,1 % en entraînement contre 86,9 % en validation. L'augmentation et le dropout ne sont actifs qu'en phase d'entraînement : le modèle est évalué sur des images bruitées pendant l'apprentissage et sur des images propres en validation. Un écart négatif signale ici l'absence totale de surapprentissage, pas une erreur de mesure.

**Le top-3 de MobileNetV2 atteint 96,30 %.** Sur 90 classes dont plusieurs sont visuellement proches, cette métrique est plus honnête que le top-1 pour juger de l'utilité réelle du modèle. Elle indique que dans la quasi-totalité des cas, la bonne espèce figure parmi les trois premières propositions.

**Le meilleur modèle est aussi le plus léger et le plus rapide.** 19,4 Mo contre 61,2 Mo, et 90,5 ms contre 108,8 ms sur un lot de huit images. La supériorité du transfer learning ne se paie donc pas en coût de déploiement, elle le réduit. Le benchmark applique une passe de chauffe puis moyenne trente exécutions, sans quoi la première inférence, qui inclut la compilation du graphe, fausserait la mesure.

**Convergence.** V3 atteint son optimum à l'époque 15, contre 70 et 86 pour les modèles entraînés de zéro. À durée d'époque comparable, cela représente un ordre de grandeur de moins en temps de calcul.

---

## Au-delà de l'exactitude

L'exactitude seule ne dit pas où un modèle se trompe ni pourquoi c'est pourquoi nous avons éffectué cinq analyses complémentaires  sur les trois modèles:

**Precision, rappel et F1, en macro et en pondéré.** L'écart entre les deux moyennes révèle si les erreurs se concentrent sur les classes peu représentées. La proximité des deux valeurs pour MobileNetV2 (0,8621 et 0,8680) indique une performance homogène entre espèces, sans classe sacrifiée.

**Matrices de confusion normalisées sur les 15 classes les plus représentées.** Afficher 90 × 90 cases produit une image illisible. La restriction aux quinze classes principales, avec normalisation par ligne, permet de lire les confusions systématiques entre espèces proches.

**Top-k accuracy pour k = 1, 3 et 5.** Métrique adaptée aux problèmes à grand nombre de classes.

**Écart train/validation à la meilleure époque**, avec code couleur par seuil de gravité. C'est ce qui a permis de diagnostiquer le comportement de V2.

**Grad-CAM sur les trois modèles, appliqué aux mêmes images.** Superposition des cartes de gradient sur les images d'origine pour visualiser les zones qui déclenchent la prédiction. Pour MobileNetV2, la couche `Conv_1` est ciblée explicitement, avec repli automatique sur la dernière couche convolutive détectée si elle est introuvable.

---

## Limites

Ces limites sont réelles et connues. Elles sont listées ici plutôt qu'omises.

- **Pas de jeu de test indépendant.** Le partitionnement est en deux parties, entraînement et validation. Or le même jeu de validation sert à l'arrêt anticipé, à la sélection du meilleur état et au report final. Les chiffres publiés portent donc un léger biais optimiste. Un découpage en trois jeux corrigerait ce point.
- **`shuffle` est appliqué avant `cache`.** L'ordre mélangé est donc figé et réutilisé à chaque époque. Placer `cache` avant `shuffle` restaurerait un mélange réellement différent d'une époque à l'autre.
- **Le fine-tuning n'a pas été effectué.** Seule la phase d'extraction de caractéristiques est réalisée, avec un socle entièrement gelé. Dégeler les dernières couches convolutives avec un taux d'apprentissage réduit devrait apporter plusieurs points supplémentaires.
- **Un seul modèle pré-entraîné testé.** EfficientNet et ResNet n'ont pas été comparés à MobileNetV2.
- **Une seule graine.** Les écarts constatés ne sont pas accompagnés d'un intervalle de confiance obtenu par répétition.

## Perspectives

Fine-tuning progressif de MobileNetV2, comparaison avec EfficientNetB0, répétition sur trois graines pour borner la variabilité, ajout d'un jeu de test indépendant.

## Reproduire

```bash
pip install -r requirements.txt
jupyter notebook comparaison_cnn_transfer_learning.ipynb
```

Le notebook a été exécuté sur Kaggle avec accélération GPU. Les chemins pointent vers `/kaggle/input` et sont à adapter pour une exécution locale. Comptez environ deux heures d'entraînement complet sur T4 pour les trois modèles.

Les trois modèles sont exportés au format `.keras` avec la liste des classes en `class_names.json`, prêts pour une application de démonstration.

Si ce README vous a aidé ou si vous avez des questions, n’hésitez pas à nous contacter (ou à laisser une ⭐ sur le dépôt, ça fait toujours plaisir).

## Auteur

Steve Nintedem - [LinkedIn](https://www.linkedin.com/in/steve-nintedem-7029a7293) - [GitHub](https://github.com/nysl2022)

Cédric Moune - [GitHub](https://github.com/mouneced157-ai)
