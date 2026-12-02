# demo

`webcam.py` : démo en direct du détecteur sur la webcam du PC. Affiche les boîtes avec la classe et la
confiance, le FPS et la latence (prétraitement, inférence + NMS, p50 / p95 sur les 100 dernières images).

Prétraitement identique à celui du modèle exporté sur le robot : letterbox carré `imgsz × imgsz` (rapport
d'aspect conservé, bandes grises 114), BGR → RGB, valeurs dans [0, 1]. Par défaut sur **CPU**, comme le Pi 4.

## Lancer

Depuis la racine du dépôt, dans le venv :

```bash
python src/demo/webcam.py                                   # poids 320 (runs/train/pretrain_mtsd/yolo11n_320)
python src/demo/webcam.py --imgsz 640                       # variante 640
python src/demo/webcam.py --weights chemin/vers/best.pt --imgsz 320 --conf 0.4
python src/demo/webcam.py --device 0                        # GPU
python src/demo/webcam.py --source 1                        # autre caméra, ou un fichier vidéo
python src/demo/webcam.py --no-show --max-frames 50         # test sans fenêtre
```

Touches : `q` / Échap pour quitter, `s` pour une capture (dans `runs/demo/`), `+` / `-` pour changer le seuil
de confiance, `r` pour remettre les effets à zéro, `p` pour afficher les effets courants sous forme `--fx`.

## Effets caméra

La fenêtre « Camera effects » a un curseur par effet, appliqué à l'image **avant** le prétraitement (le modèle
voit donc l'image dégradée). La valeur neutre de chaque curseur laisse l'image intacte. Le temps des effets
est affiché à part et n'entre pas dans la latence.

| Effet | Plage | Neutre | Ce qu'il simule |
| --- | --- | --- | --- |
| `shake` | 0 – 30 | 0 | vibrations de la caméra (translation + roulis aléatoires, avec le flou de bougé associé) |
| `motion_blur` | 0 – 40 | 0 | flou de mouvement horizontal (robot qui avance ou tourne) |
| `defocus` | 0 – 15 | 0 | image floue (mise au point) |
| `resolution` | 10 – 100 | 100 | capteur de plus basse résolution (% de la taille) |
| `brightness` | -120 – 120 | 0 | exposition (décalage de luminosité) |
| `contrast` | 0 – 300 | 100 | contraste (%) |
| `gamma` | 20 – 300 | 100 | courbe d'exposition (×100) : tons moyens plus sombres ou plus clairs |
| `saturation` | 0 – 300 | 100 | saturation (%) |
| `hue` | -30 – 30 | 0 | décalage de teinte (degrés) |
| `temperature` | -100 – 100 | 0 | balance des blancs : lumière froide (< 0) ou chaude (> 0) |
| `vignette` | 0 – 100 | 0 | assombrissement des coins (objectif) |
| `noise` | 0 – 60 | 0 | bruit du capteur (faible lumière) |
| `jpeg` | 5 – 100 | 100 | artefacts de compression JPEG (qualité) |

Les mêmes réglages se passent en ligne de commande, par exemple pour rejouer une condition ou tester sans
fenêtre :

```bash
python src/demo/webcam.py --fx "shake=8,brightness=-60,noise=20"
python src/demo/webcam.py --no-fx-panel        # pas de fenêtre de curseurs
```

Remarque : les poids actuels sortent du pré-entraînement sur les crops MTSD, donc seuls les 4 panneaux sont
appris (aucun exemple de feu), sur des photos de rue. Il faut s'attendre à peu de détections sur des
panneaux imprimés avant le réglage fin.
