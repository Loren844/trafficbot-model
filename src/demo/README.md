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
de confiance.

Remarque : les poids actuels sortent du pré-entraînement sur les crops MTSD, donc seuls les 4 panneaux sont
appris (aucun exemple de feu), sur des photos de rue. Il faut s'attendre à peu de détections sur des
panneaux imprimés avant le réglage fin.
