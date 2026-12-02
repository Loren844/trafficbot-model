# data-prep

Prépare le dataset de détection (format YOLO) à partir de jeux publics : panneaux depuis le
[Mapillary Traffic Sign Dataset](https://www.mapillary.com/dataset/trafficsign) (MTSD), feux depuis le
[Bosch Small Traffic Lights Dataset](https://zenodo.org/records/12706046) (BSTLD). Scripts en Python 3.10+,
dépendances : `pip install -r requirements.txt` (Pillow, PyYAML).

## Classes

Définies une seule fois dans `classes.py` (ordre = identifiant YOLO) :

| id | classe | source |
| --- | --- | --- |
| 0 | `stop` | MTSD `regulatory--stop--g*` |
| 1 | `no_entry` | MTSD `regulatory--no-entry--g*` (pas `wrong-way`, panneau américain différent) |
| 2 | `no_turn_right` | MTSD `regulatory--no-right-turn--g*` |
| 3 | `no_turn_left` | MTSD `regulatory--no-left-turn--g*` |
| 4 | `red_light` | Gazebo + photos (BSTLD `Red`, plus utilisé) |
| 5 | `green_light` | Gazebo + photos (BSTLD `Green`, plus utilisé) |

## Arborescence

```
data/
  raw/mtsd/        archive MTSD (téléchargement manuel, compte Mapillary requis)
  raw/bstld/       archives BSTLD décompressées
  interim/<src>/   images/, labels/, index.jsonl   (sortie des convertisseurs)
  processed/<v>/   dataset figé : images/{train,val,test}, labels/..., data.yaml, labels.txt,
                   calibration.txt, manifest.json
```

`data/` est ignoré par git (volume et licences). Pour versionner un `manifest.json` : `git add -f`.

## Utilisation

```bash
cd src/data-prep

# 1. Panneaux (MTSD) : placer le téléchargement dans data/raw/mtsd, ou passer --src
python convert_mtsd.py

# 1b. Pré-entraînement panneaux : recadrages zoomés MTSD (originaux pleine résolution), panneau = 15-50 %
#     du cadre ; puis dataset figé (v3 = recadrages seuls)
python make_crops.py
python build_dataset.py --sources ../../data/interim/mtsd_crops --name v3

# 2. Feux (BSTLD) : liste d'abord (aucun téléchargement), puis téléchargement explicite
python download_bstld.py
python download_bstld.py --files dataset_train_rgb.zip --yes --unzip
python convert_bstld.py

# 3. Fusion, split avec graine, checksums
python build_dataset.py --name v0

# 4. Contrôle : comptes par classe, part de boîtes trop petites à 320 / 640 px
python stats.py ../../data/processed/v0
```

Les photos prises avec la caméra du robot s'ajoutent comme une source de plus : un dossier avec
`images/*.jpg` et `labels/*.txt` (mêmes identifiants de classe), passé à `build_dataset.py --sources`.

## Points d'attention

- **Étiquettes manquantes entre sources.** Les images MTSD contiennent des feux non annotés, et les
  images BSTLD des panneaux non annotés : le modèle les apprend comme du fond. C'est acceptable pour
  un pré-entraînement ; le réglage fin doit se faire sur des images annotées complètement (vos captures).
- **Images partielles.** Les dossiers `partial/` de MTSD sont ignorés (étiquettes incomplètes) ;
  `--include-partial` les réactive.
- **Boîtes ambiguës.** Une image contenant une boîte cible marquée `ambiguous` est écartée.
- **Boîtes minuscules.** Les panneaux MTSD et surtout les feux BSTLD (médiane ≈ 9 px de large) sont
  très petits une fois l'image réduite à 320 px. `stats.py` chiffre le problème par classe.
  D'où `make_crops.py` : fenêtres carrées autour de chaque panneau, rééquilibrage par classe, négatifs
  « difficiles » centrés sur d'autres panneaux. Paramètres et comptes dans `interim/mtsd_crops/crops.json`.
- **Pas de retournement horizontal** à l'entraînement (`fliplr=0`) : il échangerait `no_turn_left` et
  `no_turn_right` sans changer l'étiquette.
- **Variantes de design.** Un même panneau a plusieurs variantes selon les pays (`g1`, `g4`...).
  `interim/mtsd/variants.json` donne le nombre de boîtes par variante, pour écarter celles qui ne
  ressemblent pas aux panneaux imprimés du circuit.
- **Fuite entre splits.** Le split se fait par groupe (une séquence BSTLD entière, ou une image MTSD),
  jamais image par image.
- **Licences.** MTSD : recherche académique. BSTLD : usage non commercial. Ne pas republier les images
  dans une release du dépôt.
- `convert_bstld.py` et `download_bstld.py` n'ont pas encore été exécutés sur les vrais fichiers
  (format écrit d'après les scripts de référence de Bosch) ; ils s'arrêtent avec un message si le format diffère.
