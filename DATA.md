# Data and model inputs

Download the photographs and annotations from the providers under their own terms. For challenge portals, register and request access where required. For mirrored archives, retain the original file IDs and label tables. Do not pool screening labels with disease labels.

| Source | Access and subset | Role |
|---|---|---|
| [REFUGE](https://refuge.grand-challenge.org/) | Challenge release and [MultiRater mirror](https://huggingface.co/datasets/realslimman/REFUGE-MultiRater). Use 395 eligible training photographs and separate validation and test sets of 400 each. | Development, then two binary evaluations |
| [RIM-ONE DL](https://github.com/miag-ull/rim-one-dl) | Follow the authors' full release link, 485 photographs. | Development |
| [G1020](https://arxiv.org/abs/2006.09158) and [ORIGA](https://doi.org/10.1109/IEMBS.2010.5626137) | Download the [Kaggle collection](https://www.kaggle.com/datasets/arnavjain1/glaucoma-datasets), version 4. Select G1020 (1,020) and ORIGA (650). | Development |
| [PAPILA](https://figshare.com/articles/dataset/PAPILA/14798004) | Figshare v2 photographs and eye-specific labels. Use 420 binary images and separate the 68 suspects. | Binary evaluation |
| [ACRIMA](https://ndownloader.figshare.com/files/14137700) | Figshare archive, 705 photographs. | Binary evaluation |
| [Drishti-GS1](https://cvit.iiit.ac.in/projects/mip/drishti-gs/mip-dataset2/Dataset_description.php) | IIIT Hyderabad training and test archives, 101 photographs in total. | Binary evaluation |
| [GAMMA](https://gamma.grand-challenge.org/) | [Mirror](https://huggingface.co/datasets/ctmedtech/GAMMA), 100 labeled color photographs. Grades above zero are positive. Exclude OCT. | Binary evaluation |
| [LAG](https://github.com/smilell/AG-CNN) | Follow the authors' download link. Use 3,143 negative and 1,711 suspicious images. | Suspect screening |
| [Chaksu](https://doi.org/10.6084/m9.figshare.20123135.v2) | Figshare v2 or [mirror](https://huggingface.co/datasets/MedOtter/Chaksu), all 1,345 photographs. | Suspect screening |
| [FIVES](https://doi.org/10.6084/m9.figshare.19688169) | Figshare or [mirror](https://huggingface.co/datasets/tyluan/FIVES), paired images and masks, 480/120/200. | Vessel training, selection and validation |
| [HRF](https://www5.cs.fau.de/research/data/fundus-images/) | FAU images and manual masks, 45 pairs. | Geometry validation |

The pooled development set has 2,040 training, 254 selection and 256 calibration images. The eight evaluation cohorts contain 8,393 images, including 8,325 with binary labels. The file splits.tsv lists the study IDs and roles without image paths or clinical labels. Join it to locally obtained files using the provider IDs. Dataset-specific prefixes disambiguate identifiers.

## Frozen weights

Place the files below in weights/. Both extractors use a checkpoint dictionary with the key model. The two study-specific extractors are required for raw image processing. They are not downloadable from the encoder repositories. The separate study checkpoint archive contains both extractors and the locked Green classifiers. The pretrained foundation models remain with their providers.

| Filename | Source |
|---|---|
| disc.pt | Study disc locator trained on REFUGE |
| vessel.pt | Study U-Net trained on FIVES |
| green.pth | [RETFound-Green](https://github.com/justinengelmann/RETFound_Green), rename retfoundgreen_statedict.pth |
| cfp.pth | Optional [RETFound-CFP](https://drive.google.com/file/d/1l62zbWUFTlp214SvK6eMwPQZAzcwoeBE/view), rename RETFound_cfp_weights.pth |

For locked evaluation, extract the separate checkpoint archive at the repository root, add green.pth, prepare the test cache and run python evaluate.py cache/test runs/locked predictions.csv.
