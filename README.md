# DAPVE: Integrating Peripapillary Vessel Geometry and Image Features for Glaucoma Classification

Binqi Zhao and Wei Zhang, Zhejiang Sci-Tech University

[Manuscript](paper/NIGS.pdf) · [Supplement](paper/Supplement.pdf) · [Data sources](DATA.md)

Disc-Aligned Peripapillary Vessel Embedding (DAPVE) preserves two image scores, one for the full color fundus photograph and one for its optic disc crop. The residual branch samples local patch features at predicted vessel points. Same-segment messages update those features before nine regional contributions are added to the mean image score. The task is binary classification. No OCT volumes are used.

## Environment

The training pipeline uses Python 3.10, CUDA and a GPU supporting bfloat16. The test run used a 24 GB RTX 4090. Run each cohort separately because the feature bank resides on the GPU.

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

## Inputs

Prepare two CSV files with the header below. Image paths are relative to the CSV. Use unique sample identifiers and keep both eyes of a participant in one role. When patient identifiers are unavailable, keep duplicate photographs in one group. Assign the roles before training. The development roles are train, coordinator (model selection), and calibration. The separate evaluation file uses test throughout. The following rows illustrate the schema.

~~~csv
dataset,sample_id,patient_group,label,role,image
Example,photo001,p01,0,train,images/photo001.jpg
Example,photo002,p02,1,train,images/photo002.jpg
~~~

The model requires the study's frozen disc and vessel checkpoints and the selected pretrained encoder. [DATA.md](DATA.md) lists the weights and access conditions. Photographs and weights are separate from this source distribution.

## Training and evaluation

~~~bash
python prepare.py data/source.csv weights cache/source
python prepare.py data/test.csv weights cache/test
python train.py cache/source runs/short --radius 0.25 --scale 2
python evaluate.py cache/test runs/short predictions.csv
~~~

Preparation reads RGB photographs, locates the disc, estimates vessel probabilities, traces paths, and caches features for both views and their horizontal reflections. Use a fresh cache directory for each manifest. The training command fits the two heads separately and then freezes them. Model selection includes the initial zero correction. Repeating the command resumes the same run. Keep cached inputs unchanged. Calibration uses the held-out source groups. The evaluation command records both logits, nine regional contributions, the scaled score, probabilities and calls. The ROC summary uses the largest sensitivity at or above 95% specificity. The displayed TP and FP counts instead use the locked source thresholds.

## Comparisons

The image baseline is evaluated alongside every vascular model. These commands reproduce the original path setting and the pointwise comparison at the short-path scale.

~~~bash
python train.py cache/source runs/original --radius 0.50 --scale 1
python train.py cache/source runs/points --method vessel_points --scale 2
python evaluate.py cache/test runs/original original.csv
python evaluate.py cache/test runs/points points.csv
~~~

For unit-scale ablations, use --scale 1 and a separate output directory for each method. The vessel_scalars control uses regional measurements. The vessel_path_gc setting adds reflection consistency during training. The centerline, random and offmask controls match regional counts and use coordinates and patch features with uniform weights. The image_region control reads the patch grid. For the original RETFound-CFP comparison, add --cfp to both preparation commands, use fresh cache directories, and train with --radius 0.50 --scale 1.

The release covers the frozen-extractor classification pipeline and its primary controls. It excludes upstream segmentation training, historical exploratory studies and the challenge teams' implementations. Table I compares each individual view with the average of those same logits and the vascular models. Each view has its own source calibration. The local verification study is summarized in [VALIDATION.md](VALIDATION.md).
