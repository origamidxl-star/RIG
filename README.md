# RIG

**RIG: Radiologist-Inspired Guidance With an Expert Triad for CT Report Generation**

This repository includes data preparation code, evaluation scripts, and [aggregate results](#results).

## TODO

- [x] Release the [data preparation code](scripts/prepare.py).
- [x] Publish [aggregate results](#results) for RadGenome-ChestCT and CTRG-Chest-548K.
- [x] Release the [evaluation scripts](#evaluation).
- [ ] Release per-case report predictions for RadGenome-ChestCT and CTRG-Chest-548K.
- [ ] Release the RIG model and its training and inference code upon paper acceptance.

## Framework

[![Figure 2. Overview of RIG, the anatomical and diagnostic experts, and the anatomical–diagnostic fusion strategy.](assets/fig2.png)](assets/fig2.png)

RIG uses a shared 3D encoder for two visual experts. The anatomical expert segments organs, and the diagnostic expert identifies findings. Anatomical–diagnostic fusion (ADF) combines their features by region. The report expert generates a CT report from the fused features, global CT features and diagnostic cues.

## Requirements

Run from the repository root on Linux with Python 3.11.

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('punkt_tab')"
```

## Datasets

Set the paths for your dataset in [configs/paths.json](configs/paths.json). Evaluating your own reports requires the reference files listed below, but no CT volumes.

| Dataset | Train | Test | Reference files |
| --- | ---: | ---: | --- |
| [RadGenome-ChestCT](https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT) | 23,879 | 1,505 | [`validation_region_report.csv`](https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT/tree/9f7043ea46a5bfa1adc5f209be017fd085527b28/dataset/radgenome_files), `validation_reports.csv` and `valid_predicted_labels.csv` from CT-RATE |
| [CTRG-Chest-548K](https://github.com/tangyuhao2016/CTRG)<br>[Download 1,804 3D CT volumes](https://huggingface.co/datasets/Trusure/CTRG-Chest-548K_volume/tree/1d9b287558bc2b50a3dc14b4ac56e57df86fc0d2) | 1,443 | 361 | [`annotation.json`](https://github.com/zhi-xuan-chen/Dia-LLaMA/blob/6c278fea4552870015d895d55129d55a87dc75ce/src/Dataset/my_dataset/annotation.json) and the [Reg2RG test split](https://github.com/zhi-xuan-chen/Reg2RG/blob/7d94b3490d563e0162eb93fda40b4356155419d1/results/Reg2RG_ctrg/ctrg_combined_reports_rm_region_text.csv) |

Sign in to Hugging Face and accept the [CT-RATE access terms](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) to download the two CT-RATE tables or the RadBERT classifier.

<details>
<summary>Optional RadGenome-ChestCT volume preparation</summary>

Keep the original [RadGenome directory structure](https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT/tree/9f7043ea46a5bfa1adc5f209be017fd085527b28/dataset). Place `no_chest_train.txt` and `train_predicted_labels.csv` alongside the two CT-RATE validation tables.

```bash
RAD=/path/to/RadGenome-ChestCT/dataset
cat "$RAD"/train_anatomy_mask_a[a-e] | tar -xzf - -C "$RAD"
python scripts/prepare.py --radgenome "$RAD" --ct-rate /path/to/ct-rate-tables --workers 4
```

The script writes `data/train.jsonl`, `data/test.jsonl` and preprocessed volumes in `data/volumes/`.

</details>

## Evaluation

Provide your own CSV with two columns, `index` and `report`. Number the predictions from 1 in the test case order returned by [`test_cases`](src/data.py). Replace the example paths below with your local CSV paths.

Compute BLEU-1 through BLEU-4, METEOR and ROUGE-L on CPU.

```bash
python scripts/evaluate.py radgenome --predictions /path/to/radgenome.csv
python scripts/evaluate.py ctrg --predictions /path/to/ctrg.csv
```

For clinical scores, download the [CT-RATE RadBERT classifier](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/blob/main/models/RadBertClassifier.pth) and run the following commands. Use `--device cpu` for CPU evaluation.

```bash
pip install -r evaluation/requirements.txt
CLASSIFIER=/path/to/RadBertClassifier.pth
python scripts/evaluate.py radgenome --predictions /path/to/radgenome.csv --classifier "$CLASSIFIER" --device cuda
python scripts/evaluate.py ctrg --predictions /path/to/ctrg.csv --classifier "$CLASSIFIER" --device cuda
```

RadGenome uses full reports and macro-averages precision, recall and F1 over 18 labels. CTRG uses the original findings for text metrics and findings plus impressions for reference labels. Precision, recall and F1 are averaged over cases using [11 labels](ds_configs/ctrg.json). Both datasets use pooled counts for CRG.

## Results

| Dataset | BLEU-4 | METEOR | ROUGE-L | Precision | Recall | F1 | CRG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RadGenome-ChestCT | 25.99 | 43.96 | 31.47 | 51.52 | 59.99 | **54.77** | 50.24 |
| CTRG-Chest-548K | 32.29 | 51.80 | 49.45 | 53.01 | 46.88 | **47.28** | 46.71 |

[All metrics (CSV)](results/main_results.csv) are reported on a 0–100 scale.
