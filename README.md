# ProCEED-MIL

ProCEED-MIL is a prototype-based multiple-instance learning model for patient-level leukemia classification from bone marrow image patches. It uses a frozen ConvNeXt-Small encoder and a linear classifier over patient-level prototype abundances. The model provides exact cell-level attribution for the score difference between the predicted and runner-up diagnoses.

## 1. Download the dataset

Download all eight files (`ProCEED-MIL_dataset.7z.001` through `ProCEED-MIL_dataset.7z.008`) from the [Zenodo dataset record](https://zenodo.org/records/24816626) and save them in the same folder. Open the `.7z.001` file with 7-Zip to extract the dataset. 7-Zip reads the remaining parts automatically.

The extracted `ProCEED-MIL_dataset/` folder contains 148,949 bone marrow image patches from 303 patients. `patients.csv` lists patient-level diagnoses and center-held-out split assignments. `images/` contains one subfolder per patient.

## 2. Download the encoder weights

Download `encoder.pt` from the **Assets** section of the [v1.0.0 release](https://github.com/wangyangzhen/ProCEED-MIL/releases/tag/v1.0.0). Create a `models/` folder next to `main.py` and save the file as `models/encoder.pt`.

The default setup expects this layout:

```text
ProCEED-MIL/
├── main.py
└── models/
    └── encoder.pt
ProCEED-MIL_dataset/
├── patients.csv
└── images/
```

If the dataset is stored elsewhere, set `DATA_DIR` in `main.py` to the folder containing `patients.csv` and `images/`.

## 3. Install dependencies

Python 3.11 is recommended. From the repository folder, run:

```bash
python -m pip install -r requirements.txt
```

Use the same Python environment in Spyder. In `main.py`, set `DEVICE` to `'cuda'` for a CUDA-enabled GPU or `'cpu'` for CPU execution.

## 4. Run the workflow

Open `main.py` in Spyder and run the `# %%` sections in order. The first sections extract 768-dimensional embeddings and build a patient feature cache. Both evaluation workflows use that cache.

- **Internal evaluation** generates diagnosis-stratified, patient-level five-fold splits automatically. These splits may differ from those used in the manuscript.
- **Center-held-out evaluation** uses the `center_split` column in `patients.csv`. The held-out cohort was inspected during study development, so this evaluation is retrospective and exploratory.

The final sections plot the internal cross-validation confusion matrix and run cell-level attribution and deletion examples for one held-out patient. Results are saved in `outputs/`. Use an empty embedding directory for feature extraction and reuse the saved embeddings and cache for subsequent training runs.

## Repository contents

| Path | Purpose |
| --- | --- |
| `main.py` | Step-by-step training and evaluation workflow |
| `extract_embeddings.py` | Feature extraction with the frozen encoder |
| `pipeline.py` | Patient feature preparation, model training and evaluation, attribution, and deletion |
| `mil/` | Model and training implementation |

## Release scope

This release supports ProCEED-MIL training, patient-level evaluation, and single-patient attribution and deletion examples. Reproducing the full manuscript comparisons, cohort-level deletion experiments, cross-refit analyses, and figures requires additional scripts and inputs.

## License

The code and encoder weights are available for non-commercial research and educational use under the terms in [LICENSE](LICENSE). Commercial use requires prior written permission from the relevant rights holders. See the license bundled with the Zenodo dataset for its reuse terms.
