# ProCEED-MIL

ProCEED-MIL is a prototype-based multiple-instance learning model for patient-level leukemia classification from bone marrow image patches. It combines a frozen ConvNeXt-Small encoder with a linear prototype-based classifier and provides exact cell-level attribution for a predicted-versus-runner-up diagnostic contrast.

## Contents

- `main.py` provides a step-by-step workflow for Spyder.
- `extract_embeddings.py` extracts 768-dimensional image features.
- `pipeline.py` prepares patient bags, trains and evaluates models, and runs attribution and deletion examples.
- `mil/` contains the model and training implementation.

## Dataset

Download `ProCEED-MIL_dataset.zip` from the [Zenodo dataset record](https://zenodo.org/records/24816626) and extract it. The archive contains the `ProCEED-MIL_dataset/` folder with 148,949 bone marrow image patches from 303 patients. `patients.csv` provides patient-level diagnoses and center-held-out split assignments. `images/` contains one subfolder per patient.

Place the extracted folder beside this repository, or set `DATA_DIR` in `main.py` to the extracted folder. See the dataset's bundled `LICENSE` for its reuse terms.

## Setup

Install the dependencies listed in `requirements.txt` in a suitable Python environment:

```bash
pip install -r requirements.txt
```

Set `DEVICE` to `cuda` for a CUDA-enabled GPU or `cpu` for CPU execution.

## Encoder weights

1. Open [GitHub Releases](https://github.com/wangyangzhen/ProCEED-MIL/releases) and download `encoder.pt` from the release's **Assets**.
2. Create a `models/` folder next to `main.py` and place `encoder.pt` inside it before extracting embeddings.

```text
ProCEED-MIL/
├── main.py
└── models/
    └── encoder.pt
```

## Run

Open `main.py` in Spyder and run its `# %%` cells in order. The workflow extracts embeddings, builds the patient feature cache, trains and evaluates the model, plots a confusion matrix, and runs a single-patient attribution and deletion example.

Internal evaluation generates patient-level, diagnosis-stratified five-fold splits automatically. Center-held-out evaluation uses `center_split` from `patients.csv`. The center-held-out cohort was inspected during development, so its evaluation is retrospective and exploratory. The generated internal splits may differ from those used in the manuscript.

Outputs are written to `outputs/`. The embedding directory must be empty before extraction. The pipeline avoids overwriting an existing cache or experiment directory.

## Scope

The workflow supports ProCEED-MIL training and patient classification, with single-patient attribution and deletion examples. Complete regeneration of the manuscript's model comparisons, cohort-level deletion analyses, cross-refit analyses, and figures requires additional analysis scripts and inputs. The encoder was checked against saved study features on a sample of 40 patches.

## License

The code and supplied weights are available for non-commercial research and educational use under the terms in [LICENSE](LICENSE), subject to applicable third-party terms. Commercial use requires prior written authorization from the relevant rights holders.
