# %% Paths and settings
from pathlib import Path
import pandas as pd
from pipeline import extract, prepare_cache, train, plot_predictions, cell_attribution, delete_ranked_cells

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent / 'ProCEED-MIL_dataset'
OUTPUT_DIR = CODE_DIR / 'outputs'
EMBEDDINGS_DIR = OUTPUT_DIR / 'embeddings'
CACHE_PATH = OUTPUT_DIR / 'patient_features.pt'
DEVICE = 'cuda'  # Change to 'cpu' if a CUDA GPU is unavailable.

# %% Extract 768-dimensional cell embeddings
# Run this cell once. The embeddings directory must be empty.
extract(DATA_DIR, EMBEDDINGS_DIR, device=DEVICE, batch_size=64)

# %% Assemble patient feature bags
prepare_cache(DATA_DIR, EMBEDDINGS_DIR, CACHE_PATH)

# %% Train and evaluate five-fold models
# Run separately for seeds 19, 20, and 21 for the internal evaluation.
train(DATA_DIR, CACHE_PATH, OUTPUT_DIR / 'internal', evaluation='cross_validation', seed=19, device=DEVICE)

# %% Train and evaluate a center-held-out model
# Run separately for seeds 1 through 10.
train(DATA_DIR, CACHE_PATH, OUTPUT_DIR / 'center_held_out', evaluation='center_held_out', seed=1, device=DEVICE)

# %% Plot one complete five-fold set of predictions
experiment = OUTPUT_DIR / 'internal' / 'cross_validation_seed_19' / '01_model_artifacts'
prediction_files = [experiment / f'fold_{fold}' / 'prototype_linear_contribution' / 'analysis' / 'test_predictions.csv'
                    for fold in range(1, 6)]
plot_predictions(prediction_files, OUTPUT_DIR / 'internal_confusion_matrix.png')

# %% Decompose a patient prediction using the model from that patient's held-out fold
# Choose a patient from the test split of the selected fold.
FOLD = 1
assignments = pd.read_csv(OUTPUT_DIR / 'internal' / 'cross_validation.csv', dtype={'patient_id': str})
held_out = assignments[(assignments.fold == FOLD) & (assignments.split == 'test')]
PATIENT_ID = held_out.iloc[0]['patient_id']
checkpoint = experiment / f'fold_{FOLD}' / 'prototype_linear_contribution' / 'weights' / 'last_model.pth'
summary = cell_attribution(CACHE_PATH, checkpoint, PATIENT_ID, OUTPUT_DIR / f'{PATIENT_ID}_attribution.csv')
print(summary)

# %% Delete the most positive and most negative cells for the same patient
deletion = delete_ranked_cells(CACHE_PATH, checkpoint, PATIENT_ID, fraction=0.1)
print(deletion)
