"""Prepare data and run the patient-level prototype model."""
from pathlib import Path
import csv
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from mil.cli import run

CLASSES = ['AML', 'APL', 'ALL', 'CLL', 'CML']
ROOT = Path(__file__).resolve().parent


def extract(data_dir, output_dir, device='cuda', batch_size=64):
    command = [sys.executable, str(ROOT / 'extract_embeddings.py'),
               '--patch-root', str(Path(data_dir) / 'images'),
               '--output', str(output_dir), '--device', device,
               '--batch-size', str(batch_size)]
    if device == 'cuda':
        command.append('--amp')
    subprocess.run(command, check=True)


def prepare_cache(data_dir, embedding_dir, cache_path):
    data_dir, embedding_dir, cache_path = map(Path, (data_dir, embedding_dir, cache_path))
    patients = pd.read_csv(data_dir / 'patients.csv', dtype=str)
    if patients.patient_id.duplicated().any():
        raise ValueError('Patient identifiers must be unique.')
    image_names = {
        patient_id: {p.name for p in (data_dir / 'images' / patient_id).iterdir()
                     if p.is_file() and p.suffix.lower() in {'.tif', '.tiff', '.jpg', '.jpeg', '.png', '.bmp'}}
        for patient_id in patients.patient_id
    }
    expected_files = {f'{p}.npz' for p in patients.patient_id}
    if {p.name for p in embedding_dir.glob('*.npz')} != expected_files:
        raise ValueError('Embedding files do not match the patient table.')
    result = {}
    for row in patients.itertuples(index=False):
        with np.load(embedding_dir / f'{row.patient_id}.npz', allow_pickle=False) as saved:
            features = np.asarray(saved['features'], dtype=np.float16)
            names = [str(n) for n in saved['patch_names']]
        if features.shape != (len(names), 768) or len(set(names)) != len(names) or set(names) != image_names[row.patient_id]:
            raise ValueError(f'Feature and image mismatch for {row.patient_id}.')
        result[row.patient_id] = {'features': torch.from_numpy(features), 'patch_names': names,
                                  'label': row.diagnosis, 'label_id': CLASSES.index(row.diagnosis),
                                  'num_all_patches': len(names)}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        raise FileExistsError(cache_path)
    torch.save({'metadata': {'feature_dim': 768, 'num_patients': len(result),
                              'num_cells': sum(len(names) for names in image_names.values()), 'cache_dtype': 'float16'},
                'patients': result}, cache_path)


def train(data_dir, cache_path, output_dir, evaluation='cross_validation', seed=19,
          device='auto', epochs=100, dry_run=False):
    data_dir, cache_path, output_dir = map(Path, (data_dir, cache_path, output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment_name = f'{evaluation}_seed_{seed}'
    if (output_dir / experiment_name).exists():
        raise FileExistsError(f'Experiment output already exists: {output_dir / experiment_name}')
    labels = pd.read_csv(data_dir / 'patients.csv', dtype=str)
    if evaluation == 'cross_validation':
        from sklearn.model_selection import StratifiedKFold
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        rows = []
        for fold, (train_indices, test_indices) in enumerate(splitter.split(labels, labels.diagnosis), 1):
            for split, indices in [('train', train_indices), ('test', test_indices)]:
                rows.extend({'fold': fold, 'split': split, 'patient_id': labels.iloc[i].patient_id}
                            for i in indices)
        fold_path = output_dir / 'cross_validation.csv'
        pd.DataFrame(rows).to_csv(fold_path, index=False)
        folds = 5
    elif evaluation == 'center_held_out':
        fold_path = output_dir / 'center_split.csv'
        pd.DataFrame({'fold': 1, 'split': labels.center_split, 'patient_id': labels.patient_id,
                      'label': labels.diagnosis}).to_csv(fold_path, index=False)
        folds = 1
    else:
        raise ValueError('Unknown evaluation setting.')
    arguments = ['--labels', str(data_dir / 'patients.csv'), '--fold-csv', str(fold_path),
                 '--source-column', '2', '--label-mode', 'column', '--label-column', '1',
                 '--class-order', ','.join(CLASSES), '--output-root', str(output_dir),
                 '--experiment-name', experiment_name, '--cached-feature-file', str(cache_path),
                 '--folds', str(folds), '--epochs', str(epochs), '--train-bags-per-epoch', '500',
                 '--bag-size', '0', '--eval-repeats', '1', '--val-eval-repeats', '0',
                 '--lr', '0.0008', '--weight-decay', '0.0001', '--num-prototypes', '12',
                 '--prototype-tau', '0.05', '--prototype-init', 'kmeans',
                 '--proto-diversity-weight', '0.1', '--proto-sparsity-weight', '0.01',
                 '--patient-batch-size', '8', '--eval-patient-batch-size', '8',
                 '--seed', str(seed), '--device', device]
    if device == 'cpu':
        arguments.append('--no-amp')
    if dry_run:
        arguments.append('--dry-run')
    run('prototype_linear_contribution', arguments)


def plot_predictions(prediction_files, output_path):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

    frames = [pd.read_csv(path) for path in prediction_files]
    predictions = pd.concat(frames, ignore_index=True)
    if predictions.patient_id.duplicated().any():
        raise ValueError('Each patient must occur only once in an evaluation.')
    matrix = confusion_matrix(predictions.true_label, predictions.pred_label, labels=CLASSES)
    score = f1_score(predictions.true_label, predictions.pred_label, labels=CLASSES, average='macro')
    figure, axis = plt.subplots(figsize=(6, 5), layout='constrained')
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=axis, cmap='Blues', colorbar=False)
    axis.set_title(f'Patient classification, macro-F1 = {score:.4f}')
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def cell_attribution(cache_path, checkpoint_path, patient_id, output_path):
    """Decompose the predicted-versus-runner-up margin for one patient."""
    from mil.checkpoint_io import load_trusted_checkpoint
    from mil.models import PrototypeLinearContributionMIL

    cache = load_trusted_checkpoint(Path(cache_path))
    saved = load_trusted_checkpoint(Path(checkpoint_path))
    config = saved['config']
    model = PrototypeLinearContributionMIL(config['input_dim'], config['num_classes'],
                                           config['num_prototypes'], config['prototype_tau'])
    model.load_state_dict(saved['model_state'], strict=True)
    model.eval()
    patient = cache['patients'][patient_id]
    with torch.inference_mode():
        result = model(patient['features'].float())
        scores = result['logits'][0]
        winner, runner_up = torch.argsort(scores, descending=True)[:2].tolist()
        difference = model.classifier.weight[winner] - model.classifier.weight[runner_up]
        centered = difference - difference.mean()
        baseline = (model.classifier.bias[winner] - model.classifier.bias[runner_up] + difference.mean())
        values = (result['assignment'] @ centered) / len(patient['patch_names'])
        margin = scores[winner] - scores[runner_up]
        if not torch.allclose(baseline + values.sum(), margin, atol=1e-5, rtol=1e-5):
            raise ValueError('Cell contributions do not reconstruct the diagnostic margin.')
    output = pd.DataFrame({'patient_id': patient_id, 'image_name': patient['patch_names'],
                           'contribution': values.numpy()})
    output.to_csv(output_path, index=False)
    return {'predicted': saved['classes'][winner], 'runner_up': saved['classes'][runner_up],
            'baseline': float(baseline), 'margin': float(margin)}


def delete_ranked_cells(cache_path, checkpoint_path, patient_id, fraction=0.1):
    """Measure signed deletion effects for one patient and fitted model."""
    from mil.checkpoint_io import load_trusted_checkpoint
    from mil.models import PrototypeLinearContributionMIL

    cache = load_trusted_checkpoint(Path(cache_path))
    saved = load_trusted_checkpoint(Path(checkpoint_path))
    config = saved['config']
    model = PrototypeLinearContributionMIL(config['input_dim'], config['num_classes'],
                                           config['num_prototypes'], config['prototype_tau'])
    model.load_state_dict(saved['model_state'], strict=True)
    model.eval()
    features = cache['patients'][patient_id]['features'].float()
    if not 0 < fraction < 1 or len(features) < 2:
        raise ValueError('The deletion fraction must be between zero and one.')
    with torch.inference_mode():
        result = model(features)
        scores = result['logits'][0]
        winner, runner_up = torch.argsort(scores, descending=True)[:2].tolist()
        difference = model.classifier.weight[winner] - model.classifier.weight[runner_up]
        response = result['assignment'] @ difference
        centered = response - response.mean()
        count = min(len(features) - 1, max(1, int(len(features) * fraction)))
        effects = {}
        for name, order in [('supporting', torch.argsort(centered, descending=True)),
                            ('opposing', torch.argsort(centered))]:
            selected = order[centered[order] > 0] if name == 'supporting' else order[centered[order] < 0]
            selected = selected[:count]
            if len(selected) == 0:
                effects[name] = {'cells': 0, 'margin_decrease': 0.0}
                continue
            keep = torch.ones(len(features), dtype=torch.bool)
            keep[selected] = False
            new_scores = model(features[keep])['logits'][0]
            change = (scores[winner] - scores[runner_up]) - (new_scores[winner] - new_scores[runner_up])
            effects[name] = {'cells': len(selected), 'margin_decrease': float(change)}
    return {'predicted': saved['classes'][winner], 'runner_up': saved['classes'][runner_up],
            'fraction': fraction, 'effects': effects}
