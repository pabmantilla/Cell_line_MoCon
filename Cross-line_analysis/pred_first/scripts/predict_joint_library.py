#!/usr/bin/env python3
"""Predict joint library activity with a single cell-line-specific AlphaGenome model.

Usage:
  python predict_joint_library.py --model_type k562
  python predict_joint_library.py --model_type hepg2
  python predict_joint_library.py --model_type wtc11

Each run loads one finetuned model, predicts on all ~57k joint library sequences,
and saves a per-model CSV + npy to joint_results/<model_type>_pred.{csv,npy}.

A merge step at the end combines all 3 per-model outputs into a single CSV
(only runs when all 3 per-model files exist).
"""

import argparse
import os
import sys
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

# Paths — traced carefully from script location
SCRIPT_DIR = Path(__file__).resolve().parent            # .../pred_first/scripts
PRED_FIRST_DIR = SCRIPT_DIR.parent                      # .../pred_first
CROSS_LINE_DIR = PRED_FIRST_DIR.parent                  # .../Cross-line_analysis
CELL_LINE_MOCON = CROSS_LINE_DIR.parent                 # .../Cell_line_MoCon
LENTIMPRA_MCS = CELL_LINE_MOCON.parent                  # .../LentiMPRA_mcs
CELL_MODELS_DIR = CELL_LINE_MOCON / "Cell_line_models"
LENTIMOCON = LENTIMPRA_MCS / "LentiMoCon"

sys.path.insert(0, str(LENTIMOCON / "alphagenome_FT_MPRA"))

# Shared HF cache (read-only, safe for concurrent access)
os.environ["HF_HOME"] = os.path.expanduser("~/Liver_AGFT/.weights/huggingface")

from alphagenome.models import dna_output
from alphagenome_research.model import dna_model
from alphagenome_ft import (
    CustomHeadConfig,
    CustomHeadType,
    register_custom_head,
    load_checkpoint,
)
from src import EncoderMPRAHead

# ============================================================
# Config
# ============================================================
HEAD_NAME = "mpra_head"
PROMOTER_SEQ = "TCCATTATATACCCTCTAGTGTCGGTTCACGCAATG"
RAND_BARCODE = "AGAGACTGAGGCCAC"
CONSTRUCT_LENGTH = 281  # 230nt sequence + 36nt promoter + 15nt barcode
BATCH_SIZE = 64

INPUT_CSV = PRED_FIRST_DIR / "joint_data" / "joint_library_combined.csv"
OUTPUT_DIR = PRED_FIRST_DIR / "joint_results"

MODEL_CONFIGS = {
    "k562": {
        "pred_col": "k562_pred",
        "checkpoint": CELL_MODELS_DIR / "training" / "results" / "k562_v1" / "checkpoints" / "best_stage2",
        "args": CELL_MODELS_DIR / "training" / "results" / "k562_v1" / "args.json",
    },
    "hepg2": {
        "pred_col": "hepg2_pred",
        "checkpoint": CELL_MODELS_DIR / "training" / "results" / "hepg2_v1" / "checkpoints" / "best_stage2",
        "args": CELL_MODELS_DIR / "training" / "results" / "hepg2_v1" / "args.json",
    },
    "wtc11": {
        "pred_col": "wtc11_pred",
        "checkpoint": CELL_MODELS_DIR / "training" / "results" / "wtc11_v1" / "checkpoints" / "best_stage2",
        "args": CELL_MODELS_DIR / "training" / "results" / "wtc11_v1" / "args.json",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Predict joint library with one AlphaGenome model")
    parser.add_argument("--model_type", required=True, choices=["k562", "hepg2", "wtc11"],
                        help="Which cell-line model to use for prediction")
    return parser.parse_args()


def load_model(args_path, checkpoint_path, model_type):
    """Load a finetuned AlphaGenome model from checkpoint.

    Uses alphagenome_ft.load_checkpoint() which reads the saved config.json,
    re-creates the model with heads, and restores orbax checkpoint weights.
    The head must be registered before calling load_checkpoint.
    """
    with open(args_path) as f:
        args = json.load(f)
    hp = args["hp"]

    nl_size = hp["nl_size"] if isinstance(hp["nl_size"], list) else [hp["nl_size"]]
    head_metadata = {
        "center_bp": hp["center_bp"],
        "pooling_type": hp["pooling_type"],
        "nl_size": nl_size,
        "do": hp["dropout"],
        "activation": hp["activation"],
    }

    # Register head before loading (load_checkpoint verifies it's registered)
    register_custom_head(
        HEAD_NAME, EncoderMPRAHead,
        CustomHeadConfig(
            type=CustomHeadType.GENOME_TRACKS,
            output_type=dna_output.OutputType.RNA_SEQ,
            num_tracks=1,
            metadata=head_metadata,
        ),
    )

    # Per-model JAX compilation cache to avoid corruption between parallel jobs
    jax_cache = OUTPUT_DIR / f".jax_cache_{model_type}"
    jax_cache.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(jax_cache))

    # Get local HF weights path for base model
    from huggingface_hub import snapshot_download
    hf_path = snapshot_download("google/alphagenome-all-folds")

    # load_checkpoint reads config.json from checkpoint_dir, creates model,
    # and restores parameters from the orbax checkpoint
    model = load_checkpoint(
        checkpoint_path,
        base_model_version="all_folds",
        base_checkpoint_path=hf_path,
        init_seq_len=CONSTRUCT_LENGTH,
    )
    print(f"Loaded checkpoint: {checkpoint_path}")
    return model


def predict_all(model, sequences):
    """Run predictions on all sequences using the loaded model.

    Args:
        model: Loaded AlphaGenome model with finetuned head.
        sequences: List of 230nt DNA sequence strings.

    Returns:
        numpy array of predictions (n_sequences,)
    """
    organism_enum = dna_model.Organism.HOMO_SAPIENS
    strand_reindexing = jax.device_put(
        model._metadata[organism_enum].strand_reindexing,
        model._device_context._device,
    )

    @jax.jit
    def predict_step(params, state, batch_seq, org_idx):
        predictions = model._predict(
            params, state,
            batch_seq, org_idx,
            negative_strand_mask=jnp.zeros(batch_seq.shape[0], dtype=bool),
            strand_reindexing=strand_reindexing,
        )
        return predictions[HEAD_NAME]

    all_preds = []
    n = len(sequences)

    with model._device_context:
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            batch_seqs = []

            for i in range(start, end):
                full_seq = sequences[i] + PROMOTER_SEQ + RAND_BARCODE
                seq_oh = model._one_hot_encoder.encode(full_seq)
                batch_seqs.append(jnp.array(seq_oh))

            # Pad and stack
            max_len = max(s.shape[0] for s in batch_seqs)
            padded = []
            for s in batch_seqs:
                if s.shape[0] < max_len:
                    s = jnp.concatenate([s, jnp.zeros((max_len - s.shape[0], 4))], axis=0)
                padded.append(s)
            batch_seq = jnp.stack(padded)
            org_idx = jnp.zeros(len(batch_seqs), dtype=jnp.int32)

            preds = predict_step(model._params, model._state, batch_seq, org_idx)
            while preds.ndim > 1:
                preds = preds.squeeze(-1)
            all_preds.append(np.array(preds, dtype=np.float32))

            if (start // BATCH_SIZE) % 100 == 0:
                print(f"  {min(end, n)}/{n} sequences predicted...")

    return np.concatenate(all_preds)


def merge_predictions():
    """Merge per-model prediction files into a single CSV.

    Only runs when all 3 per-model npy files exist.
    Uses atomic write (write to temp then rename) so partial merges never appear.
    """
    all_exist = all(
        (OUTPUT_DIR / f"{cfg['pred_col']}_predictions.npy").exists()
        for cfg in MODEL_CONFIGS.values()
    )
    if not all_exist:
        print("Not all per-model predictions exist yet — skipping merge.")
        return

    print("\nAll 3 per-model predictions found — merging...")
    df = pd.read_csv(INPUT_CSV)

    for cfg in MODEL_CONFIGS.values():
        pred_col = cfg["pred_col"]
        preds = np.load(OUTPUT_DIR / f"{pred_col}_predictions.npy")
        df[pred_col] = preds

    output_csv = OUTPUT_DIR / "joint_library_predictions.csv"
    # Atomic write: write to temp file then rename
    tmp_fd, tmp_path = tempfile.mkstemp(dir=OUTPUT_DIR, suffix=".csv", prefix=".merge_tmp_")
    os.close(tmp_fd)
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, output_csv)

    print(f"Merged predictions saved to {output_csv}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")


def main():
    args = parse_args()
    model_type = args.model_type
    cfg = MODEL_CONFIGS[model_type]
    pred_col = cfg["pred_col"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}")
    print(f"Model type: {model_type}")
    print(f"Pred column: {pred_col}")
    print(f"Checkpoint: {cfg['checkpoint']}")
    print(f"src path: {LENTIMOCON / 'alphagenome_FT_MPRA'}")
    print(f"{'='*60}")

    print(f"\nLoading joint library from {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)
    print(f"  {len(df)} sequences loaded")

    # Drop rows with missing sequences, track indices for re-insertion
    valid_mask = df["sequence"].notna()
    n_missing = (~valid_mask).sum()
    if n_missing > 0:
        print(f"  Skipping {n_missing} rows with missing sequences")
    sequences = df.loc[valid_mask, "sequence"].tolist()

    model = load_model(cfg["args"], cfg["checkpoint"], model_type)
    valid_preds = predict_all(model, sequences)

    # Re-insert NaN for missing rows
    preds = np.full(len(df), np.nan, dtype=np.float32)
    preds[valid_mask.values] = valid_preds

    # Save predictions (npy for merge, csv for standalone use)
    npy_path = OUTPUT_DIR / f"{pred_col}_predictions.npy"
    np.save(npy_path, preds)
    print(f"Saved: {npy_path}")

    df[pred_col] = preds
    csv_path = OUTPUT_DIR / f"{pred_col}_predictions.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # Try to merge if all 3 models are done
    merge_predictions()

    print("\nDone!")


if __name__ == "__main__":
    main()
