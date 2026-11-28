"""Explain the complete paired (r,n) output using two optical players.

The model predicts [r_1..r_m,n_1..n_m], sorted with pairs kept together.
Output index is sorted position, NOT a fixed physical radius across samples.
Radius and density SHAP use separate units; never combine their importance.
No radius input/grid. Exact empirical interventional SHAP enumerates all four
coalitions. Train-only background, test-only explanations. Optical-derived
features are recomputed after replacement. Mixed optical pairs may violate
physical dependence; this is not causal inference. No jitter or rescaling.
No work on import. Requires newly trained v2 models and --run-shap.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from Batch_Training_Manager import load_reference_model, predict_psd_sets, prepare_groups


OPTICAL_FEATURES = ["alpha_532", "beta_532"]


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def load_split_optics(folder, metadata):
    source = Path(metadata["source_csv"])
    if file_hash(source) != metadata["source_sha256"]:
        raise ValueError("Training source changed; refusing unmatched explanations.")
    data = prepare_groups(pd.read_csv(source), metadata["RH_percent"], metadata["optical_layout"])
    manifest = pd.read_csv(folder/"Split_Manifest.csv", dtype={"PSD_id": str, "split_group": str})
    if len(data) != len(manifest):
        raise ValueError("Source and split manifest row counts differ.")
    for column in ("PSD_id", "split_group"):
        if not np.array_equal(data[column].to_numpy(), manifest[column].to_numpy()):
            raise ValueError(f"Source and split manifest differ in {column}.")
    if not np.allclose(data.Rp_mix, manifest.Rp_mix, rtol=1e-14, atol=0):
        raise ValueError("Source and split manifest radius nodes differ.")
    data["dataset"] = manifest.dataset.to_numpy()
    if set(data.dataset) != {"train", "test"}:
        raise ValueError("Expected explicit train/test partitions.")
    if any(data.groupby(key).dataset.nunique().max() != 1 for key in ("PSD_id", "split_group")):
        raise ValueError("A complete or duplicate preset PSD crosses train/test.")
    if not data.groupby("PSD_id").size().eq(int(metadata["node_count"])).all():
        raise ValueError("Source PSD cardinality disagrees with model metadata.")
    return data.groupby("PSD_id", as_index=False, sort=True).agg(
        alpha_532=("alpha_532", "first"), beta_532=("beta_532", "first"),
        dataset=("dataset", "first"))


def psd_vector(models, optical_pairs, pair_batch=64):
    """Each sample yields its entire paired set; radius is never an input."""
    pairs = np.asarray(optical_pairs, float)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0:
        raise ValueError("Expected a nonempty matrix of alpha/beta pairs.")
    pieces = []
    for start in range(0, len(pairs), pair_batch):
        part = pairs[start:start+pair_batch]
        radius, density, _ = predict_psd_sets(models, part[:, 0], part[:, 1])
        pieces.append(np.concatenate([radius, density], axis=1))
    return np.vstack(pieces)


def exact_two_input_shap(models, background, explained):
    """Return SHAP[sample, optical_player, output_coordinate], base and f.

    v(empty)=E f(A,B), v(alpha)=E f(alpha,B), v(beta)=E f(A,beta).
    phi_alpha=.5*(v(alpha)-v(empty)+v(both)-v(beta)); beta symmetric.
    A separate scalar Shapley calculation applies to EVERY output coordinate.
    """
    baseline = psd_vector(models, background).mean(axis=0)
    predictions = psd_vector(models, explained)
    values = np.empty((len(explained), 2, predictions.shape[1]))
    for i, (alpha, beta) in enumerate(explained):
        alpha_only, beta_only = background.copy(), background.copy()
        alpha_only[:, 0], beta_only[:, 1] = alpha, beta
        v_alpha = psd_vector(models, alpha_only).mean(axis=0)
        v_beta = psd_vector(models, beta_only).mean(axis=0)
        values[i, 0] = .5*((v_alpha-baseline)+(predictions[i]-v_beta))
        values[i, 1] = .5*((v_beta-baseline)+(predictions[i]-v_alpha))
    residual = predictions-baseline-values.sum(axis=1)
    if not np.isfinite(values).all() or not np.isfinite(residual).all():
        raise ValueError("Nonfinite attribution; do not clip or hide it.")
    scales = np.maximum(np.maximum(np.max(np.abs(predictions), axis=0), np.abs(baseline)), 1e-30)
    if np.any(np.max(np.abs(residual), axis=0) > 1e-10*scales):
        raise ValueError("Per-output SHAP additivity check failed.")
    return values, baseline, predictions, residual


def save_plots(output, by_node, node_count):
    import matplotlib.pyplot as plt
    labels = ["Extinction at 532 nm", "Backscatter at 532 nm"]
    for kind, units, segment in (("Radius", "micrometres", slice(0, node_count)),
                                  ("Density", "cm^-3 um^-1", slice(node_count, None))):
        importance = by_node[:, segment].mean(axis=1)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].barh(labels, importance)
        axes[0].set_xlabel(f"Mean absolute SHAP ({units})")
        axes[0].set_title(f"{kind} outputs only")
        for j, label in enumerate(labels):
            axes[1].plot(np.arange(1, node_count+1), by_node[j, segment], label=label)
        axes[1].set_xlabel("Sorted paired-node index (not a common radius)")
        axes[1].set_ylabel(f"Mean absolute SHAP ({units})")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(output/f"{kind}_SHAP_Importance.png", dpi=300)
        plt.close(fig)


def process_single_scenario(folder, max_background, max_explain, seed):
    models, metadata = load_reference_model(folder)
    pairs = load_split_optics(folder, metadata)
    train, test = pairs.loc[pairs.dataset.eq("train")], pairs.loc[pairs.dataset.eq("test")]
    background = train.sample(n=min(max_background, len(train)), random_state=seed).reset_index(drop=True)
    explained = test.sample(n=min(max_explain, len(test)), random_state=seed).reset_index(drop=True)
    if background.empty or explained.empty:
        raise ValueError("Empty train/test PSD partition.")
    bg, xx = background[OPTICAL_FEATURES].to_numpy(float), explained[OPTICAL_FEATURES].to_numpy(float)
    values, base, predictions, residual = exact_two_input_shap(models, bg, xx)
    nodes = int(metadata["node_count"])
    if predictions.shape[1] != 2*nodes:
        raise ValueError("Output cardinality disagrees with metadata.")
    by_node = np.mean(np.abs(values), axis=0)
    output = folder/"SHAP_Whole_Paired_PSD"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    background.to_csv(output/"Background_Train_PSDs.csv", index=False)
    explained.to_csv(output/"Explained_Test_PSDs.csv", index=False)
    output_names = [f"radius_node_{i}" for i in range(1, nodes+1)] + [f"density_node_{i}" for i in range(1, nodes+1)]
    np.savez_compressed(output/"Whole_Paired_PSD_SHAP.npz", shap_values=values,
        expected_value=base, predicted_outputs=predictions, additivity_residual=residual,
        output_names=np.array(output_names), feature_names=np.array(OPTICAL_FEATURES),
        PSD_ids=explained.PSD_id.to_numpy(str))
    rows, importance_rows = [], []
    for i, identity in enumerate(explained.PSD_id):
        for k in range(nodes):
            rows.append({"PSD_id": identity, "node_index": k+1,
                "predicted_radius_um": predictions[i, k], "predicted_dN_dr_cm3_um": predictions[i, nodes+k],
                "expected_radius_um": base[k], "expected_dN_dr_cm3_um": base[nodes+k],
                "SHAP_alpha_radius_um": values[i, 0, k], "SHAP_beta_radius_um": values[i, 1, k],
                "SHAP_alpha_density": values[i, 0, nodes+k], "SHAP_beta_density": values[i, 1, nodes+k]})
    pd.DataFrame(rows).to_csv(output/"Per_Paired_Node_SHAP.csv", index=False)
    for kind, units, segment in (("radius", "um", slice(0, nodes)),
                                  ("density", "cm^-3 um^-1", slice(nodes, None))):
        for j, feature in enumerate(OPTICAL_FEATURES):
            importance_rows.append({"output_family": kind, "feature": feature, "units": units,
                "mean_absolute_SHAP_over_samples_and_ordinal_nodes": float(by_node[j, segment].mean())})
    pd.DataFrame(importance_rows).to_csv(output/"Separate_Output_Family_Importance.csv", index=False)
    pd.DataFrame({"output_coordinate": output_names, "expected_value": base,
        "alpha_mean_abs_SHAP": by_node[0], "beta_mean_abs_SHAP": by_node[1],
        "units": ["um"]*nodes + ["cm^-3 um^-1"]*nodes}).to_csv(output/"Per_Output_Importance.csv", index=False)
    save_plots(output, by_node, nodes)
    manifest = {"model_schema": metadata["schema_version"], "model_folder": str(folder),
        "model_metadata_sha256": file_hash(folder/"Model_Metadata.json"),
        "source_training_csv_sha256": metadata["source_sha256"],
        "split_manifest_sha256": file_hash(folder/"Split_Manifest.csv"),
        "RH_percent": metadata["RH_percent"], "mixing_ratio": metadata["mixing_ratio"],
        "seed": seed, "background_PSD_count": len(background), "explained_test_PSD_count": len(explained),
        "players": OPTICAL_FEATURES, "derived_features": "Recomputed after each optical replacement.",
        "output": "Full paired radius and density outputs, linear units, sorted by predicted radius.",
        "output_index_meaning": "Ordered node position, not fixed physical radius across samples.",
        "SHAP_method": "Exact four-coalition empirical interventional SHAP, independently per coordinate.",
        "global_importance": "Mean absolute SHAP over samples and ordinal nodes, separately per unit family.",
        "radius_and_density_importance_combined": False,
        "held_fixed": ["RH model", "mixing ratio", "training concentration scenario"],
        "excludes": ["fitted rg/sigma attribution", "common-radius density attribution", "causal interpretation", "uniqueness proof"],
        "off_manifold_note": "Interventional optical replacement may violate alpha-beta dependence.",
        "max_abs_additivity_residual_radius_um": float(np.max(np.abs(residual[:, :nodes]))),
        "max_abs_additivity_residual_density": float(np.max(np.abs(residual[:, nodes:]))),
        "SHAP_value_jitter_or_rescaling": False}
    (output/"SHAP_Metadata.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved complete paired-PSD SHAP: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-folder", required=True, help="One newly trained RH/ratio/scenario folder.")
    parser.add_argument("--background-size", type=int, default=32)
    parser.add_argument("--explain-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-shap", action="store_true")
    args = parser.parse_args()
    if not args.run_shap:
        parser.error("SHAP is disabled by default; explicitly use --run-shap.")
    if args.background_size < 1 or args.explain_size < 1:
        parser.error("Sample counts must be positive.")
    folder = Path(args.model_folder).resolve()
    if folder.name == "Models":
        folder = folder.parent
    process_single_scenario(folder, args.background_size, args.explain_size, args.seed)


if __name__ == "__main__":
    main()
