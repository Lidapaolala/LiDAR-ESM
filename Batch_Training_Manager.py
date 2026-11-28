"""Reference implementation: one optical pair predicts a complete paired PSD.

This changes the learning problem and requires new training. The matching
predictor, CALIPSO, UI and SHAP modules use the same v2 output contract.
Historical pointwise models/metrics are incompatible.
No training happens on import. Configure RH_DATASETS before an intentional run.
Source CSVs and historical results are never overwritten.

Training contract
-----------------
Each group_id is ONE complete simulated PSD. Legacy sim_bext/sim_bak rows
are additive radius-bin contributions (see the accompanying N0_analyser.py),
not independent whole-distribution observations. Sum them within each group.
Sort each complete group by Rp_mix. One group is one learning sample, with
targets [log10(r_1)..log10(r_m), log10(n_1)..log10(n_m)]. Both coordinates
are predicted jointly. Every group within a model must have the same m.
Radius is NOT an input, and no radius/template lookup is used at inference.
target_nr is interpreted as dN/dr [cm^-3 um^-1]. Upstream N0 calibration and
PSD normalization still need their separate scientific audit.

Observation contract
--------------------
Upstream CALIOP processing must quality-screen paired observations, group by
overpass and 0.1-km bin, and average alpha/beta from >=5 valid pairs. Pass ONE
such averaged pair to predict_layer_psd(), with the matching RH model. This
module does not implement or claim that upstream screening has been done.
"""

from pathlib import Path
import argparse
import hashlib
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler


PROJECT_ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = "whole_psd_joint_radius_density_v2"

# Explicit RH-to-source mapping. No default RH is inferred for the legacy CSVs.
# Example ONLY after verifying the RH of the actual source files:
# RH_DATASETS = {
#     40: {"source_root": PROJECT_ROOT / "RH_40",
#          "optical_layout": "row_contributions"},
#     60: {"source_root": PROJECT_ROOT / "RH_60",
#          "optical_layout": "row_contributions"},
# }
# Already-integrated inputs must explicitly declare "group_totals" instead.
RH_DATASETS = {}
RATIOS = ("1v1v1", "1v2v3", "3v1v1", "5v1v1")
SEED = 42
RF_MAX_DEPTH = 10  # GitHub reference setting; does not change research copies.
FEATURES = ["alpha_532", "beta_532", "lidar_ratio", "geometric_mean",
            "log_alpha", "log_beta", "alpha_squared", "beta_squared",
            "log_lidar_ratio"]


def features_from_optics(alpha, beta):
    """Only two independent inputs; other columns are deterministic transforms."""
    alpha, beta = np.broadcast_arrays(
        np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float))
    if any(np.any(~np.isfinite(x) | (x <= 0)) for x in (alpha, beta)):
        raise ValueError("Optical inputs must be finite and positive.")
    ratio = alpha / beta
    values = [alpha, beta, ratio, np.sqrt(alpha * beta), np.log10(alpha),
              np.log10(beta), alpha ** 2, beta ** 2, np.log10(ratio)]
    matrix = np.column_stack([x.ravel() for x in values])
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Nonfinite engineered features.")
    return pd.DataFrame(matrix, columns=FEATURES)


def prepare_groups(data, rh_percent, optical_layout):
    required = ["group_id", "Rp_mix", "target_nr", "sim_bext", "sim_bak"]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data["group_id"].isna().any():
        raise ValueError("Missing PSD group identifiers.")
    result = data.copy()
    for col in required[1:]:
        result[col] = pd.to_numeric(result[col], errors="raise")
        if not np.isfinite(result[col]).all():
            raise ValueError(f"Invalid data in {col}; rows must not be filled with zero.")
    if (result[["Rp_mix", "target_nr"]] <= 0).any().any():
        raise ValueError("Radius and dN/dr targets must be positive.")
    if (result[["sim_bext", "sim_bak"]] < 0).any().any():
        raise ValueError("Negative simulated optical contributions.")
    # If RH is stored in a source file, require agreement with explicit config.
    for col, multiplier in (("RH_percent", 1.0), ("RH_fraction", 100.0)):
        if col in result:
            observed = pd.to_numeric(result[col], errors="raise").to_numpy() * multiplier
            if not np.all(np.isfinite(observed)) or not np.allclose(
                    observed, rh_percent, rtol=0, atol=1e-6):
                raise ValueError(f"Mixed/mismatched RH in {col}.")
    if optical_layout not in {"row_contributions", "group_totals"}:
        raise ValueError("Declare optical_layout: row_contributions or group_totals.")
    for gid, group in result.groupby("group_id", sort=True):
        radii = group["Rp_mix"].to_numpy()
        if len(radii) < 4 or len(np.unique(radii)) != len(radii):
            raise ValueError(f"PSD {gid}: need >=4 distinct, positive radius nodes.")
        # One physical distribution per group; do not infer groups from row order.
        for col in ("geo_mean", "geo_std", "Scenario_ID", "Assumed_N0"):
            if col in group and (group[col].isna().any() or group[col].nunique() != 1):
                raise ValueError(f"PSD {gid} contains multiple/missing {col} values.")
        totals = []
        for col in ("sim_bext", "sim_bak"):
            values = group[col].to_numpy()
            if optical_layout == "row_contributions":
                total = float(values.sum())
            else:
                if not np.allclose(values, values[0], rtol=1e-10, atol=0):
                    raise ValueError(f"PSD {gid}: {col} is not a constant group total.")
                total = float(values[0])
            if not np.isfinite(total) or total <= 0:
                raise ValueError(f"PSD {gid} has invalid total optics.")
            totals.append(total)
        result.loc[group.index, "alpha_532"] = totals[0]
        result.loc[group.index, "beta_532"] = totals[1]
    result["PSD_id"] = result["group_id"].astype(str)
    # Identical preset PSDs must stay together, even if group IDs differ.
    split_keys = {}
    for gid, group in result.groupby("PSD_id", sort=True):
        group = group.sort_values("Rp_mix")
        payload = group[["Rp_mix", "target_nr"]].to_numpy(dtype="<f8").tobytes()
        if {"geo_mean", "geo_std"}.issubset(group.columns):
            payload = json.dumps([float(group["geo_mean"].iloc[0]),
                                  float(group["geo_std"].iloc[0])]).encode()
        split_keys[gid] = hashlib.sha256(payload).hexdigest()
    result["split_group"] = result["PSD_id"].map(split_keys)
    return result


def pack_psd_samples(data):
    """One sorted, paired target vector per complete PSD; no padding/truncation."""
    counts = data.groupby("PSD_id", sort=True).size()
    if counts.nunique() != 1:
        raise ValueError("All PSD groups in a model must have the same node count.")
    records, targets = [], []
    for gid, group in data.groupby("PSD_id", sort=True):
        ordered = group.sort_values("Rp_mix", kind="stable")
        record = {"PSD_id": gid, "alpha_532": float(ordered.alpha_532.iloc[0]),
                  "beta_532": float(ordered.beta_532.iloc[0]),
                  "split_group": ordered.split_group.iloc[0]}
        records.append(record)
        targets.append(np.log10(np.r_[ordered.Rp_mix.to_numpy(float),
                                       ordered.target_nr.to_numpy(float)]))
    return pd.DataFrame(records), np.asarray(targets), int(counts.iloc[0])


def build_network(input_size, output_size, seed):
    # Imported only during intentional training, never for static inspection.
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.layers.Input(shape=(input_size,))
    hidden = tf.keras.layers.Dense(128, activation="swish")(inputs)
    hidden = tf.keras.layers.Dense(64, activation="swish")(hidden)
    outputs = tf.keras.layers.Dense(output_size)(hidden)  # all paired r,n targets
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.002), loss="mse")
    return model


def fit_base_models(X, y_log, seed):
    """Fit preprocessing only on complete PSD samples in this training fold."""
    sx, sy = MinMaxScaler(), MinMaxScaler()
    xs = sx.fit_transform(X)
    ys = sy.fit_transform(y_log)
    rf = RandomForestRegressor(n_estimators=100, max_depth=RF_MAX_DEPTH,
                               n_jobs=-1, random_state=seed)
    gb = MultiOutputRegressor(GradientBoostingRegressor(n_estimators=200, max_depth=6,
                                    learning_rate=0.1, random_state=seed))
    nn = build_network(xs.shape[1], ys.shape[1], seed)
    rf.fit(xs, ys)
    gb.fit(xs, ys)
    nn.fit(xs, ys, epochs=60, batch_size=32, shuffle=True, verbose=0)
    return {"RF": rf, "GB": gb, "NN": nn, "sx": sx, "sy": sy}


def base_predictions_log(models, X):
    xs = models["sx"].transform(X)
    columns = []
    for name in ("RF", "GB", "NN"):
        prediction = (models[name].predict(xs, verbose=0) if name == "NN"
                      else models[name].predict(xs))
        columns.append(models["sy"].inverse_transform(np.asarray(prediction)))
    return np.concatenate(columns, axis=1)


def train_models_set(X_train, y_train_log, split_groups):
    """Grouped out-of-fold stacking; outer test PSDs are never seen here."""
    count = len(np.unique(split_groups))
    if count < 2:
        raise ValueError("At least two independent training PSD groups are needed.")
    folds = GroupKFold(n_splits=min(5, count))
    oof = np.full((len(y_train_log), 3*y_train_log.shape[1]), np.nan)
    for fold, (tr, va) in enumerate(folds.split(X_train, y_train_log, split_groups)):
        # Fold-local scalers prevent validation-fold information entering training.
        models = fit_base_models(X_train.iloc[tr], y_train_log[tr], SEED + fold)
        oof[va] = base_predictions_log(models, X_train.iloc[va])
        del models
        import tensorflow as tf
        tf.keras.backend.clear_session()
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete/nonfinite out-of-fold predictions.")
    meta = MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                     learning_rate=0.05, random_state=SEED))
    meta.fit(oof, y_train_log)
    models = fit_base_models(X_train, y_train_log, SEED)
    models["Meta"] = meta
    return models


def predict_psd_sets(models, alpha, beta):
    """Return paired arrays [sample, ordered_node]. No radius input or lookup.

    Sorting always moves each predicted density with its own predicted radius.
    Duplicate radii fail; no clipping, smoothing or fit replaces raw predictions.
    """
    X = features_from_optics(alpha, beta)
    predicted_log = models["Meta"].predict(base_predictions_log(models, X))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values = np.power(10.0, predicted_log)
    if np.any(~np.isfinite(values) | (values <= 0)):
        raise ValueError("Invalid predicted PSD; do not clip it into a valid result.")
    if values.ndim != 2 or values.shape[1] < 8 or values.shape[1] % 2:
        raise ValueError("Expected an even-length complete radius/density vector.")
    radii, density = np.split(values, 2, axis=1)
    order = np.argsort(radii, axis=1, kind="stable")
    reordered = np.any(order != np.arange(radii.shape[1]), axis=1)
    radii = np.take_along_axis(radii, order, axis=1)
    density = np.take_along_axis(density, order, axis=1)
    if np.any(np.diff(radii, axis=1) <= 0):
        raise ValueError("Predicted radius nodes are not distinct.")
    return radii, density, reordered


def fit_lognormal_psd(radius, nr):
    """Fit standard dN/dr; raw model predictions remain unchanged."""
    order = np.argsort(radius)
    r = np.asarray(radius, float)[order]
    y = np.asarray(nr, float)[order]
    if len(r) < 4 or len(np.unique(r)) != len(r):
        raise ValueError("Need at least four distinct radii for a PSD fit.")
    if np.any(~np.isfinite(r) | ~np.isfinite(y) | (r <= 0) | (y <= 0)):
        raise ValueError("Invalid radius/PSD for fitting.")
    log_r = np.log(r)
    weights = np.gradient(log_r)
    weights /= weights.sum()
    # y*r is used only for initialization of standard dN/dr parameters.
    moment_weights = y * r * weights
    moment_weights /= moment_weights.sum()
    mu = float(np.sum(moment_weights * log_r))
    width = max(float(np.sqrt(np.sum(moment_weights * (log_r - mu) ** 2))), 0.05)
    log_N = float(np.max(np.log(y) + log_r) + np.log(np.sqrt(2*np.pi)*width))

    def log_density(parameters):
        ln_N, ln_rg, ln_sigma = parameters
        return (ln_N - log_r - np.log(np.sqrt(2*np.pi)*ln_sigma)
                - 0.5 * ((log_r-ln_rg)/ln_sigma)**2)

    fit = least_squares(lambda p: np.sqrt(weights)*(log_density(p)-np.log(y)),
                        x0=[log_N, mu, width],
                        bounds=([-np.inf, -np.inf, 1e-6], [np.inf, np.inf, np.inf]))
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("Lognormal fit did not converge.")
    ln_N, ln_rg, ln_sigma = fit.x
    with np.errstate(over="ignore", invalid="ignore"):
        parameters = {"N0_fitted_full_lognormal_cm3": float(np.exp(ln_N)),
                      "rg_um": float(np.exp(ln_rg)), "sigma_g": float(np.exp(ln_sigma))}
        # Raw finite-range moments use quadrature, not occurrence counts.
        moment2 = np.trapz(y * r**2, r)
        reff = float(np.trapz(y * r**3, r) / moment2)
        parameters["reff_raw_finite_range_um"] = reff
        parameters["reff_fitted_full_lognormal_um"] = float(np.exp(ln_rg+2.5*ln_sigma**2))
    if not all(np.isfinite(v) and v > 0 for v in parameters.values()):
        raise ValueError("Nonfinite fitted parameters/moments.")
    parameters["fit_log_residual_rmse"] = float(np.sqrt(np.mean((log_density(fit.x)-np.log(y))**2)))
    parameters["fit_status"] = "success"
    return parameters, np.exp(log_density(fit.x))


def calc_metrics_detailed(truth, prediction, label):
    """Keep radius-coordinate scores separate from PSD-density scores."""
    return {f"R2_{label}": float(r2_score(truth, prediction)),
            f"RMSE_{label}": float(np.sqrt(mean_squared_error(truth, prediction))),
            f"MAPE_{label}_percent": float(100*mean_absolute_percentage_error(truth, prediction)),
            f"RMSE_log10_{label}": float(np.sqrt(mean_squared_error(
                np.log10(truth), np.log10(prediction))))}


def predict_layer_psd(models, metadata, mean_extinction, mean_backscatter,
                      rh_percent, valid_pair_count):
    """One screened layer-average optical pair -> one complete paired PSD.

    RH selects an independently trained model; it is not a third optical input.
    No caller-supplied radius, nearest template or fitted parameter is an input.
    """
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Incompatible model; retrain the complete-PSD vector model.")
    if not np.isclose(float(rh_percent), metadata["RH_percent"], rtol=0, atol=1e-6):
        raise ValueError("Wrong RH model; select a matching trained model.")
    if isinstance(valid_pair_count, bool) or not isinstance(valid_pair_count, (int, np.integer)) or valid_pair_count < 5:
        raise ValueError("A layer needs at least five valid paired observations.")
    if np.ndim(mean_extinction) != 0 or np.ndim(mean_backscatter) != 0:
        raise ValueError("Pass exactly one averaged optical pair for one layer.")
    radii, density, reordered = predict_psd_sets(models, mean_extinction, mean_backscatter)
    if radii.shape != (1, int(metadata["node_count"])):
        raise ValueError("Output node count disagrees with model metadata.")
    radius, nr = radii[0], density[0]
    curve = pd.DataFrame({"node_index": np.arange(1, len(radius)+1),
                          "radius_um": radius, "predicted_dN_dr_cm3_um": nr})
    optics = np.array([mean_extinction, mean_backscatter], float)
    outside = bool(np.any(optics < np.asarray(metadata["training_optics_min"])) or
                   np.any(optics > np.asarray(metadata["training_optics_max"])))
    diagnostics = {"radius_source": "joint_model_output", "node_count": len(radius),
        "radius_min_um": float(radius.min()), "radius_max_um": float(radius.max()),
        "paired_nodes_reordered": bool(reordered[0]),
        "outside_training_optical_box": outside,
        "RH_percent": float(rh_percent), "valid_optical_pairs": int(valid_pair_count),
        "raw_prediction_modified_by_fit": False}
    try:
        parameters, fitted = fit_lognormal_psd(radius, nr)
        curve["fitted_dN_dr_cm3_um"] = fitted
        diagnostics.update(parameters)
    except (ValueError, FloatingPointError, OverflowError) as error:
        diagnostics.update({"fit_status": "failed", "fit_reason": str(error)})
    return curve, diagnostics


def evaluate_split(models, data, samples, sample_indices, name, noise_fraction=0.0):
    """Evaluate both output coordinates, then n(r) at overlapping physical r.

    Ordinal scores compare sorted node positions; these are NOT common-radius
    density errors. Physical-density scores interpolate truth only inside its
    finite support. Noise is independent, mean-one multiplicative lognormal
    per complete-PSD optical pair, not propagated CALIOP measurement error.
    """
    rng = np.random.default_rng(SEED)
    curves, summaries = [], []
    grouped = {gid: group.sort_values("Rp_mix") for gid, group in data.groupby("PSD_id")}
    for _, sample in samples.iloc[sample_indices].iterrows():
        gid = sample["PSD_id"]
        group = grouped[gid]
        alpha, beta = float(sample.alpha_532), float(sample.beta_532)
        if noise_fraction:
            s = np.sqrt(np.log1p(noise_fraction**2))
            alpha, beta = np.array([alpha, beta])*rng.lognormal(-s*s/2, s, 2)
        summary = {"PSD_id": gid, "dataset": name, "alpha_532_input": alpha, "beta_532_input": beta}
        try:
            rr, yy, reordered = predict_psd_sets(models, alpha, beta)
            radius, predicted = rr[0], yy[0]
            truth_r, truth_y = group.Rp_mix.to_numpy(float), group.target_nr.to_numpy(float)
            if radius.shape != truth_r.shape:
                raise ValueError("Predicted and target complete sets differ in node count.")
            summary.update({"prediction_status": "success", "node_count": len(radius),
                            "paired_nodes_reordered": bool(reordered[0])})
            summary.update(calc_metrics_detailed(truth_r, radius, "radius_ordinal_um"))
            summary.update(calc_metrics_detailed(truth_y, predicted, "density_ordinal"))
            overlap = (radius >= truth_r.min()) & (radius <= truth_r.max())
            true = np.full(len(radius), np.nan)
            true[overlap] = np.exp(np.interp(np.log(radius[overlap]), np.log(truth_r), np.log(truth_y)))
            summary["physical_overlap_node_count"] = int(overlap.sum())
            summary["physical_overlap_fraction"] = float(overlap.mean())
            if overlap.sum() >= 2:
                summary.update(calc_metrics_detailed(true[overlap], predicted[overlap], "density_physical_overlap"))
            try:
                fitted, fitted_y = fit_lognormal_psd(radius, predicted)
                summary.update(fitted)
            except (ValueError, FloatingPointError, OverflowError) as error:
                fitted_y = np.full(len(radius), np.nan)
                summary.update({"fit_status": "failed", "fit_reason": str(error)})
            curves.append(pd.DataFrame({"PSD_id": gid, "dataset": name,
                "node_index": np.arange(1, len(radius)+1), "radius_um": radius,
                "predicted_dN_dr_cm3_um": predicted, "true_radius_ordinal_um": truth_r,
                "true_dN_dr_ordinal": truth_y, "true_dN_dr_at_predicted_radius": true,
                "fitted_dN_dr_cm3_um": fitted_y}))
        except ValueError as error:
            summary.update({"prediction_status": "failed", "reason": str(error)})
        summaries.append(summary)
    return (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(), pd.DataFrame(summaries))


def save_models(models, folder):
    folder.mkdir()
    for label, filename in (("RF", "rf.joblib"), ("GB", "gb.joblib"),
                            ("Meta", "meta.joblib"), ("sx", "x_scaler.joblib"), ("sy", "y_scaler.joblib")):
        joblib.dump(models[label], folder/filename)
    models["NN"].save(str(folder/"nn_model.keras"))


def load_reference_model(scenario_folder):
    """Load only joint complete-vector models; no legacy/template fallback."""
    folder = Path(scenario_folder)
    metadata = json.loads((folder/"Model_Metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION or metadata.get("features") != FEATURES:
        raise ValueError("Incompatible model schema or optical feature order.")
    if int(metadata["node_count"]) < 4 or metadata.get("output_layout") != "log10_r_then_log10_n":
        raise ValueError("Invalid paired PSD output contract.")
    import tensorflow as tf
    model_folder = folder/"Models"
    models = {key: joblib.load(model_folder/filename) for key, filename in (
        ("RF", "rf.joblib"), ("GB", "gb.joblib"), ("Meta", "meta.joblib"),
        ("sx", "x_scaler.joblib"), ("sy", "y_scaler.joblib"))}
    models["NN"] = tf.keras.models.load_model(str(model_folder/"nn_model.keras"), compile=False)
    if models["sy"].n_features_in_ != 2*int(metadata["node_count"]):
        raise ValueError("Saved target dimensions disagree with model metadata.")
    return models, metadata


def process_single_scenario(file_path, output_base_dir, rh_percent, optical_layout,
                            noise_fraction=0.4, block_column=None):
    file_path = Path(file_path)
    data = prepare_groups(pd.read_csv(file_path), rh_percent, optical_layout)
    samples, y, nodes = pack_psd_samples(data)
    groups = samples["split_group"].to_numpy()
    if block_column is not None:
        if block_column not in data or data[block_column].isna().any():
            raise ValueError(f"Missing block column: {block_column}")
        if data.groupby("PSD_id")[block_column].nunique().max() != 1:
            raise ValueError("A PSD must belong to exactly one hold-out block.")
        if data.groupby("split_group")[block_column].nunique().max() != 1:
            raise ValueError("A preset PSD combination spans multiple blocks.")
        blocks = data.groupby("PSD_id")[block_column].first()
        groups = samples.PSD_id.map(blocks).astype(str).to_numpy()
    if len(np.unique(groups)) < 3:
        raise ValueError("Need >=3 independent groups/blocks for outer and inner splits.")
    tr, te = next(GroupShuffleSplit(n_splits=1, train_size=0.7,
                                    random_state=SEED).split(samples, groups=groups))
    if len(np.unique(groups[tr])) < 2:
        raise ValueError("Not enough training groups for grouped stacking.")
    X = features_from_optics(samples.alpha_532, samples.beta_532)
    ratio = next((r for r in RATIOS if r in file_path.stem), None)
    if ratio is None:
        raise ValueError("Cannot identify mixing ratio from the source filename.")
    for col in ("Assumed_N0", "Scenario_ID"):
        if col in data and (data[col].isna().any() or data[col].nunique() != 1):
            raise ValueError(f"A model scenario must contain exactly one {col}.")
    train_rows = data.loc[data.PSD_id.isin(samples.iloc[tr].PSD_id)]
    metadata = {"schema_version": SCHEMA_VERSION, "RH_percent": float(rh_percent),
        "source_csv": str(file_path.resolve()),
        "source_sha256": hashlib.sha256(file_path.read_bytes()).hexdigest(),
        "mixing_ratio": ratio, "optical_layout": optical_layout, "features": FEATURES,
        "independent_inputs": ["alpha_532", "beta_532"],
        "output_layout": "log10_r_then_log10_n", "node_count": nodes,
        "output": "One full paired (r,n) set per optical pair, targets sorted by true radius",
        "radius_role": "jointly predicted output coordinate; never an input or template lookup",
        "optical_units": ["km^-1", "km^-1 sr^-1"], "PSD_units": "cm^-3 um^-1",
        "radius_units": "um", "radius_min_um": float(train_rows.Rp_mix.min()),
        "radius_max_um": float(train_rows.Rp_mix.max()),
        "training_optics_min": samples.iloc[tr][["alpha_532", "beta_532"]].min().tolist(),
        "training_optics_max": samples.iloc[tr][["alpha_532", "beta_532"]].max().tolist(),
        "split": "grouped preset PSD 70/30" if block_column is None else f"blocked by {block_column}",
        "seed": SEED, "rf_max_depth": RF_MAX_DEPTH,
        "train_PSD_count": len(tr), "test_PSD_count": len(te),
        "inner_cross_validation": "GroupKFold with fold-local X/y scalers",
        "N0_prior_is_feature": False, "postprocessing_blend": False,
        "test_noise_relative_SD": noise_fraction,
        "noise_model": "independent mean-one multiplicative lognormal per PSD optical pair",
        "upstream_N0_calibration_audited": False,
        "scientific_validation": "New reference workflow; new training and validation required."}
    for col in ("Assumed_N0", "Scenario_ID"):
        if col in data:
            metadata[col] = float(data[col].iloc[0])
    folder = Path(output_base_dir)/f"RH_{rh_percent:g}"/ratio/file_path.stem
    folder.mkdir(parents=True, exist_ok=False)
    models = train_models_set(X.iloc[tr], y[tr], groups[tr])
    save_models(models, folder/"Models")
    (folder/"Model_Metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    test_ids = set(samples.iloc[te].PSD_id)
    split = data[["PSD_id", "group_id", "split_group", "Rp_mix"]].copy()
    split["dataset"] = np.where(split.PSD_id.isin(test_ids), "test", "train")
    split.to_csv(folder/"Split_Manifest.csv", index=False)
    sample_manifest = samples.copy()
    sample_manifest["holdout_group"] = groups
    sample_manifest["dataset"] = np.where(sample_manifest.PSD_id.isin(test_ids), "test", "train")
    sample_manifest.to_csv(folder/"PSD_Sample_Manifest.csv", index=False)
    results = []
    for label, idx, noise in (("Train", tr, 0.0), ("Test", te, 0.0), ("Test_Noisy", te, noise_fraction)):
        if label == "Test_Noisy" and not noise:
            continue
        curves, scores = evaluate_split(models, data, samples, idx, label, noise)
        curves.to_csv(folder/f"{label}_PSD_Predictions.csv", index=False)
        scores.to_csv(folder/f"{label}_Per_PSD_Metrics.csv", index=False)
        for metric in [c for c in scores if c.startswith(("R2_", "RMSE_", "MAPE_"))]:
            values = scores[metric].dropna()
            results.append({"dataset": label, "metric": metric,
                "median_per_PSD": float(values.median()) if len(values) else None,
                "scored_PSD_count": len(values), "total_PSD_count": len(scores),
                "failed_prediction_count": int(scores.prediction_status.eq("failed").sum()),
                "metric_scope": "ordinal coordinates separately; physical density on finite overlap only"})
    pd.DataFrame(results).to_csv(folder/"Evaluation_Summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Explicitly opt into training.")
    parser.add_argument("--test-noise", type=float, default=0.4,
                        help="Relative SD of optional noisy-test experiment; 0 disables.")
    parser.add_argument("--block-column", default=None,
                        help="Optional actual Df/mixing/other block field present in source CSVs.")
    args = parser.parse_args()
    if not args.train:
        parser.error("Training is disabled by default. Configure RH_DATASETS, then explicitly use --train.")
    if not np.isfinite(args.test_noise) or args.test_noise < 0:
        parser.error("--test-noise must be finite and nonnegative.")
    if not RH_DATASETS:
        parser.error("Configure verified RH_DATASETS; legacy unlabelled CSVs have no assumed RH.")
    tasks = []
    configured_roots = set()
    for rh, config in RH_DATASETS.items():
        rh = float(rh)
        if not np.isfinite(rh) or not 0 <= rh <= 100:
            raise ValueError("RH keys must be percentages between 0 and 100.")
        root = Path(config["source_root"]).resolve()
        if root in configured_roots:
            raise ValueError("Different RH models must not share one unlabelled source root.")
        configured_roots.add(root)
        files = sorted(p for p in root.glob("Output_*_RowMatched/*.csv")
                       if "Scan_Report" not in p.name)
        if not files:
            raise FileNotFoundError(f"No scenario CSVs for RH={rh} in {root}")
        for file in files:
            tasks.append((rh, config["optical_layout"], file))
    # New unique directory; never reuse legacy Final_Results or temporary model paths.
    run_root = PROJECT_ROOT/"Reference_WholePSD_Results"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for rh, layout, file in tasks:
        process_single_scenario(file, run_root, rh, layout, args.test_noise, args.block_column)


if __name__ == "__main__":
    main()
