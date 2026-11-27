"""Reference implementation: independent RH models, whole-PSD optics, known r.

This changes the learning problem and requires new training and downstream
predictor changes. Historical two-output models/metrics are incompatible.
No training happens on import. Configure RH_DATASETS before an intentional run.
Source CSVs and historical results are never overwritten.

Training contract
-----------------
Each group_id is ONE complete simulated PSD. Legacy sim_bext/sim_bak rows
are additive radius-bin contributions (see the accompanying N0_analyser.py),
not independent whole-distribution observations. Sum them within each group.
The radius Rp_mix is a known query coordinate, NOT a prediction target.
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
from sklearn.preprocessing import MinMaxScaler


PROJECT_ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = "whole_psd_known_radius_v1"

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
            "log_lidar_ratio", "radius_um", "log_radius_um"]


def features_for_queries(alpha, beta, radius):
    """Known radius is a query coordinate, not an extra measured channel."""
    alpha, beta, radius = np.broadcast_arrays(
        np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float),
        np.asarray(radius, dtype=float))
    if any(np.any(~np.isfinite(x) | (x <= 0)) for x in (alpha, beta, radius)):
        raise ValueError("Optical inputs and query radii must be finite and positive.")
    ratio = alpha / beta
    values = [alpha, beta, ratio, np.sqrt(alpha * beta), np.log10(alpha),
              np.log10(beta), alpha ** 2, beta ** 2, np.log10(ratio),
              radius, np.log10(radius)]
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
        raise ValueError("Known radii and dN/dr targets must be positive.")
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
    templates = []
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
        templates.append({"group_id": str(gid), "alpha_532": totals[0],
                          "beta_532": totals[1], "radius_um": sorted(radii.tolist())})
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
    return result, templates


def build_network(input_size, seed):
    # Imported only during intentional training, never for static inspection.
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.layers.Input(shape=(input_size,))
    hidden = tf.keras.layers.Dense(128, activation="swish")(inputs)
    hidden = tf.keras.layers.Dense(64, activation="swish")(hidden)
    outputs = tf.keras.layers.Dense(1)(hidden)  # log10 n(r) ONLY
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.002), loss="mse")
    return model


def fit_base_models(X, y_log, seed):
    """Fit preprocessing only on the rows supplied to this training call."""
    sx, sy = MinMaxScaler(), MinMaxScaler()
    xs = sx.fit_transform(X)
    ys = sy.fit_transform(y_log.reshape(-1, 1)).ravel()
    rf = RandomForestRegressor(n_estimators=100, max_depth=RF_MAX_DEPTH,
                               n_jobs=-1, random_state=seed)
    gb = GradientBoostingRegressor(n_estimators=200, max_depth=6,
                                    learning_rate=0.1, random_state=seed)
    nn = build_network(xs.shape[1], seed)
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
        columns.append(models["sy"].inverse_transform(
            np.asarray(prediction).reshape(-1, 1)).ravel())
    return np.column_stack(columns)


def train_models_set(X_train, y_train_log, split_groups):
    """Grouped out-of-fold stacking; outer test PSDs are never seen here."""
    count = len(np.unique(split_groups))
    if count < 2:
        raise ValueError("At least two independent training PSD groups are needed.")
    folds = GroupKFold(n_splits=min(5, count))
    oof = np.full((len(y_train_log), 3), np.nan)
    for fold, (tr, va) in enumerate(folds.split(X_train, y_train_log, split_groups)):
        # Fold-local scalers prevent validation-fold information entering training.
        models = fit_base_models(X_train.iloc[tr], y_train_log[tr], SEED + fold)
        oof[va] = base_predictions_log(models, X_train.iloc[va])
        del models
        import tensorflow as tf
        tf.keras.backend.clear_session()
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete/nonfinite out-of-fold predictions.")
    meta = GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                     learning_rate=0.05, random_state=SEED)
    meta.fit(oof, y_train_log)
    models = fit_base_models(X_train, y_train_log, SEED)
    models["Meta"] = meta
    return models


def predict_nr(models, alpha, beta, radius):
    X = features_for_queries(alpha, beta, radius)
    predicted_log = models["Meta"].predict(base_predictions_log(models, X))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values = np.power(10.0, predicted_log)
    if np.any(~np.isfinite(values) | (values <= 0)):
        raise ValueError("Invalid predicted PSD; do not clip it into a valid result.")
    return values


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


def calc_metrics_detailed(truth, prediction):
    return {"R2_n(r)": float(r2_score(truth, prediction)),
            "RMSE_n(r)": float(np.sqrt(mean_squared_error(truth, prediction))),
            "MAPE_n(r)_percent": float(100*mean_absolute_percentage_error(truth, prediction)),
            "RMSE_log10_n(r)": float(np.sqrt(mean_squared_error(
                np.log10(truth), np.log10(prediction))))}


def select_template_grid(library, alpha, beta, distance_scale):
    """Training-only nearest template; no observed PSD/true test labels used.

    Compare complete-PSD log optical totals, scaled by TRAIN library log SD.
    Return radius nodes only; never return the template's n(r) as predictions.
    This is a conditional template assumption, not uniqueness of the inverse.
    Optical totals retain their source N0 scale; no unvalidated N0 rescaling.
    """
    if not library:
        raise ValueError("Empty training template library.")
    observed = np.log10([float(alpha), float(beta)])
    if not np.isfinite(observed).all():
        raise ValueError("Optical inputs must be finite and positive.")
    reference = np.log10([[x["alpha_532"], x["beta_532"]] for x in library])
    # Reject extrapolation outside the training library's optical envelope.
    if np.any(observed < reference.min(axis=0)) or np.any(observed > reference.max(axis=0)):
        raise ValueError("Averaged optics are outside this model's training envelope.")
    distances = np.linalg.norm((reference-observed)/np.asarray(distance_scale), axis=1)
    ordering = sorted(range(len(library)), key=lambda i: (distances[i], library[i]["group_id"]))
    selected = library[ordering[0]]
    return np.asarray(selected["radius_um"], float), {
        "selected_template": selected["group_id"], "match_distance": float(distances[ordering[0]]),
        "top_candidates": [{"group_id": library[i]["group_id"], "distance": float(distances[i])}
                           for i in ordering[:5]],
        "ambiguity_note": "Nearest template does not establish PSD uniqueness."}


def predict_layer_psd(models, metadata, library, mean_extinction, mean_backscatter,
                      rh_percent, valid_pair_count, radius_um=None):
    """Interface for future CALIPSO code: ONE screened layer-average pair.

    Caller must establish overpass, height bin, paired QC and actual layer RH.
    If radius_um is absent, select nodes from the training-only template library.
    Supplied nodes are an explicit external grid assumption, not observed radii.
    """
    if metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Incompatible legacy two-output model.")
    if not np.isclose(float(rh_percent), metadata["RH_percent"], rtol=0, atol=1e-6):
        raise ValueError("Wrong RH model; upstream routing must select a matching RH.")
    if not isinstance(valid_pair_count, (int, np.integer)) or valid_pair_count < 5:
        raise ValueError("A layer needs at least five valid paired observations.")
    # Validate the averaged optical inputs even when using a supplied grid.
    features_for_queries(mean_extinction, mean_backscatter, [1.0])
    matched_grid, match = select_template_grid(library, mean_extinction, mean_backscatter,
                                               metadata["template_log_optics_scale"])
    if radius_um is None:
        radius = matched_grid
        match["grid_source"] = "nearest_training_template"
    else:
        radius = np.asarray(radius_um, float)
        if radius.ndim != 1 or len(radius) < 4 or np.any(np.diff(radius) <= 0):
            raise ValueError("Supply >=4 strictly increasing preset radius nodes.")
        if radius[0] < metadata["radius_min_um"] or radius[-1] > metadata["radius_max_um"]:
            raise ValueError("Query radii outside the training radius envelope.")
        match["grid_source"] = "caller_supplied_preset_grid"
    nr = predict_nr(models, mean_extinction, mean_backscatter, radius)
    curve = pd.DataFrame({"radius_um": radius, "predicted_dN_dr_cm3_um": nr})
    try:
        parameters, fitted = fit_lognormal_psd(radius, nr)
        curve["fitted_dN_dr_cm3_um"] = fitted
    except ValueError as error:
        parameters = {"fit_status": "failed", "reason": str(error)}
    return curve, {**match, **parameters, "RH_percent": float(rh_percent),
                   "valid_optical_pairs": int(valid_pair_count)}


def evaluate_split(models, data, indices, library, metadata, name, noise_fraction=0.0):
    """Evaluate the deployed grid selection; truth is used only after prediction.

    Noise: positive multiplicative lognormal, mean factor 1, relative SD as
    configured, independent alpha/beta per PSD; this is NOT CALIOP uncertainty
    propagation. No noisy/clean duplicate PSD is admitted to another split.
    """
    rng = np.random.default_rng(SEED)
    curves, summaries = [], []
    for gid, group in data.iloc[indices].groupby("PSD_id", sort=True):
        group = group.sort_values("Rp_mix")
        alpha, beta = float(group["alpha_532"].iloc[0]), float(group["beta_532"].iloc[0])
        if noise_fraction:
            s = np.sqrt(np.log1p(noise_fraction**2))
            alpha, beta = np.array([alpha, beta])*rng.lognormal(-s*s/2, s, 2)
        summary = {"PSD_id": gid, "dataset": name}
        try:
            radius, match = select_template_grid(library, alpha, beta,
                                                  metadata["template_log_optics_scale"])
            predicted = predict_nr(models, alpha, beta, radius)
            # Finite-range truth only: never zero-fill or extrapolate test PSDs.
            truth_r, truth_y = group["Rp_mix"].to_numpy(), group["target_nr"].to_numpy()
            overlap = (radius >= truth_r.min()) & (radius <= truth_r.max())
            true = np.full(len(radius), np.nan)
            true[overlap] = np.exp(np.interp(np.log(radius[overlap]),
                                            np.log(truth_r), np.log(truth_y)))
            summary.update({**match, "prediction_status": "success",
                            "selected_node_count": len(radius),
                            "truth_overlap_node_count": int(overlap.sum())})
            if overlap.sum() >= 2:
                summary.update(calc_metrics_detailed(true[overlap], predicted[overlap]))
                summary["metric_status"] = "finite_range_overlap_only"
            else:
                summary["metric_status"] = "insufficient_truth_grid_overlap"
            try:
                fitted, fitted_y = fit_lognormal_psd(radius, predicted)
                summary.update(fitted)
            except ValueError as error:
                fitted_y = np.full(len(radius), np.nan)
                summary.update({"fit_status": "failed", "fit_reason": str(error)})
            curves.append(pd.DataFrame({"PSD_id": gid, "dataset": name,
                "radius_um": radius, "predicted_dN_dr_cm3_um": predicted,
                "fitted_dN_dr_cm3_um": fitted_y, "true_dN_dr_on_overlap": true}))
        except ValueError as error:
            summary.update({"prediction_status": "failed", "reason": str(error)})
        summaries.append(summary)
    return (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(),
            pd.DataFrame(summaries))


def save_models(models, folder):
    folder.mkdir()
    for label, filename in (("RF", "rf.joblib"), ("GB", "gb.joblib"),
                            ("Meta", "meta.joblib"), ("sx", "x_scaler.joblib"),
                            ("sy", "y_scaler.joblib")):
        joblib.dump(models[label], folder/filename)
    models["NN"].save(str(folder/"nn_model.keras"))


def load_reference_model(scenario_folder):
    """Load only a NEW schema model; never silently accept two-output models."""
    import tensorflow as tf
    folder = Path(scenario_folder)
    metadata = json.loads((folder/"Model_Metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION or metadata.get("features") != FEATURES:
        raise ValueError("Incompatible model schema or input feature order.")
    model_folder = folder/"Models"
    models = {key: joblib.load(model_folder/filename) for key, filename in (
        ("RF", "rf.joblib"), ("GB", "gb.joblib"), ("Meta", "meta.joblib"),
        ("sx", "x_scaler.joblib"), ("sy", "y_scaler.joblib"))}
    models["NN"] = tf.keras.models.load_model(str(model_folder/"nn_model.keras"), compile=False)
    library = json.loads((folder/"Training_Template_Library.json").read_text(encoding="utf-8"))
    return models, metadata, library


def process_single_scenario(file_path, output_base_dir, rh_percent, optical_layout,
                            noise_fraction=0.4, block_column=None):
    file_path = Path(file_path)
    data, templates = prepare_groups(pd.read_csv(file_path), rh_percent, optical_layout)
    groups = data["split_group"].to_numpy()
    if block_column is not None:
        if block_column not in data or data[block_column].isna().any():
            raise ValueError(f"Missing block column: {block_column}")
        if data.groupby("PSD_id")[block_column].nunique().max() != 1:
            raise ValueError("A PSD must belong to exactly one hold-out block.")
        # Equal rg/sg combinations must not cross block boundaries either.
        if data.groupby("split_group")[block_column].nunique().max() != 1:
            raise ValueError("A preset PSD combination spans multiple blocks.")
        groups = data[block_column].astype(str).to_numpy()
    if len(np.unique(groups)) < 3:
        raise ValueError("Need >=3 independent groups/blocks for outer and inner splits.")
    tr, te = next(GroupShuffleSplit(n_splits=1, train_size=0.7,
                                    random_state=SEED).split(data, groups=groups))
    if len(np.unique(groups[tr])) < 2:
        raise ValueError("Not enough training groups for grouped stacking.")
    train_ids = set(data.iloc[tr]["PSD_id"])
    library = [t for t in templates if t["group_id"] in train_ids]
    reference = np.log10([[t["alpha_532"], t["beta_532"]] for t in library])
    scale = reference.std(axis=0)
    scale[scale == 0] = 1.0
    X = features_for_queries(data["alpha_532"], data["beta_532"], data["Rp_mix"])
    y = np.log10(data["target_nr"].to_numpy())
    ratio = next((r for r in RATIOS if r in file_path.stem), None)
    if ratio is None:
        raise ValueError("Cannot identify mixing ratio from the source filename.")
    # One scenario file must contain one concentration/calibration setting.
    for col in ("Assumed_N0", "Scenario_ID"):
        if col in data and (data[col].isna().any() or data[col].nunique() != 1):
            raise ValueError(f"A model scenario must contain exactly one {col}.")
    metadata = {"schema_version": SCHEMA_VERSION, "RH_percent": rh_percent,
        "source_csv": str(file_path.resolve()),
        "source_sha256": hashlib.sha256(file_path.read_bytes()).hexdigest(),
        "mixing_ratio": ratio, "optical_layout": optical_layout,
        "features": FEATURES, "output": "log10(dN/dr)",
        "radius_role": "known query coordinate; not predicted",
        "optical_units": ["km^-1", "km^-1 sr^-1"], "PSD_units": "cm^-3 um^-1",
        "radius_min_um": float(data.iloc[tr]["Rp_mix"].min()),
        "radius_max_um": float(data.iloc[tr]["Rp_mix"].max()),
        "template_log_optics_scale": scale.tolist(),
        "split": "grouped preset PSD 70/30" if block_column is None else f"blocked by {block_column}",
        "seed": SEED, "rf_max_depth": RF_MAX_DEPTH,
        "train_PSD_count": int(data.iloc[tr]["PSD_id"].nunique()),
        "test_PSD_count": int(data.iloc[te]["PSD_id"].nunique()),
        "inner_cross_validation": "GroupKFold with fold-local X/y scalers",
        "N0_prior_is_feature": False, "postprocessing_blend": False,
        "test_noise_relative_SD": noise_fraction,
        "noise_model": "independent mean-one multiplicative lognormal per PSD optical pair",
        "upstream_N0_calibration_audited": False,
        "scientific_validation": "New reference workflow; assess new results before publication."}
    for col in ("Assumed_N0", "Scenario_ID"):
        if col in data:
            metadata[col] = float(data[col].iloc[0])
    folder = Path(output_base_dir)/f"RH_{rh_percent:g}"/ratio/file_path.stem
    folder.mkdir(parents=True, exist_ok=False)
    models = train_models_set(X.iloc[tr], y[tr], groups[tr])
    save_models(models, folder/"Models")
    (folder/"Model_Metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (folder/"Training_Template_Library.json").write_text(json.dumps(library, indent=2), encoding="utf-8")
    split = data[["PSD_id", "group_id", "split_group", "Rp_mix"]].copy()
    split["dataset"] = "train"
    split.loc[te, "dataset"] = "test"
    split.to_csv(folder/"Split_Manifest.csv", index=False)
    results = []
    for label, idx, noise in (("Train", tr, 0.0), ("Test", te, 0.0),
                               ("Test_Noisy", te, noise_fraction)):
        if label == "Test_Noisy" and not noise:
            continue
        curves, scores = evaluate_split(models, data, idx, library, metadata, label, noise)
        curves.to_csv(folder/f"{label}_PSD_Predictions.csv", index=False)
        scores.to_csv(folder/f"{label}_Per_PSD_Metrics.csv", index=False)
        for metric in ("R2_n(r)", "RMSE_n(r)", "MAPE_n(r)_percent", "RMSE_log10_n(r)"):
            values = scores[metric].dropna() if metric in scores else pd.Series(dtype=float)
            results.append({"dataset": label, "metric": metric,
                "median_per_PSD": float(values.median()) if len(values) else None,
                "scored_PSD_count": len(values), "total_PSD_count": len(scores),
                "failed_prediction_count": int((scores["prediction_status"] == "failed").sum()),
                "metric_scope": "prediction vs interpolated truth on finite overlapping nodes only"})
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
