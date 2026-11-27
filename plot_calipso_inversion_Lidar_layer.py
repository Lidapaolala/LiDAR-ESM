"""CALIPSO reference pipeline for the NEW known-radius PSD training contract.

No training or inversion happens on import. Requires an explicit --run flag,
a verified observation CSV and an explicit registry of newly trained models.
Old two-output Rp/nr models are not compatible.

Within each overpass/0.1-km bin: paired QC -> arithmetic mean alpha/beta and
RH from the SAME rows -> nearest RH model -> training-template radius grid
-> predict n(r) at each known node -> separate lognormal fit.

The radius grid is a conditional modelling choice, not a measured radius or
a unique solution. Save training template identity, matching distance, top
candidates, grid support and candidate-grid sensitivity. Never choose nodes
using desired rg/sigma/reff or literature reference ranges.
"""

from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from Batch_Training_Manager import (
    load_reference_model, predict_layer_psd, fit_lognormal_psd,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT.parent
OBSERVATION_CSV = DATA_ROOT/"ESM"/"CALIPSO_RH_QC_20261127"/"data"/"CALIPSO_matched_native_profiles_RH_QC.csv.gz"
# Complete native profiles are needed here; sparse enriched historical CSVs
# intentionally retain their old Alt and are for correspondence checks only.
BIN_WIDTH_KM = 0.1
MIN_VALID_PAIRS = 5
CAD_LIMITS = (-100, -20)
QC_ALLOWED = (0, 1, 16, 18)
DEFAULT_RH_LEVELS = (0, 30, 40, 50, 60, 70, 90, 95)

# Example JSON structure. Product-defined sentinels, field names, case scope
# and model paths must be filled from the verified source before use.
# {
#   "columns": {"rh": "RH_percent"},
#   "units": {"alt": "km", "ext": "km^-1", "bak": "km^-1 sr^-1", "rh": "percent"},
#   "native_profiles_complete": true,
#   "native_bins_per_profile": 399,
#   "product_version": "REPLACE_WITH_VERIFIED_VERSION",
#   "uncertainty_storage_dtype": "float32",
#   "extinction_uncertainty_flag": 99.9,
#   "invalid_values": {"ext": [], "bak": [], "ext_unc": [], "bak_unc": []},
#   "maximum_RH_distance_percent": 10,
#   "rh_levels": [0, 30, 40, 50, 60, 70, 90, 95],
#   "model_registry": {"40|1v1v1|Scenario_5": "PATH_TO_NEW_TRAINED_SCENARIO_FOLDER"},
#   "events": [{"name": "CASE_NAME", "files": ["VERIFIED_GRANULE.hdf"],
#       "altitude_range_km": [1.2, 2.3], "lon_lat_bounds": [25, 32, -30, -22],
#       "smoke_type_column": "Type", "smoke_type_values": ["BC_Source"],
#       "mixing_ratios": ["1v1v1"], "scenario_key": "Scenario_5"}]
# }
# This is a schema example, NOT a verified Elandsfontein selection or product QA.

# Map explicit semantic fields to the actual exported columns. Ambiguous aliases
# are rejected instead of selecting the first similar-looking column.
ALIASES = {
    "file": ("File", "Source_File"),
    "overpass": ("Overpass_ID",),
    "profile": ("Native_Profile_Index", "Profile_Index"),
    "native_bin": ("Native_Bin_Index", "Altitude_Index"),
    "alt": ("Alt", "Altitude_km"),
    "lat": ("Lat", "Latitude"), "lon": ("Lon", "Longitude"),
    "ext": ("Ext", "Extinction_Coefficient_532", "Extinction_532"),
    "bak": ("Bak", "Total_Backscatter_Coefficient_532", "Backscatter_Coefficient_532"),
    "cad": ("CAD", "CAD_Score"),
    "qc": ("Extinction_QC_Flag_532", "Extinction_QC_532", "QC_532"),
    "ext_unc": ("Extinction_Coefficient_Uncertainty_532", "Ext_Uncertainty_532"),
    "bak_unc": ("Backscatter_Coefficient_Uncertainty_532", "Total_Backscatter_Coefficient_Uncertainty_532", "Bak_Uncertainty_532"),
    "rh": ("RH_percent", "RH_fraction", "Relative_Humidity"),
}


def resolve_columns(data, overrides):
    mapping = {}
    for semantic, aliases in ALIASES.items():
        if semantic in overrides:
            column = overrides[semantic]
            if column not in data:
                raise ValueError(f"Missing configured column {column} ({semantic}).")
            mapping[semantic] = column
            continue
        matches = [c for c in aliases if c in data]
        if semantic == "overpass" and not matches:
            continue  # A granule File is the fallback overpass partition.
        if len(matches) != 1:
            raise ValueError(f"Need an explicit column mapping for {semantic}: found {matches}.")
        mapping[semantic] = matches[0]
    return mapping


def read_observations(path, config):
    data = pd.read_csv(path, encoding=config.get("encoding", "utf-8-sig"))
    data.columns = data.columns.str.strip()
    if data.columns.duplicated().any():
        raise ValueError("Duplicate CSV column names.")
    mapping = resolve_columns(data, config.get("columns", {}))
    # Units must describe the actual exported fields; not inferred from magnitude.
    units = config["units"]
    if (units["alt"] != "km" or units["ext"] != "km^-1"
            or units["bak"] != "km^-1 sr^-1"):
        raise ValueError("Export altitude/alpha/beta in km, km^-1 and km^-1 sr^-1.")
    if units["rh"] not in {"percent", "fraction"}:
        raise ValueError("Explicit RH unit must be percent or fraction.")
    if not config.get("native_profiles_complete", False):
        raise ValueError("Native-bin QC requires the complete exported native profiles.")
    if not config.get("product_version"):
        raise ValueError("Record the source CALIOP product version.")
    prepared = pd.DataFrame(index=data.index)
    prepared["source_csv_row"] = np.arange(len(data)) + 2
    for semantic, column in mapping.items():
        if semantic in {"file", "overpass"}:
            if data[column].isna().any() or data[column].astype(str).str.strip().eq("").any():
                raise ValueError(f"Missing {semantic} identifiers.")
            prepared[semantic] = data[column].astype(str)
        else:
            prepared[semantic] = pd.to_numeric(data[column], errors="coerce")
    if "overpass" not in prepared:
        prepared["overpass"] = prepared["file"]
    # Native indices are indispensable for neighbour exclusion and provenance.
    for col in ("profile", "native_bin"):
        values = prepared[col].to_numpy()
        if np.any(~np.isfinite(values) | (values < 0) | (values != np.floor(values))):
            raise ValueError(f"Invalid native {col} indices.")
        prepared[col] = values.astype(np.int64)
    if prepared.duplicated(["file", "profile", "native_bin"]).any():
        raise ValueError("Duplicate native observations; do not count duplicated rows as extra pairs.")
    if not np.isfinite(prepared["alt"]).all():
        raise ValueError("Native altitude needed for every input row.")
    prepared["rh"] *= 100.0 if units["rh"] == "fraction" else 1.0
    if "UTC_Time" in data:
        prepared["source_UTC_Time"] = data["UTC_Time"].astype(str)
    # Fields not mapped into the core table are retained separately as provenance.
    return prepared, data, mapping


def quality_screen(data, config):
    reasons = pd.DataFrame(index=data.index)
    reasons["bad_cad"] = ~data["cad"].between(*CAD_LIMITS, inclusive="both")
    reasons["bad_extinction_qc"] = ~data["qc"].isin(QC_ALLOWED)
    reasons["bad_optical_pair"] = ~(
        np.isfinite(data["ext"]) & (data["ext"] > 0) &
        np.isfinite(data["bak"]) & (data["bak"] > 0))
    reasons["bad_uncertainty_pair"] = ~(
        np.isfinite(data["ext_unc"]) & (data["ext_unc"] >= 0) &
        np.isfinite(data["bak_unc"]) & (data["bak_unc"] >= 0))
    # RH failure is separate from optical QC; same surviving rows supply BOTH
    # layer optics and layer RH so model routing and averages stay paired.
    reasons["bad_rh"] = ~np.isfinite(data["rh"]) | ~data["rh"].between(0, 100)
    reasons["bad_coordinates"] = ~(
        np.isfinite(data["lat"]) & data["lat"].between(-90, 90) &
        np.isfinite(data["lon"]) & data["lon"].between(-180, 180))
    # Product metadata, not an invented universal sentinel list.
    invalid = config["invalid_values"]
    for col in ("ext", "bak", "ext_unc", "bak_unc"):
        if col not in invalid:
            raise ValueError(f"Declare product-defined invalid values for {col}.")
        reasons[f"product_invalid_{col}"] = data[col].isin(invalid[col])
    sentinel = float(config["extinction_uncertainty_flag"])
    # Compare in the actual declared storage type; no broad 'near' threshold.
    dtype = np.dtype(config["uncertainty_storage_dtype"])
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("Declare uncertainty storage dtype float32 or float64.")
    flagged = data["ext_unc"].to_numpy(dtype=dtype) == dtype.type(sentinel)
    reasons["extinction_uncertainty_flag"] = flagged
    underneath = pd.Series(False, index=data.index)
    expected_count = int(config["native_bins_per_profile"])
    if expected_count <= 0:
        raise ValueError("native_bins_per_profile must be positive.")
    for _, profile in data.groupby(["file", "profile"], sort=False):
        bins = np.sort(profile["native_bin"].to_numpy())
        if len(bins) != expected_count or not np.array_equal(bins, np.arange(expected_count)):
            raise ValueError("Incomplete native profile; cannot verify uncertainty-neighbour exclusions.")
        profile = profile.sort_values("alt")
        if np.any(np.diff(profile["alt"].to_numpy()) <= 0):
            raise ValueError("Native profile altitude must be strictly monotonic.")
        # Ascending altitude: the row BEFORE a flagged row is directly beneath it.
        flags = reasons.loc[profile.index, "extinction_uncertainty_flag"]
        underneath.loc[profile.index] = flags.shift(-1, fill_value=False).to_numpy()
    reasons["immediately_under_flagged_bin"] = underneath
    reasons["rejected"] = reasons.any(axis=1)
    return ~reasons["rejected"], reasons


def choose_rh(mean_rh, levels, maximum_distance):
    if not np.isfinite(mean_rh) or not 0 <= mean_rh <= 100:
        raise ValueError("Invalid layer RH.")
    if not np.isfinite(maximum_distance) or maximum_distance < 0:
        raise ValueError("Maximum RH distance must be finite and nonnegative.")
    levels = sorted(set(float(x) for x in levels))
    if not levels or not all(np.isfinite(x) and 0 <= x <= 100 for x in levels):
        raise ValueError("Invalid RH model levels.")
    # Explicit midpoint rule: nearest RH, ties go to the lower RH.
    chosen = min(levels, key=lambda rh: (abs(rh-mean_rh), rh))
    if abs(chosen-mean_rh) > maximum_distance:
        raise ValueError("Layer RH too far from any configured RH model.")
    return chosen


def summarize_candidate_grids(models, metadata, library, alpha, beta, rh, count, primary):
    """Diagnostics only; do not select a grid by its fitted size parameters."""
    records = []
    by_id = {template["group_id"]: template for template in library}
    for candidate in primary["top_candidates"][:3]:
        gid = candidate["group_id"]
        record = {"template_id": gid, "distance": candidate["distance"]}
        try:
            radius = np.asarray(by_id[gid]["radius_um"], dtype=float)
            _, diagnostics = predict_layer_psd(models, metadata, library,
                alpha, beta, rh, count, radius_um=radius)
            for key in ("fit_status", "rg_um", "sigma_g", "reff_raw_finite_range_um",
                        "reff_fitted_full_lognormal_um", "reason"):
                if key in diagnostics:
                    record[key] = diagnostics[key]
            record.update({"radius_min_um": float(radius.min()),
                           "radius_max_um": float(radius.max()), "node_count": len(radius)})
        except ValueError as error:
            record.update({"fit_status": "failed", "reason": str(error)})
        records.append(record)
    return records


def plot_layer(curve, diagnostics, lower, upper, output):
    import matplotlib.pyplot as plt
    r = curve["radius_um"].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(r, curve["predicted_dN_dr_cm3_um"], s=20, label="Predicted n(r) at preset nodes")
    if diagnostics.get("fit_status") == "success":
        grid = np.geomspace(r.min(), r.max(), 200)
        N = diagnostics["N0_fitted_full_lognormal_cm3"]
        rg, sigma = diagnostics["rg_um"], diagnostics["sigma_g"]
        values = N/(grid*np.sqrt(2*np.pi)*np.log(sigma))*np.exp(
            -0.5*(np.log(grid/rg)/np.log(sigma))**2)
        ax.plot(grid, values, color="crimson", label="Separate lognormal fit")
    ax.set(xlabel=r"Preset particle radius r ($\mu$m)",
           ylabel=r"dN/dr (cm$^{-3}$ $\mu$m$^{-1}$)",
           title=f"Layer [{lower:.1f}, {upper:.1f}) km")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def run_case(source, source_original, valid_mask, event, registry, config, output_root):
    name = event["name"]
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("Event name must be a single safe directory name.")
    # Explicit file/region selection comes from the reviewed observation case.
    allowed_files = event["files"]
    if not allowed_files:
        raise ValueError("Declare granule files for each case; do not mix all dates.")
    lower, upper = map(float, event["altitude_range_km"])
    west, east, south, north = map(float, event["lon_lat_bounds"])
    if not (lower < upper and west < east and south < north):
        raise ValueError("Invalid case altitude/spatial bounds.")
    selected = (source["file"].isin(allowed_files) & source["alt"].between(lower, upper, inclusive="left")
                & source["lon"].between(west, east) & source["lat"].between(south, north))
    type_column = event["smoke_type_column"]
    if type_column not in source_original or not event["smoke_type_values"]:
        raise ValueError("Explicit smoke classification field/values are required.")
    selected &= source_original[type_column].isin(event["smoke_type_values"])
    case = source.loc[selected].copy()
    if case.empty:
        raise ValueError(f"No source observations in case {name}.")
    # Bin lower edge, zero-km origin; half-open [lower, upper). Round only at
    # 1e-10 bin-index precision to prevent floating-point boundary mislabelling.
    case["bin_index"] = np.floor(np.round(case["alt"]/BIN_WIDTH_KM, 10)).astype(int)
    rows = []
    cache = {}
    for (overpass, bin_index), original_group in case.groupby(["overpass", "bin_index"], sort=True):
        group = original_group.loc[valid_mask.loc[original_group.index]]
        lo = float(bin_index*BIN_WIDTH_KM)
        base = {"event": name, "overpass": overpass, "bin_lower_km": lo,
                "bin_upper_km": lo+BIN_WIDTH_KM, "source_count": len(original_group),
                "n_valid_pairs": len(group), "input_stage": "optical_mean_before_retrieval"}
        # Keep every populated source bin, including insufficient/failed bins.
        if len(group) < MIN_VALID_PAIRS:
            rows.append({**base, "status": "insufficient_valid_optical_pairs"})
            continue
        alpha, beta, mean_rh = (float(group[col].mean()) for col in ("ext", "bak", "rh"))
        means = {"mean_extinction_532": alpha, "mean_backscatter_532": beta,
                 "mean_RH_percent": mean_rh, "RH_SD_percent": float(group["rh"].std()),
                 "extinction_sample_SD": float(group["ext"].std()),
                 "backscatter_sample_SD": float(group["bak"].std()),
                 "alt_min_km": float(group["alt"].min()), "alt_max_km": float(group["alt"].max()),
                 "uncertainty_note": "Sample SD is not retrieval uncertainty or SD/sqrt(n)."}
        partition = hashlib.sha256(str(overpass).encode()).hexdigest()[:16]
        bin_folder = output_root/name/partition/f"bin_{bin_index}"
        bin_folder.mkdir(parents=True)
        provenance = source_original.loc[group.index].copy()
        provenance.insert(0, "source_csv_row", group["source_csv_row"])
        provenance.to_csv(bin_folder/"Input_Provenance.csv", index=False)
        for ratio in event["mixing_ratios"]:
            record = {**base, **means, "mixing_ratio": ratio}
            try:
                rh = choose_rh(mean_rh, config.get("rh_levels", DEFAULT_RH_LEVELS),
                               float(config["maximum_RH_distance_percent"]))
                record["RH_model_percent"] = rh
                # Registry is explicit: no glob-first match and no literature-driven scenario choice.
                key = f"{rh:g}|{ratio}|{event['scenario_key']}"
                if key not in registry:
                    raise ValueError(f"Missing registered new model {key}.")
                folder = Path(registry[key])
                if not folder.is_absolute():
                    folder = PROJECT_ROOT/folder
                if key not in cache:
                    cache[key] = load_reference_model(folder)
                models, metadata, library = cache[key]
                if metadata["mixing_ratio"] != ratio or metadata["RH_percent"] != rh:
                    raise ValueError("Registry disagrees with actual model RH/mixing ratio.")
                record["model_directory"] = str(folder)
                curve, diagnostics = predict_layer_psd(models, metadata, library,
                    alpha, beta, rh, int(len(group)))
                candidate_diagnostics = summarize_candidate_grids(models, metadata, library,
                    alpha, beta, rh, int(len(group)), diagnostics)
                record.update({k: v for k, v in diagnostics.items() if k != "top_candidates"})
                record["status"] = "success" if diagnostics["fit_status"] == "success" else "PSD_predicted_fit_failed"
                curve.to_csv(bin_folder/f"PSD_{ratio}.csv", index=False)
                (bin_folder/f"Grid_Diagnostics_{ratio}.json").write_text(json.dumps({
                    "primary": diagnostics, "candidate_grid_sensitivity": candidate_diagnostics,
                    "selection_rule": "Nearest train-only log-optics template; radius nodes only.",
                    "candidate_rule": "Top candidates kept for diagnosis, never chosen by fitted size."},
                    indent=2, ensure_ascii=False), encoding="utf-8")
                plot_layer(curve, diagnostics, lo, lo+BIN_WIDTH_KM, bin_folder/f"PSD_{ratio}.png")
            except (ValueError, FileNotFoundError, KeyError) as error:
                record.update({"status": "failed", "reason": str(error)})
            rows.append(record)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=OBSERVATION_CSV, help="Verified full native QC/RH CSV.")
    parser.add_argument("--config", default=str(Path(OBSERVATION_CSV).parent/"Input_Field_Config.json"),
                        help="JSON with product units/flags, cases and explicit model registry.")
    parser.add_argument("--run", action="store_true", help="Explicitly opt into inversion.")
    args = parser.parse_args()
    if not args.run:
        parser.error("Inversion disabled by default; use --run only after new models are trained.")
    if not args.input or not args.config:
        parser.error("Supply the verified full-field CSV and configuration JSON.")
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = DATA_ROOT/input_path
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    source, original, mapping = read_observations(input_path, config)
    valid, reasons = quality_screen(source, config)
    if not config["events"] or not config["model_registry"]:
        raise ValueError("Configure explicit observation cases and newly trained model directories.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = PROJECT_ROOT/"CALIPSO_WholePSD_Reference_Output"/stamp
    output.mkdir(parents=True, exist_ok=False)
    audit = source[["source_csv_row", "file", "profile", "native_bin"]].join(reasons)
    audit.to_csv(output/"Quality_Mask_All_Source_Rows.csv", index=False)
    all_rows = []
    for event in config["events"]:
        all_rows.extend(run_case(source, original, valid, event, config["model_registry"], config, output))
    pd.DataFrame(all_rows).to_csv(output/"Layer_Summary.csv", index=False)
    metadata = {"pipeline": "whole_psd_known_radius_v1", "source_csv": str(input_path.resolve()),
        "source_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "source_count": len(source), "valid_QC_RH_pair_count": int(valid.sum()),
        "rejection_reason_counts_overlap": {c: int(reasons[c].sum()) for c in reasons},
        "field_mapping": mapping, "configuration": config,
        "binning": "0.1 km half-open bins; zero origin; bin-index rounding 1e-10",
        "pair_count_is_not_independent_profile_count": True,
        "averaging": "paired arithmetic mean by overpass and altitude bin",
        "radius_source": "training-template nodes; conditional and non-unique",
        "no_fixed_50percent_physics_blend": True,
        "input_uncertainty_propagation": "Not implemented; raw uncertainty fields preserved.",
        "scientific_validation": "Reference implementation; new training and independent validation required."}
    (output/"Run_Metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
