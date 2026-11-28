"""UI adapter: one averaged optical pair -> one complete paired (r,n) set.

Radius and density are joint outputs; no radius query or template lookup.
RH routes to an independent model. New training is required; no work on import.
"""


from pathlib import Path
import json
import hashlib

import numpy as np

from Batch_Training_Manager import SCHEMA_VERSION, load_reference_model, predict_layer_psd
from plot_calipso_inversion_Lidar_layer import (
    read_observations, quality_screen, choose_rh,
    BIN_WIDTH_KM, MIN_VALID_PAIRS, DEFAULT_RH_LEVELS, PROJECT_ROOT,
)


def load_observation_context(csv_path, config_path):
    """QC complete native profiles before any case/altitude subsetting."""
    csv_path, config_path = Path(csv_path).resolve(), Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    source, original, columns = read_observations(csv_path, config)
    valid, reasons = quality_screen(source, config)
    digest = hashlib.sha256()
    with csv_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return {"source": source, "original": original, "valid": valid,
            "reasons": reasons, "columns": columns, "config": config,
            "csv_path": str(csv_path), "csv_sha256": digest.hexdigest(),
            "config_path": str(config_path)}


def case_observations(context, event):
    """An explicitly reviewed case; no automatic all-region/all-date fallback."""
    source, original = context["source"], context["original"]
    if not event.get("files"):
        raise ValueError("案例未指定原始文件，不能默认合并所有日期。")
    lower, upper = map(float, event["altitude_range_km"])
    west, east, south, north = map(float, event["lon_lat_bounds"])
    if not (np.isfinite([lower,upper,west,east,south,north]).all() and lower < upper
            and -180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("案例高度或经纬度范围无效。")
    type_col = event["smoke_type_column"]
    if type_col not in original or not event.get("smoke_type_values"):
        raise ValueError("案例需要指定实际烟雾分类字段及接受值。")
    selected = (source["file"].isin(event["files"])
                & source["alt"].between(lower, upper, inclusive="left")
                & source["lon"].between(west,east) & source["lat"].between(south,north)
                & original[type_col].isin(event["smoke_type_values"]))
    case = source.loc[selected].copy()
    if case.empty:
        raise ValueError("该案例范围内没有输入观测，请核对日期、范围和分类值。")
    case["bin_index"] = np.floor(np.round(case["alt"]/BIN_WIDTH_KM, 10)).astype(int)
    return case


def layer_average(context, case, overpass, bin_index):
    selected = case.loc[(case["overpass"] == str(overpass)) & (case["bin_index"] == int(bin_index))]
    group = selected.loc[context["valid"].loc[selected.index]]
    if len(group) < MIN_VALID_PAIRS:
        raise ValueError(f"该层仅有{len(group)}条有效成对观测，需要至少{MIN_VALID_PAIRS}条。")
    means = {"alpha_532": float(group["ext"].mean()),
             "beta_532": float(group["bak"].mean()),
             "RH_mean_percent": float(group["rh"].mean()),
             "n_valid_pairs": int(len(group)), "n_source_rows": int(len(selected)),
             "bin_lower_km": float(bin_index*BIN_WIDTH_KM),
             "bin_upper_km": float((bin_index+1)*BIN_WIDTH_KM),
             "overpass": str(overpass),
             "RH_sample_SD_percent": float(group["rh"].std()),
             "alpha_sample_SD": float(group["ext"].std()),
             "beta_sample_SD": float(group["bak"].std()),
             "alt_min_km": float(group["alt"].min()), "alt_max_km": float(group["alt"].max())}
    config = context["config"]
    means["RH_model_percent"] = choose_rh(means["RH_mean_percent"],
        config.get("rh_levels", DEFAULT_RH_LEVELS), float(config["maximum_RH_distance_percent"]))
    provenance = context["original"].loc[group.index].copy()
    if "source_csv_row" in provenance:
        raise ValueError("输入保留列source_csv_row与导出字段冲突。")
    provenance.insert(0, "source_csv_row", group["source_csv_row"])
    audit = selected[["source_csv_row", "file", "profile", "native_bin"]].join(context["reasons"].loc[selected.index])
    return means, provenance, audit


def inspect_model_folder(path):
    """Read metadata only; TensorFlow/models are not loaded while browsing."""
    folder = Path(path).resolve()
    if folder.name == "Models":
        folder = folder.parent
    metadata = json.loads((folder/"Model_Metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("该目录不是新结构模型，旧双输出模型不能直接使用。")
    nodes = metadata.get("node_count")
    if (not isinstance(nodes, int) or isinstance(nodes, bool) or nodes < 4
            or metadata.get("output_layout") != "log10_r_then_log10_n"):
        raise ValueError("模型缺少有效的完整(r,n)输出结构。")
    rh = float(metadata["RH_percent"])
    ratio = str(metadata["mixing_ratio"])
    scenario = metadata.get("Scenario_ID")
    if scenario is None or not float(scenario).is_integer():
        raise ValueError("模型元数据缺少有效Scenario_ID。")
    if not np.isfinite(rh) or not 0 <= rh <= 100:
        raise ValueError("模型RH无效。")
    required = [folder/"Models"/"nn_model.keras"]
    required += [folder/"Models"/f for f in ("rf.joblib","gb.joblib","meta.joblib","x_scaler.joblib","y_scaler.joblib")]
    if not all(p.is_file() for p in required):
        raise ValueError("模型文件不完整。")
    return {"path": str(folder), "RH_percent": rh, "mixing_ratio": ratio,
            "scenario_key": f"Scenario_{int(scenario)}", "metadata": metadata}


def discover_model_catalog(root=None, registry=None):
    """Use registry if supplied; otherwise inspect a selected new training run.

    Caller must choose an exact run if multiple model versions share a key.
    No newest/first glob match is silently used.
    """
    entries, errors = [], []
    candidates = []
    if registry:
        for key, value in registry.items():
            path = Path(value)
            if not path.is_absolute():
                path = PROJECT_ROOT/path
            candidates.append((key, path))
    elif root:
        root = Path(root).resolve()
        if root.name == "Models": root = root.parent
        paths = [root/"Model_Metadata.json"] if (root/"Model_Metadata.json").is_file() else sorted(root.rglob("Model_Metadata.json"))
        candidates = [(None, path.parent) for path in paths]
    for expected, path in candidates:
        try:
            item = inspect_model_folder(path)
            key = f"{item['RH_percent']:g}|{item['mixing_ratio']}|{item['scenario_key']}"
            if expected is not None and expected != key:
                raise ValueError(f"注册键{expected}与实际模型{key}不一致。")
            item["key"] = key
            if not any(x["key"] == key and x["path"] == item["path"] for x in entries):
                entries.append(item)
        except (ValueError, KeyError, OSError) as error:
            errors.append(f"{path}: {error}")
    return entries, errors


def resolve_layer_model(catalog, rh, ratio, scenario):
    matches = [item for item in catalog if item["RH_percent"] == float(rh)
               and item["mixing_ratio"] == ratio and item["scenario_key"] == scenario]
    if not matches:
        raise ValueError(f"缺少RH={rh:g}%、{ratio}、{scenario}的新模型。不会自动改用其他湿度或旧模型。")
    if len(matches) != 1:
        raise ValueError("同一RH/比例/情景发现多个模型版本，请选择具体训练运行目录。")
    return matches[0]


class LidarPredictor:
    """One averaged-pair -> all paired predicted radius/density coordinates."""
    def __init__(self, model_dir):
        self.model_dir = str(model_dir)
        self.load_success = False
        self.error = None
        self.models = self.metadata = None
        try:
            entry = inspect_model_folder(model_dir)
            self.model_dir = entry["path"]
            self.models, self.metadata = load_reference_model(self.model_dir)
            self.load_success = True
        except Exception as error:
            self.error = str(error)

    def predict(self, mean_extinction, mean_backscatter, *, rh_model_percent, valid_pair_count):
        """Return (PSD DataFrame, diagnostics); never a legacy (Rp,nr) tuple."""
        if not self.load_success:
            raise ValueError(f"模型加载失败：{self.error}")
        curve, diagnostics = predict_layer_psd(self.models, self.metadata,
            mean_extinction, mean_backscatter, rh_model_percent, valid_pair_count)
        diagnostics["model_directory"] = self.model_dir
        return curve, diagnostics

    predict_layer = predict


def invert_selected_layer(context, event, overpass, bin_index, ratio, scenario, catalog):
    case = case_observations(context, event)
    means, provenance, audit = layer_average(context, case, overpass, bin_index)
    entry = resolve_layer_model(catalog, means["RH_model_percent"], ratio, scenario)
    predictor = LidarPredictor(entry["path"])
    curve, diagnostics = predictor.predict_layer(means["alpha_532"], means["beta_532"],
        rh_model_percent=means["RH_model_percent"], valid_pair_count=means["n_valid_pairs"])
    diagnostics.update({"layer": means, "event": event, "mixing_ratio": ratio,
        "scenario_key": scenario, "source_csv": context["csv_path"],
        "source_sha256": context["csv_sha256"], "field_mapping": context["columns"],
        "input_configuration": context["config"],
        "input_uncertainty_propagation": "Not implemented; sample SD is not propagated uncertainty.",
        "radius_note": "Radius and density jointly predicted as one set; fitted parameters are postprocessing.",
        "raw_prediction_modified_by_fit": False})
    return {"curve": curve, "diagnostics": diagnostics, "provenance": provenance,
            "quality_audit": audit}
