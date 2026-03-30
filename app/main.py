from __future__ import annotations

import json
import os
import tempfile
import uuid
from io import BytesIO
from pathlib import Path
from time import time

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.templating import Jinja2Templates

from optimizer.models import OptimizationConfig
from optimizer.pipeline import OptimizationResult, run_optimization

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

SINGLE_REQUIRED_SHEETS = ("Location_file", "Distance_Matrix", "Time_Matrix")
# Logical sheet names (lowercase) never used as a per-source location tab in multi-depot mode.
MULTI_RESERVED_LOWER = frozenset(
    {"distance_matrix", "time_matrix", "configuration", "location_file"},
)
MULTI_MAX_SOURCES = 40

# Configuration worksheet: Excel column (any case) -> OptimizationConfig field
_EXCEL_CFG_COLUMN_FIELDS: list[tuple[str, str, type]] = [
    ("MaxHops", "max_hops", int),
    ("TravelTimeThreshold", "travel_time_threshold", float),
    ("ServiceTimeMinutes", "service_time_minutes", int),
    ("Cost40ft", "cost_40ft", float),
    ("Cost32ft", "cost_32ft", float),
    ("Cost24ft", "cost_24ft", float),
    ("Cost22ft", "cost_22ft", float),
    ("Cost20ft", "cost_20ft", float),
    ("Cost17ft", "cost_17ft", float),
    ("Cost14ft", "cost_14ft", float),
    ("Cost10ft", "cost_10ft", float),
    ("Cost8ft", "cost_8ft", float),
    ("Cost7ft", "cost_7ft", float),
]
SESSION_TTL_SEC = 3600
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

_sessions: dict[str, dict] = {}


def _sheet_canon_map(sheet_names: list[str]) -> dict[str, str]:
    return {str(s).strip().lower(): str(s).strip() for s in sheet_names}


def _sheet_resolve(canon: dict[str, str], logical_name: str) -> str | None:
    return canon.get(str(logical_name).strip().lower())


def _is_reserved_sheet(sheet_name: str) -> bool:
    return str(sheet_name).strip().lower() in MULTI_RESERVED_LOWER


def _resolve_source_tab_name(requested: str, canon: dict[str, str], sheet_names: list[str]) -> str:
    req = str(requested).strip()
    if req in sheet_names:
        return req
    hit = canon.get(req.lower())
    if hit:
        return hit
    return req


def _parse_configuration_row_overrides(config_df: pd.DataFrame) -> dict[str, dict]:
    """Map Configuration sheet Source -> partial OptimizationConfig dict."""
    if config_df is None or config_df.empty:
        return {}
    df = config_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    col_lower = {c.lower(): c for c in df.columns}
    source_col = col_lower.get("source")
    if not source_col:
        return {}
    header_lc = {c.lower(): c for c in df.columns}
    out: dict[str, dict] = {}
    for _, row in df.iterrows():
        raw_src = row.get(source_col)
        if raw_src is None or (isinstance(raw_src, float) and pd.isna(raw_src)):
            continue
        src_key = str(raw_src).strip()
        if not src_key:
            continue
        updates: dict = {}
        for excel_name, field_name, typ in _EXCEL_CFG_COLUMN_FIELDS:
            col = header_lc.get(excel_name.lower())
            if not col:
                continue
            val = row.get(col)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                continue
            try:
                if typ is int:
                    updates[field_name] = int(round(float(val)))
                else:
                    updates[field_name] = float(val)
            except (TypeError, ValueError):
                continue
        if updates:
            out[src_key] = updates
    return out


def _merge_opt_config(
    base: OptimizationConfig,
    overrides: dict | None,
) -> OptimizationConfig:
    static = OptimizationConfig()
    data = {**base.model_dump()}
    if overrides:
        data.update(overrides)
    data["max_allowed_combinations"] = static.max_allowed_combinations
    data["recursion_limit"] = static.recursion_limit
    return OptimizationConfig.model_validate(data)


def _cleanup_sessions() -> None:
    now = time()
    dead = [sid for sid, meta in _sessions.items() if now - meta["created"] > SESSION_TTL_SEC]
    for sid in dead:
        p = _sessions.pop(sid, None)
        if p and Path(p["path"]).exists():
            try:
                Path(p["path"]).unlink()
            except OSError:
                pass


def _read_single_depot_workbook(content: bytes) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bio = BytesIO(content)
    try:
        xl = pd.ExcelFile(bio, engine="openpyxl")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read Excel workbook: {e}") from e
    canon = _sheet_canon_map([str(s) for s in xl.sheet_names])
    loc_sn = _sheet_resolve(canon, "Location_file")
    dist_sn = _sheet_resolve(canon, "Distance_Matrix")
    tim_sn = _sheet_resolve(canon, "Time_Matrix")
    if not loc_sn or not dist_sn or not tim_sn:
        raise HTTPException(
            status_code=400,
            detail="Single depot: missing sheet(s). Required: Location_file, Distance_Matrix, Time_Matrix.",
        )
    try:
        loc = _normalize_location_sheet(pd.read_excel(xl, sheet_name=loc_sn).dropna(how="all"))
        dist = pd.read_excel(xl, sheet_name=dist_sn).dropna(how="all")
        tim = pd.read_excel(xl, sheet_name=tim_sn).dropna(how="all")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed reading location/distance/time sheets: {e}") from e
    return loc, dist, tim


def _parse_configuration_source_names(config_df: pd.DataFrame, all_sheets: list[str]) -> list[str]:
    """Names of worksheets to treat as per-source Location files (same schema as Location_file)."""
    if config_df is None or config_df.empty:
        return [s for s in all_sheets if not _is_reserved_sheet(s)]

    df = config_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    for key in ("source", "source_sheet", "depot", "location_sheet", "sheet"):
        col = lower.get(key)
        if col:
            names: list[str] = []
            for v in df[col].dropna():
                s = str(v).strip()
                if s and s not in names:
                    names.append(s)
            if names:
                return names
    first = df.columns[0]
    names = []
    for v in df[first].dropna():
        s = str(v).strip()
        if s and s not in names:
            names.append(s)
    if names:
        return names
    return [s for s in all_sheets if not _is_reserved_sheet(s)]


def _excel_sheet_name(name: str, used: set[str]) -> str:
    invalid = r"[]:*?/\ "
    raw = "".join("_" if c in invalid or ord(c) < 32 else c for c in str(name).strip())[:31]
    base = raw or "Source"
    sn = base
    n = 1
    while sn in used:
        suffix = f"_{n}"
        sn = (base[: 31 - len(suffix)] + suffix)[:31]
        n += 1
    used.add(sn)
    return sn


def _read_multi_depot_workbook(
    content: bytes,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    bio = BytesIO(content)
    try:
        xl = pd.ExcelFile(bio, engine="openpyxl")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read Excel workbook: {e}") from e

    sheet_names = [str(s).strip() for s in xl.sheet_names]
    canon = _sheet_canon_map(sheet_names)

    conf_sn = _sheet_resolve(canon, "configuration")
    dist_sn = _sheet_resolve(canon, "Distance_Matrix")
    tim_sn = _sheet_resolve(canon, "Time_Matrix")
    missing = [n for n, sn in (("configuration", conf_sn), ("Distance_Matrix", dist_sn), ("Time_Matrix", tim_sn)) if not sn]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                "Multi-depot workbook missing sheet(s): "
                f"{', '.join(missing)}. Required: configuration (any case), Distance_Matrix, Time_Matrix "
                "plus one worksheet per source (see configuration)."
            ),
        )

    config_df = pd.read_excel(xl, sheet_name=conf_sn, engine="openpyxl")
    dist_df = pd.read_excel(xl, sheet_name=dist_sn, engine="openpyxl").dropna(how="all")
    time_df = pd.read_excel(xl, sheet_name=tim_sn, engine="openpyxl").dropna(how="all")

    per_source_overrides = _parse_configuration_row_overrides(config_df)
    source_names = _parse_configuration_source_names(config_df, sheet_names)
    if not source_names:
        raise HTTPException(
            status_code=400,
            detail="Multi-depot: list source sheet names in the configuration worksheet "
            "(e.g. a column named Source), or leave configuration body empty to use all non-reserved sheets.",
        )
    if len(source_names) > MULTI_MAX_SOURCES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many sources ({len(source_names)}). Maximum is {MULTI_MAX_SOURCES}.",
        )

    locations_by_source: dict[str, pd.DataFrame] = {}
    for name in source_names:
        tab = _resolve_source_tab_name(name, canon, sheet_names)
        if tab not in sheet_names:
            raise HTTPException(
                status_code=400,
                detail=f"Source sheet not found: {name!r} (resolved tab {tab!r}).",
            )
        if _is_reserved_sheet(tab):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid source sheet name (reserved): {name!r}.",
            )
        raw = pd.read_excel(xl, sheet_name=tab, engine="openpyxl").dropna(how="all")
        locations_by_source[name] = _normalize_location_sheet(raw)

    return locations_by_source, dist_df, time_df, config_df, per_source_overrides


def _read_input_workbook_auto(content: bytes) -> tuple[str, object]:
    """Return ('single', (loc, dist, tim)) or ('multi', (locations_dict, dist, tim, config_df))."""
    bio = BytesIO(content)
    try:
        xl = pd.ExcelFile(bio, engine="openpyxl")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read Excel workbook: {e}") from e
    names = [str(s).strip() for s in xl.sheet_names]
    canon = _sheet_canon_map(names)
    if _sheet_resolve(canon, "Location_file"):
        return "single", _read_single_depot_workbook(content)
    if _sheet_resolve(canon, "configuration"):
        return "multi", _read_multi_depot_workbook(content)
    raise HTTPException(
        status_code=400,
        detail="Workbook must include either sheet Location_file (single depot) or "
        "sheet configuration (multi depot) plus Distance_Matrix and Time_Matrix.",
    )


def _normalize_location_sheet(df: pd.DataFrame) -> pd.DataFrame:
    """Strip headers and map common aliases so latitude/longitude/location_name are found."""
    if df.empty:
        return df
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    lower_to_col = {c.lower(): c for c in out.columns}
    aliases: list[tuple[str, tuple[str, ...]]] = [
        (
            "location_name",
            ("location_name", "location", "location name", "facility", "hub", "name"),
        ),
        ("latitude", ("latitude", "lat")),
        ("longitude", ("longitude", "long", "lng", "lon")),
    ]
    rename: dict[str, str] = {}
    for standard, candidates in aliases:
        if standard in out.columns:
            continue
        for cand in candidates:
            col = lower_to_col.get(cand.lower())
            if col is not None:
                rename[col] = standard
                break
    if rename:
        out = out.rename(columns=rename)
    return out


def _df_to_json_records(df: pd.DataFrame) -> list:
    if df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _build_workbook_bytes(
    location_df: pd.DataFrame,
    distance_df: pd.DataFrame,
    time_df: pd.DataFrame,
    clustering: pd.DataFrame,
    filtered: pd.DataFrame,
    final_assignment: pd.DataFrame,
    expanded: pd.DataFrame,
) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        location_df.to_excel(w, sheet_name="Location_file", index=False)
        distance_df.to_excel(w, sheet_name="Distance_Matrix", index=False)
        time_df.to_excel(w, sheet_name="Time_Matrix", index=False)
        clustering.to_excel(w, sheet_name="Clustering_Output", index=False)
        filtered.to_excel(w, sheet_name="Filtered_Routes", index=False)
        final_assignment.to_excel(w, sheet_name="Final_Assignment", index=False)
        expanded.to_excel(w, sheet_name="Expanded_Schedule", index=False)
    buf.seek(0)
    return buf.getvalue()


def _add_source_column(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    out.insert(0, "Source", source)
    return out


def _run_multi_depot_job(
    locations_by_source: dict[str, pd.DataFrame],
    distance_df: pd.DataFrame,
    time_df: pd.DataFrame,
    config: OptimizationConfig,
    per_source_overrides: dict[str, dict] | None = None,
) -> OptimizationResult:
    combined_logs: list[str] = []
    parts_c: list[pd.DataFrame] = []
    parts_f: list[pd.DataFrame] = []
    parts_fa: list[pd.DataFrame] = []
    parts_e: list[pd.DataFrame] = []
    errors: list[str] = []
    any_success = False

    for source in locations_by_source:
        loc_df = locations_by_source[source]
        combined_logs.append(f"========== Source: {source} ==========")
        ov = per_source_overrides.get(source) if per_source_overrides else None
        if ov:
            combined_logs.append(
                "Applied optimisation overrides from Configuration worksheet for this source."
            )
        cfg = _merge_opt_config(config, ov)
        try:
            res = run_optimization(loc_df, distance_df, time_df, cfg)
        except ValueError as e:
            errors.append(f"{source}: {e}")
            combined_logs.append(f"ERROR: {e}")
            continue
        combined_logs.extend(res.logs)
        if res.success:
            any_success = True
        elif res.error_message:
            errors.append(f"{source}: {res.error_message}")
        if not res.clustering_output.empty:
            parts_c.append(_add_source_column(res.clustering_output, source))
        if not res.filtered_routes.empty:
            parts_f.append(_add_source_column(res.filtered_routes, source))
        if not res.final_assignment.empty:
            parts_fa.append(_add_source_column(res.final_assignment, source))
        if not res.expanded_schedule.empty:
            parts_e.append(_add_source_column(res.expanded_schedule, source))

    def _concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    err_text = "; ".join(errors) if errors else None
    if not any_success:
        msg = err_text or "All sources failed."
        return OptimizationResult(
            clustering_output=_concat(parts_c),
            filtered_routes=_concat(parts_f),
            final_assignment=_concat(parts_fa),
            expanded_schedule=_concat(parts_e),
            logs=combined_logs,
            success=False,
            error_message=msg,
        )
    return OptimizationResult(
        clustering_output=_concat(parts_c),
        filtered_routes=_concat(parts_f),
        final_assignment=_concat(parts_fa),
        expanded_schedule=_concat(parts_e),
        logs=combined_logs,
        success=len(errors) == 0,
        error_message=("Completed with errors: " + err_text) if err_text else None,
    )


def _build_workbook_bytes_multi(
    locations_by_source: dict[str, pd.DataFrame],
    config_df: pd.DataFrame,
    distance_df: pd.DataFrame,
    time_df: pd.DataFrame,
    clustering: pd.DataFrame,
    filtered: pd.DataFrame,
    final_assignment: pd.DataFrame,
    expanded: pd.DataFrame,
) -> bytes:
    buf = BytesIO()
    used_names: set[str] = set()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        config_df.to_excel(w, sheet_name="configuration", index=False)
        for name, df in locations_by_source.items():
            sn = _excel_sheet_name(name, used_names)
            df.to_excel(w, sheet_name=sn, index=False)
        distance_df.to_excel(w, sheet_name="Distance_Matrix", index=False)
        time_df.to_excel(w, sheet_name="Time_Matrix", index=False)
        clustering.to_excel(w, sheet_name="Clustering_Output", index=False)
        filtered.to_excel(w, sheet_name="Filtered_Routes", index=False)
        final_assignment.to_excel(w, sheet_name="Final_Assignment", index=False)
        expanded.to_excel(w, sheet_name="Expanded_Schedule", index=False)
    buf.seek(0)
    return buf.getvalue()


def _run_job(
    location_df: pd.DataFrame,
    distance_df: pd.DataFrame,
    time_df: pd.DataFrame,
    config: OptimizationConfig,
):
    return run_optimization(location_df, distance_df, time_df, config)


app = FastAPI(title="MH-DH Optimizer", version="1.0.0")

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

static_dir = BASE_DIR / "static"
if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


def _local_sample_enabled() -> bool:
    return os.environ.get("MH_DH_ENABLE_LOCAL_SAMPLE", "").strip().lower() in ("1", "true", "yes")


def _local_sample_path_resolved() -> Path:
    custom = os.environ.get("MH_DH_SAMPLE_XLSX", "").strip()
    if custom:
        return Path(custom).expanduser().resolve()
    return (PROJECT_ROOT / "MDVRP - Test.xlsx").resolve()


def _path_is_under_project(path: Path) -> bool:
    root = PROJECT_ROOT.resolve()
    try:
        path.resolve().relative_to(root)
        return True
    except ValueError:
        return False


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {})


@app.get("/api/dev/local-sample-meta")
async def api_local_sample_meta():
    """Expose whether the local MDVRP sample shortcut is available (for UI)."""
    if not _local_sample_enabled():
        return JSONResponse({"enabled": False})
    p = _local_sample_path_resolved()
    if not _path_is_under_project(p) or not p.is_file():
        return JSONResponse({"enabled": False})
    return JSONResponse({"enabled": True, "filename": p.name})


@app.get("/api/dev/local-sample")
async def api_local_sample_file():
    """Serve the local sample .xlsx when MH_DH_ENABLE_LOCAL_SAMPLE=1 (development only)."""
    if not _local_sample_enabled():
        raise HTTPException(status_code=404, detail="Local sample is disabled.")
    p = _local_sample_path_resolved()
    if not _path_is_under_project(p) or not p.is_file():
        raise HTTPException(status_code=404, detail="Sample workbook not found or path not allowed.")
    return FileResponse(
        str(p),
        filename=p.name,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.post("/api/optimize")
async def api_optimize(
    file: UploadFile = File(...),
    config: str = Form(...),
):
    _cleanup_sessions()

    if not file.filename or not file.filename.lower().endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="Upload an .xlsx file.")

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 50 MB).")

    try:
        payload = json.loads(config)
        if not isinstance(payload, dict):
            raise TypeError("Config must be a JSON object")
        _static_limits = OptimizationConfig()
        merged = {**_static_limits.model_dump(), **payload}
        merged["max_allowed_combinations"] = _static_limits.max_allowed_combinations
        merged["recursion_limit"] = _static_limits.recursion_limit
        opt_config = OptimizationConfig.model_validate(merged)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid configuration JSON: {e}") from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid configuration: {e}") from e

    try:
        mode, payload = _read_input_workbook_auto(raw)
    except HTTPException:
        raise

    try:
        if mode == "single":
            location_df, distance_df, time_df = payload
            result = await run_in_threadpool(
                _run_job,
                location_df,
                distance_df,
                time_df,
                opt_config,
            )
            xlsx_bytes = _build_workbook_bytes(
                location_df,
                distance_df,
                time_df,
                result.clustering_output,
                result.filtered_routes,
                result.final_assignment,
                result.expanded_schedule,
            )
            report_name = "MH_DH_Optimizer_report.xlsx"
        else:
            locations_by_source, distance_df, time_df, config_df, per_source_overrides = payload
            result = await run_in_threadpool(
                _run_multi_depot_job,
                locations_by_source,
                distance_df,
                time_df,
                opt_config,
                per_source_overrides,
            )
            xlsx_bytes = _build_workbook_bytes_multi(
                locations_by_source,
                config_df,
                distance_df,
                time_df,
                result.clustering_output,
                result.filtered_routes,
                result.final_assignment,
                result.expanded_schedule,
            )
            report_name = "MH_DH_Optimizer_multi_depot_report.xlsx"
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {e!s}") from e

    session_id = uuid.uuid4().hex
    tmp = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
    tmp.write(xlsx_bytes)
    tmp.close()
    _sessions[session_id] = {"path": tmp.name, "created": time(), "filename": report_name}

    return JSONResponse(
        {
            "mode": mode,
            "success": result.success,
            "session_id": session_id,
            "logs": result.logs,
            "error_message": result.error_message,
            "expanded_schedule": _df_to_json_records(result.expanded_schedule),
            "final_assignment": _df_to_json_records(result.final_assignment),
        }
    )


@app.get("/api/download/{session_id}")
async def api_download(session_id: str):
    _cleanup_sessions()
    meta = _sessions.get(session_id)
    if not meta or not Path(meta["path"]).exists():
        raise HTTPException(status_code=404, detail="Report expired or not found.")
    return FileResponse(
        meta["path"],
        filename=meta.get("filename") or "MH_DH_Optimizer_report.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=port,
        reload=True,
    )
