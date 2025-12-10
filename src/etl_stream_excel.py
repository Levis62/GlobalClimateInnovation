import os
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple, Optional

import pandas as pd
from openpyxl import load_workbook
from tqdm.auto import tqdm
import psutil

from .schema import fuzzy_detect, CANON
from .io_utils import ensure_output_dirs, write_parquet
from .logger import get_logger


def _to_year(v):
    import datetime, re
    if v is None or v == "":
        return None
    if isinstance(v, (datetime.date, datetime.datetime)):
        return int(v.year)
    s = str(v).strip()
    # try some common date formats
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%Y/%m/%d", "%m/%d/%y"):
        try:
            return datetime.datetime.strptime(s, fmt).year
        except Exception:
            pass
    # fallback: extract a 19xx or 20xx year
    m = re.search(r"(19|20)\d{2}", s)
    return int(m.group(0)) if m else None


def _mem_mb() -> float:
    process = psutil.Process()
    return process.memory_info().rss / (1024 * 1024)


def detect_columns(header_row: List[str]) -> Dict[str, int]:
    """
    Use fuzzy_detect to map whatever the raw headers are to our canonical keys.
    Required: country, sector, year, patent_id
    Optional: quality
    """
    mapping = fuzzy_detect(header_row)
    logger = get_logger()
    selected = {}
    for k in ["country", "sector", "year", "patent_id"]:
        if k not in mapping:
            raise ValueError(
                f"Required column '{k}' not found. Detected={mapping}. "
                f"Hint: rename headers or provide mapping."
            )
        selected[k] = mapping[k]
    # quality optional
    if "quality" in mapping:
        selected["quality"] = mapping["quality"]
    logger.info(f"Header detection: {selected}")
    return selected


def _normalize_country(val: str) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    # if already code-like, upper; else title-case
    return s.upper() if len(s) in (2, 3) else s.title()


def _normalize_sector(val: str) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _flush_part(
    agg: Dict[Tuple[str, str, int], Dict[str, float]],
    out_dir: str,
    part_idx: int,
) -> int:
    """
    Flush the in-memory aggregation to a parquet part, then clear agg.
    """
    if not agg:
        return 0
    rows = []
    for (c, s, y), v in agg.items():
        q = v.get("Q_sum") / v.get("Q_n") if v.get("Q_n", 0) > 0 else None
        rows.append(
            {
                CANON["country"]: c,
                CANON["sector"]: s,
                CANON["year"]: y,
                "P": v.get("P", 0),
                "Q": q,
            }
        )
    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, "tmp_parts", f"part_{part_idx:05d}.parquet")
    write_parquet(df, path)
    return len(df)


def _concat_parts(out_dir: str) -> str:
    """
    Concatenate all parquet parts and write final aggregated parquet.
    """
    parts_dir = os.path.join(out_dir, "tmp_parts")
    paths = sorted(
        [
            os.path.join(parts_dir, p)
            for p in os.listdir(parts_dir)
            if p.endswith(".parquet")
        ]
    )
    if not paths:
        raise FileNotFoundError("No parquet parts to concatenate.")
    dfs = [pd.read_parquet(p) for p in paths]
    full = pd.concat(dfs, ignore_index=True)
    full = (
        full.groupby(
            [CANON["country"], CANON["sector"], CANON["year"]],
            as_index=False,
        )
        .agg({"P": "sum", "Q": "mean"})
    )
    final_path = os.path.join(out_dir, "cst_agg.parquet")
    write_parquet(full, final_path)
    return final_path


def _process_row_common(
    agg: Dict[Tuple[str, str, int], Dict[str, float]],
    country_val,
    sector_val,
    year_val,
    quality_val,
    col_idx_has_quality: bool,
):
    """
    Common logic to update aggregation dict from a single row.
    """
    country = _normalize_country(country_val)
    sector = _normalize_sector(sector_val)
    year = _to_year(year_val)
    if not (country and sector and year):
        return

    key = (country, sector, year)
    entry = agg[key]
    entry["P"] += 1

    if col_idx_has_quality:
        q_val = quality_val
        try:
            q = float(q_val) if q_val is not None and q_val != "" else None
        except Exception:
            q = None
        if q is not None:
            entry["Q_sum"] += q
            entry["Q_n"] += 1


def _stream_from_excel(path: str, out_dir: str) -> str:
    logger = get_logger()
    wb = load_workbook(path, read_only=True, data_only=True)
    sheet = wb.active
    rows_iter = sheet.iter_rows(values_only=True)
    try:
        header = next(rows_iter)
    except StopIteration:
        raise ValueError("Empty Excel sheet")

    header_list = list(header)
    col_idx = detect_columns(header_list)

    agg: Dict[Tuple[str, str, int], Dict[str, float]] = defaultdict(
        lambda: {"P": 0, "Q_sum": 0.0, "Q_n": 0}
    )
    part_idx = 0
    rows_since_flush = 0
    flush_every = int(os.getenv("PART_SIZE_ROWS", "200000"))
    max_groups = int(os.getenv("FLUSH_MAX_GROUPS", "500000"))

    has_quality = "quality" in col_idx

    for row in tqdm(rows_iter, desc="Streaming rows (Excel)"):
        country_val = row[col_idx["country"]]
        sector_val = row[col_idx["sector"]]
        year_val = row[col_idx["year"]]
        quality_val = row[col_idx["quality"]] if has_quality else None

        _process_row_common(
            agg,
            country_val,
            sector_val,
            year_val,
            quality_val,
            has_quality,
        )

        rows_since_flush += 1
        if rows_since_flush >= flush_every or len(agg) >= max_groups:
            count = _flush_part(agg, out_dir, part_idx)
            logger.info(
                f"Flushed part {part_idx} with {count} rows; "
                f"mem={_mem_mb():.1f} MB; groups={len(agg)}"
            )
            agg.clear()
            part_idx += 1
            rows_since_flush = 0

    # final flush
    count = _flush_part(agg, out_dir, part_idx)
    logger.info(
        f"Final flush part {part_idx} with {count} rows; "
        f"mem={_mem_mb():.1f} MB"
    )
    agg.clear()

    final_path = _concat_parts(out_dir)
    logger.info(f"Wrote aggregated parquet: {final_path}")
    return final_path


def _stream_from_csv(path: str, out_dir: str) -> str:
    logger = get_logger()
    chunksize = int(os.getenv("CSV_CHUNKSIZE", "100000"))

    agg: Dict[Tuple[str, str, int], Dict[str, float]] = defaultdict(
        lambda: {"P": 0, "Q_sum": 0.0, "Q_n": 0}
    )
    part_idx = 0
    rows_since_flush = 0
    flush_every = int(os.getenv("PART_SIZE_ROWS", "200000"))
    max_groups = int(os.getenv("FLUSH_MAX_GROUPS", "500000"))

    first_chunk = True
    col_names = {}
    has_quality = False

    for chunk in tqdm(
        pd.read_csv(path, chunksize=chunksize),
        desc="Streaming rows (CSV)",
    ):
        if first_chunk:
            header_list = list(chunk.columns)
            col_idx = detect_columns(header_list)
            # map key -> column name
            for k, idx in col_idx.items():
                col_names[k] = header_list[idx]
            has_quality = "quality" in col_idx
            first_chunk = False

        for _, row in chunk.iterrows():
            country_val = row[col_names["country"]]
            sector_val = row[col_names["sector"]]
            year_val = row[col_names["year"]]
            quality_val = row[col_names["quality"]] if has_quality else None

            _process_row_common(
                agg,
                country_val,
                sector_val,
                year_val,
                quality_val,
                has_quality,
            )

            rows_since_flush += 1
            if rows_since_flush >= flush_every or len(agg) >= max_groups:
                count = _flush_part(agg, out_dir, part_idx)
                logger.info(
                    f"Flushed part {part_idx} with {count} rows; "
                    f"mem={_mem_mb():.1f} MB; groups={len(agg)}"
                )
                agg.clear()
                part_idx += 1
                rows_since_flush = 0

    # final flush
    count = _flush_part(agg, out_dir, part_idx)
    logger.info(
        f"Final flush part {part_idx} with {count} rows; "
        f"mem={_mem_mb():.1f} MB"
    )
    agg.clear()

    final_path = _concat_parts(out_dir)
    logger.info(f"Wrote aggregated parquet: {final_path}")
    return final_path


def stream_aggregate_xlsx(path: str) -> str:
    """
    Main entry used by main.py.

    Now supports BOTH Excel (.xlsx/.xls) and CSV (.csv):
    - If path ends with .csv  -> stream CSV with pandas
    - If path ends with .xlsx -> stream Excel with openpyxl
    """
    logger = get_logger()
    out_dir = os.getenv("OUT_DIR", "out")
    ensure_output_dirs(out_dir)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    logger.info(f"Starting ETL streaming aggregation from {path} (ext={ext})")

    if ext in [".xlsx", ".xls"]:
        return _stream_from_excel(path, out_dir)
    elif ext == ".csv":
        return _stream_from_csv(path, out_dir)
    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Please provide a .xlsx or .csv file."
        )
