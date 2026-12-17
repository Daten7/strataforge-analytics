"""4-Layer Universal File, Content, Language, Quality, Leakage & Model Compatibility Validator.

Grounded in peer-reviewed research:
- Data Cascades (Sambasivan et al., ACM CHI 2021)
- Schema-based ML Data Validation (Breck et al., MLSys 2019 / Google TFDV)
- Data Leakage & Reproducibility (Kapoor & Narayanan, Patterns 2023)
- GDPR / EU AI Act PII & Governance Screening
"""

from __future__ import annotations

import ast
import csv
import io
import json
import os
import re
import sqlite3
import tempfile
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import chardet
import numpy as np
import pandas as pd
from docx import Document as DocxDocument
from pypdf import PdfReader

from app.models_catalog import CATEGORIES_BY_ID, MODEL_CATEGORIES, MODELS, MODELS_BY_ID

SUPPORTED_EXTENSIONS = {
    ".csv": "Comma-Separated Values (Tabular)",
    ".tsv": "Tab-Separated Values (Tabular)",
    ".xlsx": "Microsoft Excel Workbook (Tabular)",
    ".xlsm": "Microsoft Excel Macro-Enabled Workbook (Tabular)",
    ".xls": "Legacy Microsoft Excel Spreadsheet (Tabular)",
    ".json": "JSON Structured Data (Tabular / Nested Records)",
    ".jsonl": "JSON Lines / NDJSON (Tabular)",
    ".ndjson": "Newline-Delimited JSON (Tabular)",
    ".parquet": "Apache Parquet Columnar Data (Tabular)",
    ".feather": "Apache Arrow Feather Data (Tabular)",
    ".docx": "Microsoft Word Document (Tables or Text Corpus)",
    ".txt": "Plain Text File (Text Corpus or Delimited Table)",
    ".md": "Markdown Document (Text Corpus)",
    ".pdf": "PDF Document (Text Corpus)",
    ".py": "Python / Pandas Data Script (Safe AST Inspection)",
    ".sqlite": "SQLite Relational Database (Tabular)",
    ".db": "SQLite Relational Database (Tabular)",
}

def _env_mb(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
        return (value if value > 0 else default) * 1024 * 1024
    except ValueError:
        return default * 1024 * 1024


def _env_count(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except ValueError:
        return default


# Resource limits against "decompression bomb" uploads: a few hundred KB of compressed
# Excel/Word/Parquet can expand to gigabytes and exhaust the server's memory.
MAX_UNPACKED_BYTES = _env_mb("STRATAFORGE_MAX_UNPACKED_MB", 300)
MAX_COMPRESSION_RATIO = 100
MAX_CELLS = _env_count("STRATAFORGE_MAX_CELLS", 30_000_000)
MAX_PDF_PAGES = _env_count("STRATAFORGE_MAX_PDF_PAGES", 1000)
MAX_PY_BYTES = 5 * 1024 * 1024
ZIP_BASED_EXTENSIONS = (".xlsx", ".xlsm", ".docx")


def _check_expansion(ext: str, raw: bytes) -> Optional[str]:
    """Return an error message if the file would expand to an unsafe size, else None."""
    if ext in ZIP_BASED_EXTENSIONS:
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                infos = zf.infolist()
        except zipfile.BadZipFile:
            return None  # the parser reports the corrupt file itself
        unpacked = sum(i.file_size for i in infos)
        packed = sum(i.compress_size for i in infos) or 1
        if unpacked > MAX_UNPACKED_BYTES:
            return (
                f"File unpacks to {unpacked // (1024 * 1024)} MB, above the "
                f"{MAX_UNPACKED_BYTES // (1024 * 1024)} MB processing limit. Split it or export the data as .csv or .parquet."
            )
        if unpacked > 10 * 1024 * 1024 and unpacked / packed > MAX_COMPRESSION_RATIO:
            return "File is compressed far beyond normal documents (possible decompression bomb) and was rejected."
    elif ext == ".parquet":
        import pyarrow.parquet as pq

        try:
            meta = pq.ParquetFile(io.BytesIO(raw)).metadata
        except Exception:
            return None
        cells = meta.num_rows * max(meta.num_columns, 1)
        unpacked = sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))
        if cells > MAX_CELLS or unpacked > MAX_UNPACKED_BYTES:
            return (
                f"Parquet file holds {meta.num_rows:,} rows x {meta.num_columns} columns "
                f"({unpacked // (1024 * 1024)} MB uncompressed), above the processing limit."
            )
    elif ext == ".feather":
        import pyarrow.ipc as ipc

        try:
            reader = ipc.open_file(io.BytesIO(raw))
        except Exception:
            return None  # Feather v1 files are uncompressed, so their size is already bounded
        cells = 0
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)  # decompressed one batch at a time
            cells += batch.num_rows * max(batch.num_columns, 1)
            if cells > MAX_CELLS:
                return f"Feather file holds more than {MAX_CELLS:,} cells, above the processing limit."
    elif ext == ".pdf":
        try:
            pages = len(PdfReader(io.BytesIO(raw)).pages)
        except Exception:
            return None
        if pages > MAX_PDF_PAGES:
            return f"PDF has {pages:,} pages, above the {MAX_PDF_PAGES:,}-page processing limit."
    elif ext == ".py" and len(raw) > MAX_PY_BYTES:
        return "Python scripts are limited to 5 MB. Save the data as .csv or .parquet instead."
    return None


BLOCKED_UNSAFE_EXTENSIONS = {
    ".pkl": "Python pickle files can execute arbitrary code upon deserialization (unsafe). Export your pandas DataFrame to .parquet, .csv, or .json instead.",
    ".pickle": "Python pickle files pose a remote code execution risk. Export to .parquet, .csv, or .json instead.",
    ".exe": "Executable binaries are not valid data files and are blocked for security.",
    ".sh": "Shell scripts cannot be ingested as data files.",
    ".bat": "Batch scripts cannot be ingested as data files.",
    ".dll": "Binary library files are not valid data files.",
    ".zip": "Archive containers must be extracted first; upload the individual .csv, .xlsx, .json, .parquet, or .docx file.",
}

PII_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b"),
    "ssn_like": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card_like": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}

PII_COLUMN_HINTS = {
    "email", "e_mail", "phone", "mobile", "telephone", "ssn", "national_id",
    "passport", "credit_card", "card_number", "iban", "bank_account",
    "address", "home_address", "dob", "date_of_birth", "ip_address", "password",
}


def _safe_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 6)
    except Exception:
        return None


def _detect_encoding(raw: bytes) -> Tuple[str, float]:
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig", 1.0
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return "utf-16", 1.0
    guess = chardet.detect(raw[:65536])
    enc = guess.get("encoding") or "utf-8"
    conf = float(guess.get("confidence") or 0.0)
    try:
        raw[:4096].decode("utf-8")
        return "utf-8", max(conf, 0.95)
    except UnicodeDecodeError:
        return enc, conf


def _check_magic_bytes(ext: str, raw: bytes) -> Tuple[bool, str]:
    """Layer 1: Verify file magic bytes match claimed file extension."""
    if len(raw) == 0:
        return False, "File is empty (0 bytes)."
    if len(raw) > 50 * 1024 * 1024:
        return False, "File exceeds the 50 MB in-session processing limit."

    head = raw[:16]
    # Detect executables disguised with another extension
    if head.startswith(b"MZ") or head.startswith(b"\x7fELF") or head.startswith(b"\xca\xfe\xba\xbe"):
        return False, f"Security check failed: file contains executable binary headers disguised as '{ext}'."

    if ext in (".xlsx", ".xlsm", ".docx"):
        if not head.startswith(b"PK\x03\x04"):
            return False, (
                f"Content mismatch: '{ext}' files must be valid Office Open XML (ZIP) archives, "
                "but this file has an invalid header. It may be corrupted or a plain text file renamed."
            )
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                names = set(zf.namelist())
                if ext in (".xlsx", ".xlsm") and not any(n.startswith("xl/") for n in names):
                    return False, "Content mismatch: ZIP archive does not contain an Excel workbook ('xl/' entries missing)."
                if ext == ".docx" and "word/document.xml" not in names:
                    return False, "Content mismatch: ZIP archive does not contain a Word document ('word/document.xml' missing)."
        except zipfile.BadZipFile:
            return False, f"Corrupted '{ext}' file: archive structure could not be opened."
        return True, "Valid Office Open XML archive signature verified."

    if ext == ".xls":
        if not head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            return False, "Content mismatch: '.xls' file does not have a valid legacy Excel OLE2 signature."
        return True, "Valid legacy Excel OLE2 signature verified."

    if ext == ".pdf":
        if not head.startswith(b"%PDF-"):
            return False, "Content mismatch: '.pdf' file does not start with a valid '%PDF-' header."
        return True, "Valid PDF header signature verified."

    if ext == ".parquet":
        if not (raw[:4] == b"PAR1" and raw[-4:] == b"PAR1"):
            return False, "Content mismatch: '.parquet' file lacks required Apache Parquet 'PAR1' magic bytes."
        return True, "Valid Apache Parquet magic bytes verified."

    if ext == ".feather":
        if not (raw[:4] == b"FEA1" or raw[:6] == b"ARROW1"):
            return False, "Content mismatch: '.feather' file lacks valid Apache Arrow Feather magic bytes."
        return True, "Valid Apache Arrow Feather signature verified."

    if ext in (".sqlite", ".db"):
        if not raw[:16].startswith(b"SQLite format 3\x00"):
            return False, "Content mismatch: file does not start with 'SQLite format 3' header."
        return True, "Valid SQLite 3 database header verified."

    if ext in (".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".txt", ".md", ".py"):
        # Reject binary files disguised as text
        sample = raw[:8192]
        if b"\x00" in sample and not (raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff")):
            return False, (
                f"Content mismatch: '{ext}' file contains binary null bytes. "
                "It appears to be a binary file (e.g., image, Excel, or compiled file) renamed to a text extension."
            )
        if head.startswith(b"PK\x03\x04") or head.startswith(b"%PDF-") or head.startswith(b"\x89PNG"):
            return False, f"Content mismatch: file header indicates a compressed/binary document rather than '{ext}'."
        return True, f"Valid text-based stream verified for '{ext}'."

    return False, f"Unsupported extension '{ext}'."


def _parse_python_pandas_ast(text: str) -> Tuple[Optional[pd.DataFrame], Dict[str, Any], List[str], List[str]]:
    """Safely inspect a Python/pandas script using AST without executing arbitrary code."""
    errors: List[str] = []
    warnings: List[str] = []
    info: Dict[str, Any] = {
        "language": "Python (pandas AST static inspection — zero arbitrary code execution)",
        "imports_pandas": False,
        "pandas_aliases": [],
        "dataframe_calls": [],
        "external_io_calls": [],
        "extracted_inline_dataframe": False,
    }
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        errors.append(f"Invalid Python syntax on line {exc.lineno}: {exc.msg}.")
        return None, info, errors, warnings

    aliases = {"pd", "pandas"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pandas":
                    info["imports_pandas"] = True
                    if alias.asname:
                        aliases.add(alias.asname)
                        info["pandas_aliases"].append(alias.asname)
        elif isinstance(node, ast.ImportFrom) and node.module == "pandas":
            info["imports_pandas"] = True
            for alias in node.names:
                info["pandas_aliases"].append(alias.asname or alias.name)

    extracted_df: Optional[pd.DataFrame] = None
    assigned_literals: Dict[str, Any] = {}

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var_name = node.targets[0].id
            try:
                val = ast.literal_eval(node.value)
                assigned_literals[var_name] = val
            except Exception:
                pass

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id in aliases:
                    func_name = node.func.attr
            elif isinstance(node.func, ast.Name) and node.func.id == "DataFrame":
                func_name = "DataFrame"

            if func_name == "DataFrame":
                info["dataframe_calls"].append(f"line {node.lineno}: DataFrame(...)")
                if extracted_df is None and node.args:
                    arg0 = node.args[0]
                    raw_obj = None
                    if isinstance(arg0, ast.Name) and arg0.id in assigned_literals:
                        raw_obj = assigned_literals[arg0.id]
                    else:
                        try:
                            raw_obj = ast.literal_eval(arg0)
                        except Exception:
                            raw_obj = None
                    if isinstance(raw_obj, (dict, list)):
                        try:
                            candidate = pd.DataFrame(raw_obj)
                            if len(candidate) > 0 and len(candidate.columns) > 0:
                                extracted_df = candidate
                                info["extracted_inline_dataframe"] = True
                        except Exception as exc:
                            warnings.append(f"Found DataFrame literal on line {node.lineno}, but could not build table: {exc}")
            elif func_name.startswith("read_"):
                info["external_io_calls"].append(f"line {node.lineno}: pandas.{func_name}(...)")

    if not info["imports_pandas"] and not info["dataframe_calls"]:
        errors.append(
            "Valid Python file, but no pandas DataFrame definition or pandas data loader was detected. "
            "Upload a Python script containing a pandas DataFrame literal (e.g., `pd.DataFrame({...})`) or export your DataFrame to .csv / .parquet."
        )
    elif extracted_df is None:
        if info["external_io_calls"]:
            errors.append(
                f"Detected pandas file-reading code ({', '.join(info['external_io_calls'])}). "
                "For security, external file paths inside Python scripts are not executed on the server. "
                "Please upload the underlying data file (.csv, .xlsx, .parquet, .json) directly, or include an inline literal `pd.DataFrame({...})`."
            )
        else:
            errors.append(
                "Detected pandas code, but the DataFrame is built dynamically (e.g., via loops or runtime functions) "
                "rather than a static literal. Export your DataFrame using `df.to_csv('data.csv', index=False)` or `df.to_parquet('data.parquet')` and upload it."
            )
    else:
        warnings.append(
            "Safely extracted inline pandas DataFrame via static Python AST inspection (no arbitrary code was executed)."
        )

    return extracted_df, info, errors, warnings


def _read_delimited(text: str, sep: str) -> Tuple[pd.DataFrame, bool]:
    """Read delimited text, detecting European decimal commas (e.g. '1,5;2,1').

    Returns (dataframe, used_decimal_comma). Decimal commas are only possible when
    the field separator is not a comma; the comma reading is kept only if it turns
    more columns numeric than the default reading does.
    """
    df = pd.read_csv(io.StringIO(text), sep=sep)
    if sep == ",":
        return df, False
    n_numeric = sum(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns)
    if n_numeric == len(df.columns) or not any(df[c].astype(str).str.contains(r"\d,\d", regex=True).any() for c in df.columns if df[c].dtype == object):
        return df, False
    try:
        alt = pd.read_csv(io.StringIO(text), sep=sep, decimal=",", thousands=".")
    except Exception:
        return df, False
    alt_numeric = sum(pd.api.types.is_numeric_dtype(alt[c]) for c in alt.columns)
    if alt.shape != df.shape or alt_numeric <= n_numeric:
        return df, False
    # Columns that were already numeric (e.g. '1.5' in a mixed file) must read the same
    # either way; otherwise the '.' thousands rule would silently turn 1.5 into 15.
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) and not df[c].equals(alt[c]):
            return df, False
    return alt, True


def parse_uploaded_file(
    filename: str,
    raw: bytes,
    sheet_name: Optional[str] = None,
    docx_mode: str = "auto",
) -> Dict[str, Any]:
    """Parse and validate an uploaded file across Layers 1 and 2."""
    ext = os.path.splitext(filename.lower())[1]
    result: Dict[str, Any] = {
        "valid": False,
        "filename": filename,
        "extension": ext,
        "size_bytes": len(raw),
        "format_label": SUPPORTED_EXTENSIONS.get(ext, "Unknown Format"),
        "modality": "unknown",
        "encoding": None,
        # How the table was read, so generated Python scripts can reload it identically
        "read_options": {},
        "available_sheets": [],
        "selected_sheet": sheet_name,
        "docx_has_tables": False,
        "docx_mode_used": None,
        "language_info": None,
        "layer_checks": [],
        "errors": [],
        "warnings": [],
        "dataframe": None,
    }

    # Layer 1A: Extension check
    if ext in BLOCKED_UNSAFE_EXTENSIONS:
        result["layer_checks"].append({"layer": "Extension & Security", "status": "fail", "detail": BLOCKED_UNSAFE_EXTENSIONS[ext]})
        result["errors"].append(BLOCKED_UNSAFE_EXTENSIONS[ext])
        return result

    if ext not in SUPPORTED_EXTENSIONS:
        msg = (
            f"Unsupported file extension '{ext or '(none)'}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS.keys()))}."
        )
        result["layer_checks"].append({"layer": "Extension & Security", "status": "fail", "detail": msg})
        result["errors"].append(msg)
        return result

    result["layer_checks"].append({
        "layer": "Extension & Security",
        "status": "pass",
        "detail": f"Recognized format '{ext}' ({SUPPORTED_EXTENSIONS[ext]}).",
    })

    # Layer 1B: Magic-byte / signature integrity check
    magic_ok, magic_msg = _check_magic_bytes(ext, raw)
    result["layer_checks"].append({
        "layer": "Binary Signature & Integrity",
        "status": "pass" if magic_ok else "fail",
        "detail": magic_msg,
    })
    if not magic_ok:
        result["errors"].append(magic_msg)
        return result

    # Layer 1C: expansion limits (decompression bombs, oversized documents)
    expansion_error = _check_expansion(ext, raw)
    if expansion_error:
        result["layer_checks"].append({"layer": "Resource Limits", "status": "fail", "detail": expansion_error})
        result["errors"].append(expansion_error)
        return result

    # Layer 2: Format-specific content parsing
    df: Optional[pd.DataFrame] = None
    try:
        if ext in (".csv", ".tsv"):
            enc, conf = _detect_encoding(raw)
            result["encoding"] = f"{enc} ({int(conf * 100)}% confidence)"
            text = raw.decode(enc, errors="replace").strip()
            if not text:
                raise ValueError("File contains no readable text content.")
            # Guard against HTML error pages saved as .csv
            if text[:200].lower().lstrip().startswith(("<!doctype html", "<html", "<?xml")):
                raise ValueError("Content mismatch: file contains HTML/XML markup instead of delimited tabular data.")
            sep = "\t" if ext == ".tsv" else None
            if sep is None:
                try:
                    dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
                    sep = dialect.delimiter
                except Exception:
                    sep = ","
            df, decimal_comma = _read_delimited(text, sep)
            result["read_options"] = {"encoding": enc, "sep": sep, "decimal_comma": decimal_comma}
            if decimal_comma:
                result["warnings"].append("Detected decimal commas (e.g. '1,5'); numeric values were read in European format.")
            result["modality"] = "tabular"

        elif ext in (".xlsx", ".xlsm", ".xls"):
            engine = "xlrd" if ext == ".xls" else "openpyxl"
            xl = pd.ExcelFile(io.BytesIO(raw), engine=engine)
            result["available_sheets"] = xl.sheet_names
            chosen = sheet_name if (sheet_name and sheet_name in xl.sheet_names) else xl.sheet_names[0]
            result["selected_sheet"] = chosen
            df = xl.parse(chosen)
            result["modality"] = "tabular"

        elif ext in (".json", ".jsonl", ".ndjson"):
            enc, conf = _detect_encoding(raw)
            result["encoding"] = f"{enc} ({int(conf * 100)}% confidence)"
            result["read_options"] = {"encoding": enc}
            text = raw.decode(enc, errors="replace").strip()
            if ext in (".jsonl", ".ndjson"):
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
                df = pd.json_normalize(rows)
            else:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    if len(parsed) == 0:
                        raise ValueError("JSON array is empty.")
                    if isinstance(parsed[0], dict):
                        df = pd.json_normalize(parsed)
                    else:
                        df = pd.DataFrame({"value": parsed})
                elif isinstance(parsed, dict):
                    # Check if dict wraps a list under a key like {"data": [...]}
                    list_keys = [k for k, v in parsed.items() if isinstance(v, list) and len(v) > 0]
                    if len(list_keys) == 1 and isinstance(parsed[list_keys[0]][0], dict):
                        df = pd.json_normalize(parsed[list_keys[0]])
                    else:
                        df = pd.DataFrame(parsed)
                else:
                    raise ValueError("JSON root must be an array of records or a column-oriented object.")
            result["modality"] = "tabular"

        elif ext == ".parquet":
            df = pd.read_parquet(io.BytesIO(raw))
            result["modality"] = "tabular"

        elif ext == ".feather":
            df = pd.read_feather(io.BytesIO(raw))
            result["modality"] = "tabular"

        elif ext in (".sqlite", ".db"):
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                tf.write(raw)
                tmp_path = tf.name
            conn: Optional[sqlite3.Connection] = None
            try:
                conn = sqlite3.connect(tmp_path)
                tables = [
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                    ).fetchall()
                ]
                if not tables:
                    raise ValueError("SQLite database contains no user tables.")
                result["available_sheets"] = tables
                chosen = sheet_name if (sheet_name and sheet_name in tables) else tables[0]
                result["selected_sheet"] = chosen
                # Table name comes directly from sqlite_master
                quoted = '"' + chosen.replace('"', '""') + '"'
                df = pd.read_sql_query(f"SELECT * FROM {quoted}", conn)
                result["modality"] = "tabular"
            finally:
                if conn is not None:
                    conn.close()
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        elif ext == ".docx":
            doc = DocxDocument(io.BytesIO(raw))
            tables = []
            for tbl in doc.tables:
                rows_data = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
                if len(rows_data) >= 2 and len(rows_data[0]) >= 2:
                    tables.append(rows_data)
            paragraphs = [p.text.strip() for p in doc.paragraphs if len(p.text.strip()) >= 10]
            result["docx_has_tables"] = len(tables) > 0

            use_tables = (docx_mode == "table") or (docx_mode == "auto" and len(tables) > 0 and len(tables[0]) >= 4)
            if use_tables and tables:
                header = [h or f"col_{i+1}" for i, h in enumerate(tables[0][0])]
                # Ensure unique headers
                seen: Dict[str, int] = {}
                clean_header = []
                for h in header:
                    seen[h] = seen.get(h, 0) + 1
                    clean_header.append(h if seen[h] == 1 else f"{h}_{seen[h]}")
                df = pd.DataFrame(tables[0][1:], columns=clean_header)
                # Try numeric coercion on table columns
                for c in df.columns:
                    coerced = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
                    if coerced.notna().mean() >= 0.8:
                        df[c] = coerced
                result["modality"] = "tabular"
                result["docx_mode_used"] = "table"
                result["warnings"].append(
                    f"Extracted structured table ({len(df)} rows x {len(df.columns)} cols) from Word document. "
                    "You can also switch to 'Text Corpus' extraction for NLP models."
                )
            elif paragraphs:
                df = pd.DataFrame({"doc_id": range(1, len(paragraphs) + 1), "text": paragraphs})
                result["modality"] = "text"
                result["docx_mode_used"] = "text"
                result["warnings"].append(
                    f"Extracted {len(paragraphs)} text paragraphs from Word document for NLP & Text Analytics."
                )
            else:
                raise ValueError("Word document contains neither extractable data tables nor sufficient text paragraphs.")

        elif ext == ".pdf":
            reader = PdfReader(io.BytesIO(raw))
            chunks: List[Dict[str, Any]] = []
            for idx, page in enumerate(reader.pages):
                txt = (page.extract_text() or "").strip()
                if txt:
                    # Split into meaningful paragraphs if single page or keep page/paragraph chunks
                    paras = [p.strip() for p in re.split(r"\n\s*\n+", txt) if len(p.strip()) >= 20]
                    if len(paras) < 2:
                        # pypdf usually separates lines with single newlines and emits no blank
                        # lines, so paragraph breaks are lost. Rejoin wrapped lines (repairing
                        # words hyphenated across a line break) and use sentences instead.
                        flowed = re.sub(r"\s+", " ", re.sub(r"(\w)-\n(\w)", r"\1\2", txt)).strip()
                        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", flowed) if len(s.strip()) >= 20]
                        paras = sentences if len(sentences) >= 2 else [flowed]
                    for p in paras:
                        chunks.append({"page": idx + 1, "text": p})
            if not chunks:
                raise ValueError("PDF contains no extractable text (it may be a scanned image-only PDF without OCR).")
            df = pd.DataFrame(chunks)
            result["modality"] = "text"
            result["warnings"].append(f"Extracted {len(chunks)} text segments across {len(reader.pages)} PDF pages for NLP modeling.")

        elif ext in (".txt", ".md"):
            enc, conf = _detect_encoding(raw)
            result["encoding"] = f"{enc} ({int(conf * 100)}% confidence)"
            result["read_options"] = {"encoding": enc}
            text = raw.decode(enc, errors="replace").strip()
            if not text:
                raise ValueError("Text file is empty.")
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            # Check if .txt is actually a clean delimited table
            parsed_as_table = False
            if ext == ".txt" and len(lines) >= 4:
                for delim in (",", "\t", "|", ";"):
                    counts = [ln.count(delim) for ln in lines[:10]]
                    if counts[0] >= 1 and len(set(counts)) == 1:
                        try:
                            cand, cand_dc = _read_delimited(text, delim)
                            if len(cand.columns) >= 2 and len(cand) >= 3:
                                df = cand
                                result["read_options"] = {"encoding": enc, "sep": delim, "decimal_comma": cand_dc}
                                result["modality"] = "tabular"
                                parsed_as_table = True
                                result["warnings"].append(
                                    f"Detected structured '{delim}'-delimited table inside .txt file ({len(df)} rows)."
                                )
                                break
                        except Exception:
                            pass
            if not parsed_as_table:
                paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if len(p.strip()) >= 10]
                docs = paras if len(paras) >= 3 else lines
                df = pd.DataFrame({"doc_id": range(1, len(docs) + 1), "text": docs})
                result["modality"] = "text"

        elif ext == ".py":
            enc, conf = _detect_encoding(raw)
            result["encoding"] = f"{enc} ({int(conf * 100)}% confidence)"
            text = raw.decode(enc, errors="replace")
            df, lang_info, py_errors, py_warnings = _parse_python_pandas_ast(text)
            result["language_info"] = lang_info
            result["warnings"].extend(py_warnings)
            if py_errors:
                result["layer_checks"].append({"layer": "Content & Language Structure", "status": "fail", "detail": py_errors[0]})
                result["errors"].extend(py_errors)
                return result
            result["modality"] = "tabular"

    except Exception as exc:
        err_msg = f"Content parsing failed: {exc}"
        result["layer_checks"].append({"layer": "Content & Language Structure", "status": "fail", "detail": err_msg})
        result["errors"].append(err_msg)
        return result

    if df is None or df.empty or len(df.columns) == 0:
        err_msg = "Parsed file produced 0 usable rows or 0 columns. Verify the file has data beneath its headers."
        result["layer_checks"].append({"layer": "Content & Language Structure", "status": "fail", "detail": err_msg})
        result["errors"].append(err_msg)
        return result

    if df.size > MAX_CELLS:
        err_msg = f"Dataset has {df.size:,} cells, above the {MAX_CELLS:,}-cell processing limit."
        result["layer_checks"].append({"layer": "Resource Limits", "status": "fail", "detail": err_msg})
        result["errors"].append(err_msg)
        return result

    # Drop completely empty rows/columns if any, and strip column names
    df = df.dropna(how="all").reset_index(drop=True)
    df.columns = [str(c).strip() if str(c).strip() else f"unnamed_{i}" for i, c in enumerate(df.columns)]

    if len(df) == 0:
        err_msg = "All rows in the dataset are completely blank/missing."
        result["layer_checks"].append({"layer": "Content & Language Structure", "status": "fail", "detail": err_msg})
        result["errors"].append(err_msg)
        return result

    result["layer_checks"].append({
        "layer": "Content & Language Structure",
        "status": "pass",
        "detail": f"Successfully parsed {len(df):,} rows x {len(df.columns)} columns (modality: {result['modality']}).",
    })
    result["valid"] = True
    result["dataframe"] = df
    return result


def profile_and_audit_dataframe(df: pd.DataFrame, base_modality: str = "tabular") -> Dict[str, Any]:
    """Layer 3: Deep semantic column profiling, Data Cascade quality score, Leakage & PII scan."""
    n_rows, n_cols = df.shape
    columns_profile: List[Dict[str, Any]] = []

    numeric_cols: List[str] = []
    non_negative_numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    datetime_cols: List[str] = []
    text_cols: List[str] = []
    binary_cols: List[str] = []
    constant_cols: List[str] = []
    id_like_cols: List[str] = []
    transaction_list_cols: List[str] = []

    pii_findings: List[Dict[str, Any]] = []
    cascade_warnings: List[Dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round(missing_count / max(n_rows, 1) * 100.0, 2)
        non_null = series.dropna()
        nunique = int(non_null.nunique())
        unique_ratio = round(nunique / max(len(non_null), 1), 4) if len(non_null) > 0 else 0.0

        semantic_type = "categorical"
        stats: Dict[str, Any] = {}

        # 1. Check constant
        if nunique <= 1:
            constant_cols.append(col)

        # 2. Check numeric vs datetime vs text vs categorical
        if pd.api.types.is_bool_dtype(series):
            semantic_type = "categorical"
            categorical_cols.append(col)
            binary_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            semantic_type = "numeric"
            numeric_cols.append(col)
            min_v = _safe_float(non_null.min()) if len(non_null) else None
            max_v = _safe_float(non_null.max()) if len(non_null) else None
            mean_v = _safe_float(non_null.mean()) if len(non_null) else None
            std_v = _safe_float(non_null.std()) if len(non_null) > 1 else 0.0
            skew_v = _safe_float(non_null.skew()) if len(non_null) > 2 else 0.0
            stats = {"min": min_v, "max": max_v, "mean": mean_v, "std": std_v, "skew": skew_v}
            if min_v is not None and min_v >= 0:
                non_negative_numeric_cols.append(col)
            uniq_vals = set(non_null.unique().tolist())
            if uniq_vals.issubset({0, 1, 0.0, 1.0}) and len(uniq_vals) >= 1:
                binary_cols.append(col)
                categorical_cols.append(col)
            elif nunique <= min(12, max(2, int(n_rows * 0.15))) and pd.api.types.is_integer_dtype(series):
                # Low-cardinality integer can also serve as categorical target
                categorical_cols.append(col)
            # Check monotonic ID-like numeric column
            col_lower = col.lower()
            if unique_ratio > 0.98 and n_rows >= 15 and (
                "id" in col_lower or col_lower in ("index", "row", "record")
            ):
                id_like_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(series):
            semantic_type = "datetime"
            datetime_cols.append(col)
        else:
            str_vals = non_null.astype(str).str.strip()
            sample_vals = str_vals.head(100)
            # Test datetime parseability
            is_date = False
            if len(sample_vals) >= 3:
                # Avoid misclassifying pure numbers as dates
                has_date_sep = sample_vals.str.contains(r"[-/]|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec", case=False, regex=True).mean() > 0.7
                if has_date_sep:
                    parsed_dt = pd.to_datetime(sample_vals, errors="coerce", format="mixed")
                    if parsed_dt.notna().mean() >= 0.85:
                        is_date = True
            if is_date:
                semantic_type = "datetime"
                datetime_cols.append(col)
            else:
                avg_len = float(sample_vals.str.len().mean()) if len(sample_vals) else 0.0
                avg_words = float(sample_vals.str.split().str.len().mean()) if len(sample_vals) else 0.0
                # Check comma/semicolon-separated item lists (transactions)
                has_item_lists = (
                    len(sample_vals) >= 3
                    and sample_vals.str.contains(r"[,;|]").mean() >= 0.6
                    and ("item" in col.lower() or "basket" in col.lower() or "product" in col.lower() or "transaction" in col.lower())
                )
                if has_item_lists:
                    transaction_list_cols.append(col)

                if base_modality == "text" or avg_words >= 4.5 or avg_len >= 32:
                    semantic_type = "text"
                    text_cols.append(col)
                    stats = {"avg_chars": round(avg_len, 1), "avg_words": round(avg_words, 1)}
                else:
                    semantic_type = "categorical"
                    categorical_cols.append(col)
                    top_vals = str_vals.value_counts().head(5).to_dict()
                    stats = {"top_values": top_vals}
                    if unique_ratio > 0.95 and n_rows >= 15 and ("id" in col.lower() or nunique == n_rows):
                        id_like_cols.append(col)

        # PII scan (column name + content regex)
        col_norm = re.sub(r"[^a-z0-9_]", "_", col.lower())
        pii_hits = []
        if col_norm in PII_COLUMN_HINTS:
            pii_hits.append(f"column name '{col}'")
        if semantic_type in ("categorical", "text"):
            sample_str = non_null.astype(str).head(60)
            for pii_type, pat in PII_PATTERNS.items():
                if sample_str.str.contains(pat, regex=True).mean() >= 0.2:
                    pii_hits.append(f"pattern '{pii_type}'")
        if pii_hits:
            pii_findings.append({
                "column": col,
                "signals": sorted(set(pii_hits)),
                "recommendation": "Verify lawful basis or anonymize/exclude this column before modeling or sharing outputs.",
            })

        if missing_pct >= 30.0:
            cascade_warnings.append({
                "severity": "warning",
                "type": "high_missingness",
                "column": col,
                "message": f"Column '{col}' has {missing_pct}% missing values. Heavy imputation may bias models.",
            })

        columns_profile.append({
            "name": col,
            "dtype": str(series.dtype),
            "semantic_type": semantic_type,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "nunique": nunique,
            "unique_ratio": unique_ratio,
            "is_constant": col in constant_cols,
            "is_id_like": col in id_like_cols,
            "is_binary": col in binary_cols,
            "is_non_negative": col in non_negative_numeric_cols,
            "stats": stats,
        })

    # Dataset-level Data Cascade & Leakage checks
    duplicate_rows = int(df.duplicated().sum())
    dup_pct = round(duplicate_rows / max(n_rows, 1) * 100.0, 2)
    total_missing_cells = int(df.isna().sum().sum())
    overall_missing_pct = round(total_missing_cells / max(n_rows * n_cols, 1) * 100.0, 2)

    if duplicate_rows > 0:
        cascade_warnings.append({
            "severity": "warning",
            "type": "duplicate_rows",
            "column": None,
            "message": f"{duplicate_rows} duplicate rows ({dup_pct}%) detected — Kapoor & Narayanan (2023) flag duplicates across train/test splits as a major leakage vector.",
        })
    if constant_cols:
        cascade_warnings.append({
            "severity": "warning",
            "type": "constant_columns",
            "column": ", ".join(constant_cols),
            "message": f"Zero-variance constant column(s) detected: {', '.join(constant_cols)}. These add no predictive signal.",
        })
    if id_like_cols:
        cascade_warnings.append({
            "severity": "info",
            "type": "id_columns",
            "column": ", ".join(id_like_cols),
            "message": f"Identifier-like column(s) detected: {', '.join(id_like_cols)}. Exclude these from features to prevent overfitting and memorization.",
        })

    # Detect specialized modalities supported by this dataset
    detected_modalities = [base_modality]
    if base_modality == "tabular":
        if datetime_cols and numeric_cols:
            detected_modalities.append("time_series")
        if text_cols:
            detected_modalities.append("text")
        if len(binary_cols) >= 3 or len(transaction_list_cols) >= 1:
            detected_modalities.append("transactional")
        # Survival: at least one positive numeric duration candidate and one binary event candidate
        pos_non_binary = [c for c in non_negative_numeric_cols if c not in binary_cols]
        if pos_non_binary and binary_cols:
            detected_modalities.append("survival")

    # Compute Data Readiness Score (0-100)
    score = 100
    score -= min(30, int(overall_missing_pct * 1.2))
    score -= min(15, int(dup_pct * 0.8))
    score -= min(15, len(constant_cols) * 5)
    if n_rows < 10:
        score -= 25
    elif n_rows < 25:
        score -= 10
    if len(pii_findings) > 0:
        score -= 5
    readiness_score = max(10, min(100, score))

    # Build Gebru et al. (2021) Dataset Datasheet summary
    datasheet = {
        "rows": n_rows,
        "columns": n_cols,
        "overall_missing_pct": overall_missing_pct,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": dup_pct,
        "detected_modalities": sorted(set(detected_modalities)),
        "column_counts": {
            "numeric": len(numeric_cols),
            "categorical": len(categorical_cols),
            "datetime": len(datetime_cols),
            "text": len(text_cols),
            "binary": len(binary_cols),
        },
        "pii_risk_level": "elevated" if pii_findings else "low",
        "pii_findings_count": len(pii_findings),
        "recommended_preprocessing": [
            "All missing values are imputed strictly inside training folds (Leakage Guard).",
            "Numeric predictors are standardized inside cross-validation pipelines.",
            "Identifier columns should be deselected prior to modeling.",
        ],
    }

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "readiness_score": readiness_score,
        "overall_missing_pct": overall_missing_pct,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": dup_pct,
        "detected_modalities": sorted(set(detected_modalities)),
        "numeric_cols": numeric_cols,
        "non_negative_numeric_cols": non_negative_numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "text_cols": text_cols,
        "binary_cols": binary_cols,
        "constant_cols": constant_cols,
        "id_like_cols": id_like_cols,
        "transaction_list_cols": transaction_list_cols,
        "columns": columns_profile,
        "cascade_warnings": cascade_warnings,
        "pii_findings": pii_findings,
        "datasheet": datasheet,
    }


SINGLE_COLUMN_CONFIG_KEYS = {
    "target_col": "target",
    "date_col": "date",
    "text_col": "text",
    "group_col": "grouping",
    "cat_col_1": "first categorical",
    "cat_col_2": "second categorical",
    "duration_col": "duration",
    "event_col": "event",
}

# Categories whose engines silently keep only numeric columns from `feature_cols`
NUMERIC_FEATURE_CATEGORIES = {"clustering", "dimensionality_reduction", "anomaly_detection"}


def _nunique(df: pd.DataFrame, col: str) -> int:
    return int(df[col].dropna().nunique())


def resolve_default_config(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    model_id: str,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fill in the columns a model needs but the user did not choose.

    This is the single source of truth for default column selection: the eligibility
    scan, the per-model validator and the execution engine all call it, so a model is
    only reported as "ready" if the exact configuration that will be executed passes.
    """
    cfg = dict(config or {})
    if model_id not in MODELS_BY_ID:
        return cfg
    contract = MODELS_BY_ID[model_id]["contract"]

    if contract.get("requires_target") and not cfg.get("target_col"):
        ttype = contract.get("target_type")
        cands: List[str] = []
        if ttype == "numeric":
            cands = [c for c in profile["numeric_cols"] if c not in profile["constant_cols"] and c not in profile["id_like_cols"]]
        elif ttype == "non_negative_numeric":
            cands = [c for c in profile["non_negative_numeric_cols"] if c not in profile["constant_cols"] and c not in profile["id_like_cols"]]
        elif ttype == "categorical":
            cands = [
                c for c in profile["categorical_cols"]
                if c not in profile["id_like_cols"] and 2 <= _nunique(df, c) <= 25
            ]
        if cands:
            cfg["target_col"] = cands[-1]

    if contract.get("requires_datetime_col") and not cfg.get("date_col") and profile["datetime_cols"]:
        cfg["date_col"] = profile["datetime_cols"][0]

    if contract.get("requires_text_col") and not cfg.get("text_col") and profile["text_cols"]:
        cfg["text_col"] = profile["text_cols"][0]

    if contract.get("requires_group_col") and not cfg.get("group_col"):
        cands = [
            c for c in profile["categorical_cols"]
            if c not in profile["id_like_cols"] and c != cfg.get("target_col")
        ]
        if model_id == "ttest_mannwhitney":
            cands = [c for c in cands if _nunique(df, c) == 2]
        else:
            cands = [c for c in cands if 2 <= _nunique(df, c) <= 20]
        if cands:
            cfg["group_col"] = cands[0]

    if contract.get("requires_two_categoricals"):
        valid_cats = [
            c for c in profile["categorical_cols"]
            if c not in profile["id_like_cols"] and 2 <= _nunique(df, c) <= 30
        ]
        if not cfg.get("cat_col_1") and valid_cats:
            cfg["cat_col_1"] = valid_cats[0]
        if not cfg.get("cat_col_2"):
            others = [c for c in valid_cats if c != cfg.get("cat_col_1")]
            if others:
                cfg["cat_col_2"] = others[0]

    if contract.get("requires_survival_cols"):
        pos_dur = [c for c in profile["non_negative_numeric_cols"] if c not in profile["binary_cols"] and c not in profile["constant_cols"]]
        events = [c for c in profile["binary_cols"] if c not in profile["constant_cols"]]
        if not cfg.get("duration_col") and pos_dur:
            cfg["duration_col"] = pos_dur[0]
        if not cfg.get("event_col") and events:
            cfg["event_col"] = events[0]

    return cfg


def _check_config_columns(df: pd.DataFrame, cfg: Dict[str, Any]) -> List[str]:
    """Every column named in the configuration must exist in the dataset."""
    problems: List[str] = []
    for key, label in SINGLE_COLUMN_CONFIG_KEYS.items():
        val = cfg.get(key)
        if val is None or val == "":
            continue
        if not isinstance(val, str):
            problems.append(f"The {label} column must be given as a single column name.")
        elif val not in df.columns:
            problems.append(f"Selected {label} column '{val}' does not exist in this dataset.")
    feats = cfg.get("feature_cols")
    if feats:
        if not isinstance(feats, list) or not all(isinstance(f, str) for f in feats):
            problems.append("Predictor features must be given as a list of column names.")
        else:
            missing = [f for f in feats if f not in df.columns]
            if missing:
                problems.append(f"Selected feature column(s) do not exist in this dataset: {', '.join(missing[:5])}.")
    return problems


def validate_model_compatibility(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    model_id: str,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Layer 4: Validate whether dataset (+ optional column config) satisfies a specific model's Data Contract.

    Missing column choices are filled with the same defaults the engine will use, so
    "compatible" means the run will actually go through with that configuration.
    """
    if model_id not in MODELS_BY_ID:
        return {
            "model_id": model_id,
            "compatible": False,
            "status": "incompatible",
            "reasons": [f"Unknown model identifier '{model_id}'."],
            "warnings": [],
            "checks": [],
            "leakage_alerts": [],
            "recommended_alternatives": [],
        }

    model = MODELS_BY_ID[model_id]
    contract = model["contract"]
    cfg = resolve_default_config(df, profile, model_id, config)

    checks: List[Dict[str, Any]] = []
    reasons: List[str] = []
    warnings: List[str] = []
    leakage_alerts: List[str] = []

    # 0. Every column named in the configuration must exist. Later checks index df by
    #    these names, so stop here if any are wrong.
    col_problems = _check_config_columns(df, cfg)
    if col_problems:
        for msg in col_problems:
            checks.append({"rule": "Column Selection", "status": "fail", "detail": msg})
        return {
            "model_id": model_id,
            "model_name": model["name"],
            "category": model["category"],
            "compatible": False,
            "status": "incompatible",
            "reasons": col_problems,
            "warnings": [],
            "checks": checks,
            "leakage_alerts": [],
            "resolved_config": cfg,
        }

    n_rows = profile["n_rows"]
    modalities = set(profile["detected_modalities"])
    req_modalities = set(contract.get("modalities", ["tabular"]))

    # 1. Modality check
    if not (modalities & req_modalities):
        msg = f"Dataset modality ({', '.join(sorted(modalities))}) does not match model requirement ({', '.join(sorted(req_modalities))})."
        checks.append({"rule": "Data Modality", "status": "fail", "detail": msg})
        reasons.append(msg)
    else:
        checks.append({"rule": "Data Modality", "status": "pass", "detail": f"Compatible modality detected ({', '.join(sorted(modalities & req_modalities))})."})

    # 2. Minimum rows check
    min_rows = contract.get("min_rows", 5)
    if n_rows < min_rows:
        msg = f"Model requires at least {min_rows} rows, but dataset has only {n_rows}."
        checks.append({"rule": "Sample Size", "status": "fail", "detail": msg})
        reasons.append(msg)
    else:
        checks.append({"rule": "Sample Size", "status": "pass", "detail": f"{n_rows:,} rows meets minimum requirement ({min_rows})."})

    # 3. Feature counts
    usable_numeric = [c for c in profile["numeric_cols"] if c not in profile["constant_cols"] and c not in profile["id_like_cols"]]
    usable_all = [c for c in df.columns if c not in profile["constant_cols"] and c not in profile["id_like_cols"]]

    min_num = contract.get("min_numeric_features", 0)
    if min_num > 0:
        if len(usable_numeric) < min_num:
            msg = f"Requires at least {min_num} non-constant numeric column(s); found {len(usable_numeric)}."
            checks.append({"rule": "Numeric Features", "status": "fail", "detail": msg})
            reasons.append(msg)
        else:
            checks.append({"rule": "Numeric Features", "status": "pass", "detail": f"{len(usable_numeric)} usable numeric column(s) available."})

    # 3b. Models that only use numeric predictors must still have some once the
    #     user's feature selection (and the target, for OLS) are applied.
    numeric_only = model["category"] in NUMERIC_FEATURE_CATEGORIES or model_id == "ols_econometrics"
    # (skipped when the dataset-wide numeric check above already failed, to avoid a duplicate reason)
    if numeric_only and len(usable_numeric) >= min_num:
        tcol_cfg = cfg.get("target_col")
        if cfg.get("feature_cols"):
            selected_numeric = [c for c in cfg["feature_cols"] if c in profile["numeric_cols"] and c != tcol_cfg]
        else:
            selected_numeric = [c for c in usable_numeric if c != tcol_cfg]
            if not selected_numeric:
                selected_numeric = [c for c in profile["numeric_cols"] if c != tcol_cfg]
        needed = max(1, min_num if model_id != "ols_econometrics" else 1)
        if len(selected_numeric) < needed:
            msg = (
                f"This model uses numeric predictor columns only and needs at least {needed}; "
                f"the current selection leaves {len(selected_numeric)}."
            )
            checks.append({"rule": "Numeric Predictors", "status": "fail", "detail": msg})
            reasons.append(msg)

    # 4. Datetime column requirement (Time Series)
    if contract.get("requires_datetime_col"):
        date_col = cfg.get("date_col")
        if not profile["datetime_cols"]:
            msg = "Time series models require at least one parseable date/timestamp column (e.g., YYYY-MM-DD)."
            checks.append({"rule": "Temporal Index", "status": "fail", "detail": msg})
            reasons.append(msg)
        elif date_col and date_col not in profile["datetime_cols"]:
            msg = f"Selected date column '{date_col}' is not recognized as a valid datetime column."
            checks.append({"rule": "Temporal Index", "status": "fail", "detail": msg})
            reasons.append(msg)
        else:
            checks.append({"rule": "Temporal Index", "status": "pass", "detail": f"Valid datetime column(s) available: {', '.join(profile['datetime_cols'][:3])}."})

    # 5. Text column requirement (NLP)
    if contract.get("requires_text_col"):
        text_col = cfg.get("text_col")
        if not profile["text_cols"]:
            msg = "NLP models require a text/prose column (or a .txt, .docx, .pdf document)."
            checks.append({"rule": "Text Corpus", "status": "fail", "detail": msg})
            reasons.append(msg)
        elif text_col and text_col not in df.columns:
            msg = f"Selected text column '{text_col}' does not exist."
            checks.append({"rule": "Text Corpus", "status": "fail", "detail": msg})
            reasons.append(msg)
        else:
            checks.append({"rule": "Text Corpus", "status": "pass", "detail": f"Text column(s) ready: {', '.join(profile['text_cols'][:3])}."})

    # 6. Group column requirement (T-Test / ANOVA)
    if contract.get("requires_group_col"):
        gcol = cfg.get("group_col")
        tcol_cfg = cfg.get("target_col")
        two_groups = model_id == "ttest_mannwhitney"
        if not gcol:
            msg = (
                "Two-group T-Test / Mann-Whitney U requires a categorical grouping column with exactly 2 unique groups, "
                "separate from the numeric outcome column (try One-Way ANOVA for 3+ groups)."
                if two_groups
                else "ANOVA / Kruskal-Wallis requires a categorical grouping column with 2 to 20 unique groups, separate from the numeric outcome column."
            )
            checks.append({"rule": "Grouping Column", "status": "fail", "detail": msg})
            reasons.append(msg)
        elif gcol == tcol_cfg:
            msg = f"The grouping column and the outcome column are both '{gcol}'; choose two different columns."
            checks.append({"rule": "Grouping Column", "status": "fail", "detail": msg})
            reasons.append(msg)
        else:
            n_groups = _nunique(df, gcol)
            if two_groups and n_groups != 2:
                msg = f"Grouping column '{gcol}' has {n_groups} groups; the two-group T-Test needs exactly 2 (try One-Way ANOVA)."
                checks.append({"rule": "Grouping Column", "status": "fail", "detail": msg})
                reasons.append(msg)
            elif not two_groups and not 2 <= n_groups <= 20:
                msg = f"Grouping column '{gcol}' has {n_groups} groups; ANOVA needs 2 to 20."
                checks.append({"rule": "Grouping Column", "status": "fail", "detail": msg})
                reasons.append(msg)
            else:
                checks.append({"rule": "Grouping Column", "status": "pass", "detail": f"Grouping column '{gcol}' has {n_groups} groups."})

    # 7. Two categorical columns requirement (Chi-Square)
    if contract.get("requires_two_categoricals"):
        c1, c2 = cfg.get("cat_col_1"), cfg.get("cat_col_2")
        if not c1 or not c2:
            valid_cats = [
                c for c in profile["categorical_cols"]
                if c not in profile["id_like_cols"] and 2 <= _nunique(df, c) <= 30
            ]
            msg = f"Chi-Square requires at least 2 categorical columns (2–30 categories each); found {len(valid_cats)}."
            checks.append({"rule": "Categorical Pair", "status": "fail", "detail": msg})
            reasons.append(msg)
        elif c1 == c2:
            msg = f"Chi-Square needs two different categorical columns; both are '{c1}'."
            checks.append({"rule": "Categorical Pair", "status": "fail", "detail": msg})
            reasons.append(msg)
        else:
            bad = [c for c in (c1, c2) if not 2 <= _nunique(df, c) <= 30]
            if bad:
                msg = f"Chi-Square columns need 2–30 categories each; '{bad[0]}' has {_nunique(df, bad[0])}."
                checks.append({"rule": "Categorical Pair", "status": "fail", "detail": msg})
                reasons.append(msg)
            else:
                checks.append({"rule": "Categorical Pair", "status": "pass", "detail": f"Testing association between '{c1}' and '{c2}'."})

    # 8. Transaction format (Association Rules)
    if contract.get("requires_transaction_format"):
        has_binary_basket = len(profile["binary_cols"]) >= 3
        has_item_col = len(profile["transaction_list_cols"]) >= 1
        if not (has_binary_basket or has_item_col):
            msg = (
                "Association Rules require either 3+ binary (0/1 or True/False) item columns "
                "or a comma-separated items column (e.g., 'items' = 'bread, milk, eggs')."
            )
            checks.append({"rule": "Transactional Basket Format", "status": "fail", "detail": msg})
            reasons.append(msg)
        else:
            checks.append({"rule": "Transactional Basket Format", "status": "pass", "detail": "Valid transactional/binary basket structure detected."})

    # 9. Survival columns (Duration + Event)
    if contract.get("requires_survival_cols"):
        dur, evt = cfg.get("duration_col"), cfg.get("event_col")
        fail_msg = None
        if not dur or not evt:
            fail_msg = "Survival models require at least one non-negative numeric duration column AND one binary (0/1) event indicator column."
        elif dur == evt:
            fail_msg = f"The duration and event columns are both '{dur}'; choose two different columns."
        elif not pd.api.types.is_numeric_dtype(df[dur]) or float(df[dur].dropna().min()) < 0:
            fail_msg = f"Duration column '{dur}' must be numeric with no negative values."
        elif not set(df[evt].dropna().unique().tolist()).issubset({0, 1, True, False}):
            fail_msg = f"Event column '{evt}' must contain only 0/1 (or True/False) values."
        if fail_msg:
            checks.append({"rule": "Survival Duration & Event", "status": "fail", "detail": fail_msg})
            reasons.append(fail_msg)
        else:
            checks.append({"rule": "Survival Duration & Event", "status": "pass", "detail": f"Duration '{dur}' and event '{evt}' are valid."})

    # 10. Target column checks
    if contract.get("requires_target"):
        target_type = contract.get("target_type")
        target_col = cfg.get("target_col")

        if target_type == "numeric":
            candidates = [c for c in profile["numeric_cols"] if c not in profile["constant_cols"] and c not in profile["id_like_cols"]]
            if not candidates:
                msg = "Requires a continuous non-constant numeric target column, but none exist in this dataset."
                checks.append({"rule": "Target Compatibility", "status": "fail", "detail": msg})
                reasons.append(msg)
            elif target_col:
                if target_col not in df.columns or not pd.api.types.is_numeric_dtype(df[target_col]):
                    msg = f"Selected target '{target_col}' is not numeric. Choose a numeric column or switch to a Classification model."
                    checks.append({"rule": "Target Compatibility", "status": "fail", "detail": msg})
                    reasons.append(msg)
                elif df[target_col].dropna().nunique() <= 1:
                    msg = f"Selected target '{target_col}' has only 1 unique value (zero variance)."
                    checks.append({"rule": "Target Compatibility", "status": "fail", "detail": msg})
                    reasons.append(msg)
                else:
                    checks.append({"rule": "Target Compatibility", "status": "pass", "detail": f"Target '{target_col}' is valid continuous numeric."})
            else:
                checks.append({"rule": "Target Compatibility", "status": "pass", "detail": f"{len(candidates)} numeric target candidate(s) available."})

        elif target_type == "non_negative_numeric":
            candidates = [c for c in profile["non_negative_numeric_cols"] if c not in profile["constant_cols"] and c not in profile["id_like_cols"]]
            if not candidates:
                msg = "Poisson GLM requires a strictly non-negative (>= 0) numeric target column."
                checks.append({"rule": "Non-Negative Target", "status": "fail", "detail": msg})
                reasons.append(msg)
            elif target_col:
                if target_col not in df.columns or not pd.api.types.is_numeric_dtype(df[target_col]):
                    msg = f"Selected target '{target_col}' is not numeric."
                    checks.append({"rule": "Non-Negative Target", "status": "fail", "detail": msg})
                    reasons.append(msg)
                elif float(df[target_col].dropna().min()) < 0:
                    msg = f"Selected target '{target_col}' contains negative values (min={df[target_col].min()}). Poisson GLM requires y >= 0; try Linear/Ridge Regression instead."
                    checks.append({"rule": "Non-Negative Target", "status": "fail", "detail": msg})
                    reasons.append(msg)
                else:
                    checks.append({"rule": "Non-Negative Target", "status": "pass", "detail": f"Target '{target_col}' is strictly non-negative."})
            else:
                checks.append({"rule": "Non-Negative Target", "status": "pass", "detail": f"{len(candidates)} non-negative target candidate(s) available."})

        elif target_type == "categorical":
            candidates = [
                c for c in profile["categorical_cols"]
                if c not in profile["id_like_cols"] and 2 <= int(df[c].dropna().nunique()) <= 25
            ]
            if not candidates:
                msg = "Classification requires a categorical target column with 2 to 25 distinct classes (none detected — try Regression or Clustering)."
                checks.append({"rule": "Target Compatibility", "status": "fail", "detail": msg})
                reasons.append(msg)
            elif target_col:
                if target_col not in df.columns:
                    msg = f"Selected target '{target_col}' does not exist."
                    checks.append({"rule": "Target Compatibility", "status": "fail", "detail": msg})
                    reasons.append(msg)
                else:
                    n_cls = int(df[target_col].dropna().nunique())
                    min_cls_count = int(df[target_col].dropna().value_counts().min()) if n_cls > 0 else 0
                    if n_cls < 2:
                        msg = f"Target '{target_col}' has fewer than 2 classes."
                        checks.append({"rule": "Target Compatibility", "status": "fail", "detail": msg})
                        reasons.append(msg)
                    elif n_cls > 25:
                        msg = f"Target '{target_col}' has {n_cls} unique values (too many for classification). Use a Regression model if it is numeric."
                        checks.append({"rule": "Target Compatibility", "status": "fail", "detail": msg})
                        reasons.append(msg)
                    elif min_cls_count < 2:
                        msg = f"Target '{target_col}' has a class with only 1 sample, making stratified train/test splitting impossible."
                        checks.append({"rule": "Target Compatibility", "status": "fail", "detail": msg})
                        reasons.append(msg)
                    else:
                        checks.append({"rule": "Target Compatibility", "status": "pass", "detail": f"Target '{target_col}' has {n_cls} valid classes."})
            else:
                checks.append({"rule": "Target Compatibility", "status": "pass", "detail": f"{len(candidates)} categorical target candidate(s) available."})

        # Ensure at least 1 feature remains besides target (for tabular supervised models)
        if contract.get("min_total_features", 0) > 0 and not contract.get("requires_text_col"):
            target_col = cfg.get("target_col")
            pool = cfg.get("feature_cols") or [c for c in usable_all if c not in profile["datetime_cols"]]
            remaining = [c for c in pool if c != target_col]
            if len(remaining) < contract["min_total_features"]:
                msg = "Not enough predictor columns remain once the target column is excluded."
                checks.append({"rule": "Predictor Availability", "status": "fail", "detail": msg})
                reasons.append(msg)

    # 11. Non-negative feature requirement (MultinomialNB, NMF)
    if contract.get("requires_non_negative_features"):
        target_col = cfg.get("target_col")
        selected_feats = cfg.get("feature_cols") or [c for c in usable_numeric if c != target_col]
        neg_cols = [
            c for c in selected_feats
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and df[c].dropna().min() < 0
        ]
        if neg_cols:
            msg = (
                f"This model requires strictly non-negative (>= 0) numeric features, "
                f"but negative values were found in: {', '.join(neg_cols[:5])}."
            )
            checks.append({"rule": "Non-Negative Features", "status": "fail", "detail": msg})
            reasons.append(msg)
        else:
            checks.append({"rule": "Non-Negative Features", "status": "pass", "detail": "All numeric features are >= 0."})

    # 12. Leakage Guard check when target & features are configured
    if contract.get("requires_target") and cfg.get("target_col") in df.columns:
        tcol = cfg["target_col"]
        if profile["duplicate_rows"] > 0:
            leakage_alerts.append(
                f"{profile['duplicate_rows']} duplicate rows detected — Leakage Guard recommends deduplicating before finalizing production metrics."
            )
        feats = cfg.get("feature_cols") or [c for c in usable_all if c != tcol]
        used_ids = [c for c in feats if c in profile["id_like_cols"]]
        if used_ids:
            leakage_alerts.append(
                f"ID-like column(s) selected as features ({', '.join(used_ids)}): risk of memorization / leakage."
            )
        if pd.api.types.is_numeric_dtype(df[tcol]):
            for fcol in feats:
                if fcol in profile["numeric_cols"] and fcol != tcol:
                    pair = df[[fcol, tcol]].dropna()
                    if len(pair) >= 5 and pair[fcol].std() > 0 and pair[tcol].std() > 0:
                        corr = abs(float(pair[fcol].corr(pair[tcol])))
                        if corr > 0.985:
                            leakage_alerts.append(
                                f"Potential Target Leakage: feature '{fcol}' has |r| = {corr:.4f} with target '{tcol}'. Verify it is known at prediction time."
                            )

    if profile["overall_missing_pct"] > 0 and not reasons:
        warnings.append(
            f"Dataset has {profile['overall_missing_pct']}% missing values — handled automatically inside training folds (Leakage-Guarded imputation)."
        )

    compatible = len(reasons) == 0
    return {
        "model_id": model_id,
        "model_name": model["name"],
        "category": model["category"],
        "compatible": compatible,
        "status": "ready" if compatible else "incompatible",
        "reasons": reasons,
        "warnings": warnings,
        "checks": checks,
        "leakage_alerts": leakage_alerts,
        "resolved_config": cfg,
    }


def scan_global_eligibility(df: pd.DataFrame, profile: Dict[str, Any]) -> Dict[str, Any]:
    """Answer: 'Can this dataset be applied to ANY data model at all?' and map eligibility across all 11 classifications."""
    per_model: Dict[str, Dict[str, Any]] = {}
    ready_models: List[str] = []
    by_category: Dict[str, Dict[str, Any]] = {}

    for cat in MODEL_CATEGORIES:
        by_category[cat["id"]] = {
            "category_id": cat["id"],
            "category_name": cat["name"],
            "short_name": cat["short_name"],
            "total": 0,
            "compatible": 0,
            "incompatible": 0,
        }

    for model in MODELS:
        res = validate_model_compatibility(df, profile, model["id"])
        per_model[model["id"]] = res
        cat_stat = by_category[model["category"]]
        cat_stat["total"] += 1
        if res["compatible"]:
            cat_stat["compatible"] += 1
            ready_models.append(model["id"])
        else:
            cat_stat["incompatible"] += 1

    # Recommend ready alternatives for incompatible models: same classification first
    # (closest to what the user was trying to do), then the rest of the catalog
    for mid, res in per_model.items():
        if not res["compatible"]:
            own_cat = MODELS_BY_ID[mid]["category"]
            ranked = [rm for rm in ready_models if MODELS_BY_ID[rm]["category"] == own_cat] + [
                rm for rm in ready_models if MODELS_BY_ID[rm]["category"] != own_cat
            ]
            res["recommended_alternatives"] = [
                {"id": rm, "name": MODELS_BY_ID[rm]["name"], "category": CATEGORIES_BY_ID[MODELS_BY_ID[rm]["category"]]["short_name"]}
                for rm in ranked[:4]
            ]

    can_apply_any = len(ready_models) > 0
    if can_apply_any:
        eligible_cats = sum(1 for c in by_category.values() if c["compatible"] > 0)
        verdict = (
            f"Dataset is valid and immediately compatible with {len(ready_models)} of {len(MODELS)} models "
            f"across {eligible_cats} classifications."
        )
    else:
        verdict = (
            "Dataset cannot be applied to any data model in its current form. "
            "Review the minimum row, column type, and structure requirements below."
        )

    return {
        "can_apply_to_any_model": can_apply_any,
        "compatible_count": len(ready_models),
        "total_models": len(MODELS),
        "verdict": verdict,
        "category_summary": list(by_category.values()),
        "models": per_model,
    }
