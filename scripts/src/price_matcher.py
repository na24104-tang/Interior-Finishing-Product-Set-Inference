from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

PRICE_COLUMNS = {
    "构件类别": "PriceCategory",
    "产品名称": "ProductName",
    "Uniclass编码": "PrCode",
    "单价品名代码": "PriceItemCode",
    "单价品名": "PriceItemName",
    "规格": "Specification",
    "单位": "OriginalUnit",
    "单价": "UnitPrice",
}

AUTO_MATCHED = "Auto Matched"
MANUAL_SELECTION_REQUIRED = "Manual Selection Required"
SELECTED_BY_USER = "Selected by User"
NO_MATCH = "No Match"
UNKNOWN_UNIT_CODE = "UNKNOWN_UNIT_CODE"
UNKNOWN_UNIT = "UNKNOWN_UNIT"


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _normalize_unit(value: Any) -> tuple[str, str]:
    original = _text(value)
    if not original:
        return "", UNKNOWN_UNIT

    normalized = unicodedata.normalize("NFKC", original).strip()
    compact = re.sub(r"\s+", "", normalized).lower()

    if re.fullmatch(r"\d+", compact):
        return original, UNKNOWN_UNIT_CODE
    if compact in {"m3", "m^3", "m³", "㎥"}:
        return original, "m³"
    if compact in {"m2", "m^2", "m²", "㎡"}:
        return original, "m²"
    if compact in {"m", "meter", "metre"}:
        return original, "m"
    if compact in {"kg", "㎏"}:
        return original, "kg"
    if compact in {"t", "ton", "tonne"}:
        return original, "t"
    if compact in {"個", "个", "箇所", "ヶ所", "ケ所", "か所", "pcs", "piece", "count"}:
        return original, "count"
    return original, UNKNOWN_UNIT


def _price_row_id(sheet: str, excel_row_number: int) -> str:
    return f"{sheet}:{excel_row_number}"


def load_price_book(path: str | Path) -> pd.DataFrame:
    workbook = Path(path)
    if not workbook.exists():
        return pd.DataFrame(columns=[*PRICE_COLUMNS.values(), "Sheet", "PriceRowId", "NormalizedUnit", "UnitStatus"])

    frames: list[pd.DataFrame] = []
    for sheet_name in pd.ExcelFile(workbook).sheet_names:
        raw = pd.read_excel(workbook, sheet_name=sheet_name, dtype=object)
        # Accept the supplied public workbook and the original private schema.
        public_columns = {
            "Object category": "PriceCategory", "Product name": "ProductName",
            "Uniclass code": "PrCode", "Unit price name": "PriceItemName",
            "Specification": "Specification", "Units": "OriginalUnit",
            "Unit": "OriginalUnit", "Unit price": "UnitPrice",
        }
        raw = raw.rename(columns={**PRICE_COLUMNS, **public_columns})
        if "PriceItemCode" not in raw:
            # The public schema omits billing-item codes; never invent them.
            raw["PriceItemCode"] = ""
        missing = [column for column in PRICE_COLUMNS.values() if column not in raw.columns]
        if missing:
            raise ValueError(f"Sheet {sheet_name} is missing required columns: {', '.join(missing)}")

        frame = raw.rename(columns=PRICE_COLUMNS).copy()
        frame = frame.reindex(columns=list(PRICE_COLUMNS.values()))
        not_blank = (
            frame["PriceCategory"].map(_text).ne("")
            | frame["ProductName"].map(_text).ne("")
            | frame["PrCode"].map(_text).ne("")
            | pd.to_numeric(frame["UnitPrice"], errors="coerce").notna()
        )
        frame = frame.loc[not_blank].copy()
        frame["Sheet"] = sheet_name
        frame["PriceRowId"] = [_price_row_id(sheet_name, int(idx) + 2) for idx in frame.index]
        unit_pairs = frame["OriginalUnit"].map(_normalize_unit)
        frame["OriginalUnit"] = unit_pairs.map(lambda pair: pair[0])
        frame["NormalizedUnit"] = unit_pairs.map(lambda pair: pair[1])
        frame["UnitStatus"] = frame["NormalizedUnit"].map(
            lambda unit: "Known" if unit in {"m³", "m²", "m", "count", "kg", "t"} else unit
        )
        frame["PrCode"] = frame["PrCode"].map(_text)
        frame["ProductName"] = frame["ProductName"].map(_text)
        frame["PriceCategory"] = frame["PriceCategory"].map(_text)
        frame["PriceItemName"] = frame["PriceItemName"].map(_text)
        frame["Specification"] = frame["Specification"].map(_text)
        frame["PriceItemCode"] = frame["PriceItemCode"].map(_text)
        frame["UnitPrice"] = pd.to_numeric(frame["UnitPrice"], errors="coerce")
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=[*PRICE_COLUMNS.values(), "Sheet", "PriceRowId", "NormalizedUnit", "UnitStatus"])
    return pd.concat(frames, ignore_index=True)


def unit_inventory(price_book: pd.DataFrame) -> pd.DataFrame:
    if price_book.empty:
        return pd.DataFrame(columns=["OriginalUnit", "NormalizedUnit", "UnitStatus", "Count"])
    return (
        price_book.groupby(["OriginalUnit", "NormalizedUnit", "UnitStatus"], dropna=False)
        .size()
        .reset_index(name="Count")
        .sort_values(["UnitStatus", "OriginalUnit"], kind="stable")
    )


def pr_match_inventory(price_book: pd.DataFrame) -> pd.DataFrame:
    if price_book.empty:
        return pd.DataFrame(columns=["PrCode", "CandidateCount", "DefaultMatchingStatus"])
    counts = price_book.groupby("PrCode", dropna=False).size().reset_index(name="CandidateCount")
    counts["DefaultMatchingStatus"] = counts["CandidateCount"].map(
        lambda count: AUTO_MATCHED if count == 1 else MANUAL_SELECTION_REQUIRED
    )
    return counts.sort_values(["CandidateCount", "PrCode"], ascending=[False, True], kind="stable")


def expected_sheet_for_context(context: dict[str, Any]) -> str | None:
    if context.get("ObjectKind") == "Space":
        return "内装构件"
    if context.get("ObjectKind") == "Element":
        return "独立构件"
    return None


def price_candidates(price_book: pd.DataFrame, pr_code: str, context: dict[str, Any] | None = None) -> pd.DataFrame:
    if price_book.empty or not pr_code:
        return price_book.iloc[0:0].copy()

    candidates = price_book.loc[price_book["PrCode"].eq(pr_code)].copy()
    if candidates.empty:
        return candidates

    context = context or {}
    expected_sheet = expected_sheet_for_context(context)
    if expected_sheet and "Sheet" in candidates:
        sheet_filtered = candidates.loc[candidates["Sheet"].eq(expected_sheet)].copy()
        candidates = sheet_filtered
    # The same Pr may occur in ceiling, floor and wall schedules with different prices.
    # E external validation requires an exact finishing-category match, without fallback.
    category = {"Ceiling": "天井", "Floor": "床", "SkirtingBoard": "巾木", "WallCovering": "内壁"}.get(context.get("ProductCategory"))
    if category:
        candidates = candidates.loc[candidates["PriceCategory"].eq(category)].copy()

    return candidates.reset_index(drop=True)


def matching_status(candidates: pd.DataFrame, selected_price_row_id: str | None = None) -> str:
    if candidates.empty:
        return NO_MATCH
    if selected_price_row_id and selected_price_row_id in set(candidates["PriceRowId"].astype(str)):
        return SELECTED_BY_USER
    if len(candidates) == 1:
        return AUTO_MATCHED
    return MANUAL_SELECTION_REQUIRED


def selected_price_item(candidates: pd.DataFrame, selected_price_row_id: str | None = None) -> pd.Series | None:
    if candidates.empty:
        return None
    if selected_price_row_id:
        selected = candidates.loc[candidates["PriceRowId"].astype(str).eq(str(selected_price_row_id))]
        if not selected.empty:
            return selected.iloc[0]
    if len(candidates) == 1:
        return candidates.iloc[0]
    return None
