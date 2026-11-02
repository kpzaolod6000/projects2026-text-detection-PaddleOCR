"""
interpret_fua.py
Parses PaddleOCR markdown output from a FUA (Formato Único de Atención)
medical form and returns a structured Python dictionary.

PaddleOCR markdown format uses:
  - ![](page=N,bbox=[x0,y0,x1,y1])  → image/figure region
  - <table>...</table>               → detected tables (HTML)
  - plain text                       → free-text blocks
"""

import re
from html.parser import HTMLParser
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# 1. Lightweight HTML-table → list-of-rows parser
# ---------------------------------------------------------------------------

class _TableParser(HTMLParser):
    """Converts an HTML table string into a list of row dicts."""

    def __init__(self):
        super().__init__()
        self._rows: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell: list[str] = []
        self._in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._current_row = []
        elif tag in ("td", "th"):
            self._current_cell = []
            self._in_cell = True

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self._current_row.append("".join(self._current_cell).strip())
            self._in_cell = False
        elif tag == "tr":
            if self._current_row:
                self._rows.append(self._current_row)

    def handle_data(self, data):
        if self._in_cell:
            self._current_cell.append(data)

    def parse(self, html: str) -> list[list[str]]:
        self.feed(html)
        return self._rows


def _parse_table(html: str) -> list[list[str]]:
    return _TableParser().parse(html)


# ---------------------------------------------------------------------------
# 2. BBox / image reference
# ---------------------------------------------------------------------------

@dataclass
class ImageRegion:
    page: int
    bbox: tuple[int, int, int, int]   # x0, y0, x1, y1

    @property
    def width(self):  return self.bbox[2] - self.bbox[0]

    @property
    def height(self): return self.bbox[3] - self.bbox[1]


_IMG_RE = re.compile(
    r"!\[\]\(page=(\d+),bbox=\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\)"
)

def _extract_images(text: str) -> list[ImageRegion]:
    return [
        ImageRegion(page=int(m[1]),
                    bbox=(int(m[2]), int(m[3]), int(m[4]), int(m[5])))
        for m in _IMG_RE.finditer(text)
    ]


# ---------------------------------------------------------------------------
# 3. Segment the markdown into typed blocks
# ---------------------------------------------------------------------------

@dataclass
class Block:
    kind: str          # "image" | "table" | "text"
    raw: str
    parsed: Any = None


_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_DIV_RE   = re.compile(r"<div\b[^>]*>.*?</div>",   re.DOTALL | re.IGNORECASE)


def _segment(markdown: str) -> list[Block]:
    """Split markdown into image-ref, table, div, and plain-text blocks."""
    blocks: list[Block] = []

    # Merge table + div patterns for a single split pass
    combined = re.compile(
        r"(!\[\]\(page=\d+,bbox=\[\d+,\s*\d+,\s*\d+,\s*\d+\]\)"
        r"|<table\b[^>]*>.*?</table>"
        r"|<div\b[^>]*>.*?</div>)",
        re.DOTALL | re.IGNORECASE,
    )

    pos = 0
    for m in combined.finditer(markdown):
        # plain text before this match
        if m.start() > pos:
            chunk = markdown[pos:m.start()].strip()
            if chunk:
                blocks.append(Block(kind="text", raw=chunk))

        chunk = m.group(0)
        if chunk.startswith("!"):
            img_m = _IMG_RE.match(chunk)
            region = ImageRegion(
                page=int(img_m[1]),
                bbox=(int(img_m[2]), int(img_m[3]),
                      int(img_m[4]), int(img_m[5])),
            )
            blocks.append(Block(kind="image", raw=chunk, parsed=region))
        elif chunk.lower().startswith("<table"):
            rows = _parse_table(chunk)
            blocks.append(Block(kind="table", raw=chunk, parsed=rows))
        else:  # <div>
            inner = re.sub(r"<[^>]+>", "", chunk).strip()
            blocks.append(Block(kind="text", raw=chunk, parsed=inner))

        pos = m.end()

    # trailing text
    if pos < len(markdown):
        chunk = markdown[pos:].strip()
        if chunk:
            blocks.append(Block(kind="text", raw=chunk))

    return blocks


# ---------------------------------------------------------------------------
# 4. Domain-specific interpreters for each FUA table
# ---------------------------------------------------------------------------

_VACCINES = [
    "BCG", "DPT", "APO", "ASA", "SPR", "SR", "HVB",
    "INFLUENZA", "PAROTIDITIS", "RUBEOLA", "ROTAVIRUS",
    "DT ADULTO(N°DOSIS)", "IPV", "PENTAVALENTE",
    "ANTIAMARILICA", "ANTINEUMOC", "ANTITETANICA",
    "COMPLETAS PARA LA EDAD", "VPH", "VARICELA",
]


def _interpret_patient_table(rows: list[list[str]]) -> dict:
    """
    Table 1 – Patient category & basic clinical fields.
    Expected layout (colspan/rowspan collapsed by the parser):
      row 0  : header (patient categories)
      row 1  : CRED N°  | value | PAB (cm) | value
      row 2  : R.N. PREMATURO | SI | TAP/EEDP o TEPSI | SI
      row 3  :               | NO |                   | NO
      ...
    """
    data: dict[str, Any] = {}
    for row in rows:
        flat = [c.strip() for c in row if c.strip()]
        text = " ".join(flat).upper()

        if "CRED" in text:
            # locate PAB value
            for i, cell in enumerate(row):
                if "PAB" in cell.upper() and i + 1 < len(row):
                    data["PAB_cm"] = row[i + 1].strip() or None
                if "CRED" in cell.upper() and i + 1 < len(row):
                    data["CRED_numero"] = row[i + 1].strip() or None

        if "PREMATURO" in text:
            # next non-empty cell is SI/NO
            vals = [c for c in row if c.strip()]
            data["RN_prematuro"] = vals[1] if len(vals) > 1 else None

        if "BAJO PESO" in text:
            vals = [c for c in row if c.strip()]
            data["bajo_peso_nacer"] = vals[1] if len(vals) > 1 else None

        if "CONGENITA" in text or "SECUELA" in text:
            vals = [c for c in row if c.strip()]
            data["enfermedad_congenita_secuela"] = vals[1] if len(vals) > 1 else None

        if "TAP" in text or "EEDP" in text or "TEPSI" in text:
            vals = [c for c in row if c.strip()]
            data["TAP_EEDP_TEPSI"] = vals[-1] if vals else None

        if "CONSEJERIA NUTRICIONAL" in text:
            vals = [c for c in row if c.strip()]
            data["consejeria_nutricional"] = vals[1] if len(vals) > 1 else None

        if "CONSEJERIA INTEGRAL" in text:
            vals = [c for c in row if c.strip()]
            data["consejeria_integral"] = vals[1] if len(vals) > 1 else None

        if "IMC" in text:
            for i, cell in enumerate(row):
                if "IMC" in cell.upper() and i + 1 < len(row):
                    data["IMC_kg_m2"] = row[i + 1].strip() or None

        if "FAMILIARES" in text or "CASA MATERNA" in text:
            vals = [c for c in row if c.strip()]
            data["familiares_gest_puerp_casa_materna"] = vals[1] if len(vals) > 1 else None

    return data


def _interpret_vaccine_table(rows: list[list[str]]) -> dict:
    """
    Table 2 – Vaccination record.
    Rows have 7 columns: name | val | name | val | name | SI | NO (or colspan)
    The last data row has a footnote block.
    """
    vaccines: dict[str, Any] = {}
    riesgo_hvb: list[str] = []

    for row in rows:
        flat = " ".join(c.strip() for c in row)
        # footnote rows
        if "GRUPO DE RIESGO" in flat.upper():
            # collect risk group description
            riesgo_hvb.append(flat.strip())
            continue

        # normal vaccine rows: pairs of (name, value) across columns
        cells = [c.strip() for c in row]
        # columns come in triplets: [name, val, name, val, name, SI/val, NO/val]
        pairs = []
        i = 0
        while i < len(cells) - 1:
            name = cells[i]
            val  = cells[i + 1]
            if name:
                pairs.append((name, val))
            i += 2

        for name, val in pairs:
            name_up = name.upper()
            if any(v in name_up for v in _VACCINES) or name_up in _VACCINES:
                vaccines[name] = val if val else None
            elif "COMPLETAS" in name_up:
                vaccines["completas_para_edad"] = val if val else None

    return {
        "vacunas": vaccines,
        "grupo_riesgo_HVB": " ".join(riesgo_hvb) if riesgo_hvb else None,
    }


def _interpret_diagnostics_table(rows: list[list[str]]) -> list[dict]:
    """
    Table 3 – Diagnósticos (up to 5 rows).
    Columns: N° | DESCRIPCIÓN | INGRESO(TIPO_DX P/D, CIE-10) | EGRESO(TIPO_DX D/R, CIE-10)
    """
    diagnostics: list[dict] = []
    for row in rows:
        cells = [c.strip() for c in row]
        # skip header rows (non-numeric first cell)
        if not cells or not cells[0].isdigit():
            continue
        n         = cells[0]
        desc      = cells[1] if len(cells) > 1 else ""
        # ingreso type: P, D, R
        ing_p     = cells[2] if len(cells) > 2 else ""
        ing_d     = cells[3] if len(cells) > 3 else ""
        ing_r     = cells[4] if len(cells) > 4 else ""
        cie10_in  = cells[5] if len(cells) > 5 else ""
        # egreso type: D, R
        eg_d      = cells[6] if len(cells) > 6 else ""
        eg_r      = cells[7] if len(cells) > 7 else ""
        cie10_eg  = cells[8] if len(cells) > 8 else ""

        diagnostics.append({
            "numero": int(n),
            "descripcion": desc or None,
            "ingreso": {
                "tipo": _first(ing_p, ing_d, ing_r),
                "CIE10": cie10_in or None,
            },
            "egreso": {
                "tipo": _first(eg_d, eg_r),
                "CIE10": cie10_eg or None,
            },
        })
    return diagnostics


def _first(*vals: str) -> str | None:
    """Return first non-empty value."""
    for v in vals:
        if v and v not in (".", ""):
            return v
    return None


# ---------------------------------------------------------------------------
# 5. Main interpreter
# ---------------------------------------------------------------------------

# Known section headings inside <div align="center">
_SECTION_LABELS = {
    "DIAGNOSTICOS": "diagnosticos",
    "APELLIDOS Y NOMBRES DEL RESPONSABLE DE LA ATENCIÓN": "responsable_atencion",
}

TABLE_INTERPRETERS = [
    _interpret_patient_table,
    _interpret_vaccine_table,
]


def interpret(markdown: str) -> dict:
    """
    Parse PaddleOCR markdown output for a FUA form page and return a
    structured dictionary with the extracted fields.

    Parameters
    ----------
    markdown : str
        Raw markdown string produced by PaddleOCR (mix of image refs,
        HTML tables, and plain text).

    Returns
    -------
    dict with keys:
        images          – list of ImageRegion bounding boxes found
        patient_info    – fields from the patient/clinical table
        vacunas         – vaccination data
        grupo_riesgo_HVB
        diagnosticos    – list of diagnosis records
        texto_libre     – any free-text blocks not mapped to a section
    """
    blocks = _segment(markdown)

    result: dict[str, Any] = {
        "images": [],
        "patient_info": {},
        "vacunas": {},
        "grupo_riesgo_HVB": None,
        "diagnosticos": [],
        "texto_libre": [],
    }

    table_index = 0          # which domain table we're processing
    pending_section = None   # text label seen just before a table

    for block in blocks:
        if block.kind == "image":
            result["images"].append(block.parsed)

        elif block.kind == "text":
            label = (block.parsed or block.raw).strip().upper()
            # check if this is a known section heading
            for key, dest in _SECTION_LABELS.items():
                if key in label:
                    pending_section = dest
                    break
            else:
                result["texto_libre"].append(block.parsed or block.raw)

        elif block.kind == "table":
            rows: list[list[str]] = block.parsed

            if pending_section == "diagnosticos":
                result["diagnosticos"] = _interpret_diagnostics_table(rows)
                pending_section = None

            elif table_index == 0:
                result["patient_info"] = _interpret_patient_table(rows)
                table_index += 1

            elif table_index == 1:
                vac = _interpret_vaccine_table(rows)
                result["vacunas"] = vac["vacunas"]
                result["grupo_riesgo_HVB"] = vac["grupo_riesgo_HVB"]
                table_index += 1

            else:
                # unexpected extra table — store raw rows
                result.setdefault("tablas_extras", []).append(rows)

    return result


# ---------------------------------------------------------------------------
# 6. CLI / demo
# ---------------------------------------------------------------------------

FUA_SAMPLE = r"""
![](page=0,bbox=[93, 27, 1707, 1457]) ![](page=0,bbox=[337, 1603, 539, 1879]) <table border="1"><tr><td colspan="4">GESTANTE / RN / NIÑO / ADOLESCENTE / JOVEN / ADULTO / ADULTO MAYOR</td></tr><tr><td>CRED N°</td><td></td><td>PAB (cm)</td><td>89</td></tr><tr><td rowspan="2">R.N. PREMATURO</td><td>SI</td><td rowspan="2">TAP / EEDP o TEPSI</td><td>SI</td></tr><tr><td>NO</td><td>NO</td></tr><tr><td rowspan="2">BAJO PESO AL NACER</td><td>SI</td><td rowspan="2">CONSEJERIA NUTRICIONAL</td><td>SI</td></tr><tr><td>NO</td><td>NO</td></tr><tr><td rowspan="2">ENFER. CONGENITA/ SECUELA AL NACER</td><td>SI</td><td rowspan="2">CONSEJERIA INTEGRAL</td><td>SI</td></tr><tr><td>NO</td><td>NO</td></tr><tr><td>N* FAMILIARES GEST/PUERP. CASA MATERNA</td><td></td><td>IMC (Kg/m2)</td><td></td></tr></table> ![](page=0,bbox=[957, 1581, 1188, 1879]) <table border="1"><tr><td>BCG</td><td></td><td>INFLUENZA</td><td></td><td>ANTIAMARILICA</td><td colspan="2"></td></tr><tr><td>DPT</td><td></td><td>PAROTIDITIS</td><td></td><td>ANTINEUMOC</td><td colspan="2"></td></tr><tr><td>APO</td><td></td><td>RUBEOLA</td><td></td><td>ANTITETANICA</td><td colspan="2"></td></tr><tr><td>ASA</td><td></td><td>ROTAVIRUS</td><td></td><td>COMPLETAS PARA LA EDAD</td><td>SI</td><td>NO</td></tr><tr><td>SPR</td><td></td><td>DT ADULTO(N°DOSIS)</td><td></td><td>VPH</td><td colspan="2"></td></tr><tr><td>SR</td><td></td><td>IPV</td><td></td><td>VARICELA</td><td colspan="2"></td></tr><tr><td>HVB</td><td></td><td>PENTAVALENTE</td><td></td><td></td><td colspan="2"></td></tr><tr><td colspan="3">*Grupo de Riesgo HVB</td><td colspan="4"></td></tr><tr><td colspan="7">*GRUPO DE RIESGO HVB1. TRABAJADORES DE SALUD2. TRABAJADORES SEXUALES3. HSH4. PRIVADOS DE LIBERTAD5. FF.AA.8. POLICIA NACIONAL7. ESTUDIANTES DE SALUD8. POLITRANSFUNDIDOS9. DROGO DEPENDIENTES</td></tr></table> <div align="center"> DIAGNOSTICOS </div> <table border="1"><tr><td rowspan="2">N°</td><td rowspan="2">DESCRIPCIÓN</td><td colspan="4">INGRESO</td><td colspan="3">EGRESO</td></tr><tr><td colspan="2">TIPO DE DX</td><td colspan="2">CIE-10</td><td colspan="2">TIPO DE DX</td><td colspan="2">CIE-10</td></tr><tr><td>1</td><td></td><td>P</td><td>D</td><td>R</td><td>.</td><td>D</td><td>R</td><td>.</td><td></td></tr><tr><td>2</td><td></td><td>P</td><td>D</td><td>R</td><td>.</td><td>D</td><td>R</td><td>.</td><td></td></tr><tr><td>3</td><td></td><td>P</td><td>D</td><td>R</td><td>.</td><td>D</td><td>R</td><td>.</td><td></td></tr><tr><td>4</td><td></td><td>P</td><td>D</td><td>R</td><td>.</td><td>D</td><td>R</td><td>.</td><td></td></tr><tr><td>5</td><td></td><td>P</td><td>D</td><td>R</td><td>.</td><td>D</td><td>R</td><td>.</td><td></td></tr></table> <div align="center"> APELLIDOS Y NOMBRES DEL RESPONSABLE DE LA ATENCIÓN </div> ![](page=0,bbox=[813, 2418, 873, 2490]) ![](page=0,bbox=[1506, 2309, 1721, 2536])
"""


if __name__ == "__main__":
    import json

    data = interpret(FUA_SAMPLE)

    # Pretty-print – convert ImageRegion to dict for JSON serialisation
    def _default(obj):
        if isinstance(obj, ImageRegion):
            return {"page": obj.page, "bbox": list(obj.bbox),
                    "width": obj.width, "height": obj.height}
        raise TypeError(f"Not serialisable: {type(obj)}")

    print(json.dumps(data, indent=2, ensure_ascii=False, default=_default))
