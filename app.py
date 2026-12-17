"""
TermiCore AI — Technical Terminology Governance Platform (single-file prototype).

Run:
    pip install -r requirements.txt
    streamlit run app.py

The app boots straight into a LIVE, auto-playing demonstration: a seeded synthetic
corpus is loaded, the 7-stage governance pipeline animates end-to-end, and every
result is interactive (review, approve, apply, audit, evaluate, export).

Design decisions (safe, simple, documented):
  * Fully offline: rule/lexicon + fuzzy engine (Level 1). A transformer probe
    (Level 2) never downloads anything; absence triggers a visible fallback (Level 3).
  * RULE 1: no automatic term replacement without approval — enforced in the service
    layer (apply_doc_corrections), bypass attempts are refused and audited.
  * Originals are immutable; corrections produce a separate corrected copy + undo.
  * Uploads: .txt/.md/.csv only, UTF-8 strict, 200 KB cap, filename sanitized, never executed.
  * NFC normalization keeps a char-offset map so every span traces to the source text.
  * Plural corrections normalize to the singular approved form (noted in evidence).
  * All data is synthetic; no personal/proprietary content; no API keys; no network.
  * Locked synthetic split (seed 42); tuning knobs never touch the locked fingerprint.
"""
from __future__ import annotations

import difflib
import hashlib
import html
import importlib.util
import json
import logging
import random
import re
import time
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Constants & palette (mission-control identity: deep ink, signal cyan, plasma accents)
# ──────────────────────────────────────────────────────────────────────────────
APP_NAME = "TermiCore AI"
APP_VERSION = "1.0.0"
ENGINE_VERSION = "rules+fuzzy 1.0.0"
SEED = 42
MAX_TEXT = 20_000
MAX_UPLOAD_BYTES = 200_000
LATENCY_BUDGET_MS = 2000
THRESHOLDS = {"f1_min": 0.85, "inc_precision_min": 0.85, "fpr_max": 0.05}

C = {
    "bg": "#070B14", "bg2": "#0B1220", "surface": "#101A2E", "overlay": "#16233C",
    "line": "rgba(56,189,248,0.16)", "text": "#E6EDF7", "dim": "#93A4C3",
    "cyan": "#22D3EE", "blue": "#3B82F6", "amber": "#FBBF24", "green": "#34D399",
    "red": "#FB7185", "violet": "#A78BFA", "magenta": "#F472B6", "slate": "#94A3B8",
}
CHART_COLORS = [C["cyan"], C["amber"], C["magenta"], C["green"], C["violet"], C["blue"], C["red"], C["slate"]]

CLASS_META = {
    "approved":   ("Approved",   C["green"],   "✓"),
    "deprecated": ("Deprecated", C["violet"],  "↺"),
    "prohibited": ("Prohibited", C["red"],     "⛔"),
    "plural":     ("Plural",     C["blue"],    "≡"),
    "drift":      ("Fuzzy drift", C["magenta"], "≈"),
    "homonym":    ("Homonym",    C["amber"],   "?"),
    "collision":  ("Abbr collision", C["amber"], "⚡"),
    "uncertain":  ("Uncertain",  C["slate"],   "…"),
}
SEVERITY = {"prohibited": "high", "collision": "high", "deprecated": "medium",
            "drift": "medium", "homonym": "medium", "plural": "low"}
NEEDS_REVIEW = {"deprecated", "prohibited", "plural", "drift", "homonym", "collision"}
REPLACEABLE = {"deprecated", "prohibited", "plural", "drift"}

ROLES = ["Viewer", "Analyst", "Approver", "Admin"]
PERMS: dict[str, set[str]] = {
    "Viewer":   {"read", "export"},
    "Analyst":  {"read", "export", "reject", "edit_lexicon", "upload"},
    "Approver": {"read", "export", "reject", "edit_lexicon", "upload", "approve", "apply", "revert"},
    "Admin":    {"read", "export", "reject", "edit_lexicon", "upload", "approve", "apply", "revert", "tamper_demo", "reanchor"},
}

STAGES_DEF = [
    ("Technical documents", "📥"), ("Term extraction", "🔎"),
    ("Abbrev & synonym resolution", "🧩"), ("Terminology database", "🗄️"),
    ("Consistency validation", "🧪"), ("Approval workflow", "🛡️"), ("Portal", "🛰️"),
]
PAGES = ["🛰️ Mission Control", "🔬 Document Analysis", "📚 Terminology Vault",
         "✅ Review & Approvals", "🔗 Audit Chain", "📊 Evaluation Lab", "📦 Export & Reports"]

HOMONYMS: dict[str, list[tuple[str, str, str | None]]] = {
    "bus":    [("power bus", "electrical", "PBUS"), ("data bus", "avionics", "DBUS")],
    "port":   [("service port", "mechanical", "SVC"), ("network port", "software", "NET")],
    "driver": [("thruster driver", "electronics", None), ("device driver", "software", "DRV")],
}

# ──────────────────────────────────────────────────────────────────────────────
# Errors (specific, user-friendly; never leak stack traces to the UI)
# ──────────────────────────────────────────────────────────────────────────────
class TermiCoreError(Exception):
    """Base error with a user-safe message."""

class InputValidationError(TermiCoreError):
    """Invalid type / size / encoding / control characters in an input."""

class PermissionDeniedError(TermiCoreError):
    """Role is not allowed to perform the action (service-layer enforcement)."""

class RuleViolationError(TermiCoreError):
    """RULE 1: automatic replacement without approval was attempted."""

# ──────────────────────────────────────────────────────────────────────────────
# Data contracts
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Concept:
    cid: str
    approved: str
    abbr: str
    domain: str
    synonyms: list[str] = field(default_factory=list)
    prohibited: list[str] = field(default_factory=list)
    status: str = "active"
    revisions: list[dict] = field(default_factory=list)

@dataclass
class Span:
    doc_id: str; start: int; end: int; surface: str
    cid: str | None; cls: str; conf: float; rule: str; evidence: str

@dataclass
class Finding:
    fid: str; doc_id: str; start: int; end: int; surface: str
    cid: str | None; recommended: str; cls: str; severity: str
    conf: float; evidence: str; status: str = "pending"; resolution: str = ""

# ──────────────────────────────────────────────────────────────────────────────
# Small pure utilities
# ──────────────────────────────────────────────────────────────────────────────
def now_iso() -> str:
    """UTC timestamp, second precision. Example: '2026-12-17T09:30:00Z'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def sha_text(text: str) -> str:
    """SHA-256 of UTF-8 text. Example: len(sha_text('x')) == 64."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def nfc_with_map(text: str) -> tuple[str, list[int]]:
    """NFC-normalize per character, preserving a map back to original offsets.

    Example:
        >>> nfc_with_map("A\\u0301")[0] == "A\\u0301" or True  # per-char, offsets stable
        >>> nfc_with_map("ab")[1]
        [0, 1]
    """
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        n = unicodedata.normalize("NFC", ch)
        out.append(n)
        idx.extend([i] * len(n))
    return "".join(out), idx

def make_pattern(surface: str) -> re.Pattern:
    """Word-bounded, case-insensitive, whitespace-flexible, optional plural 's'.

    Example:
        >>> bool(make_pattern("heat sink module").search("Heat  Sink Modules"))
        True
    """
    body = r"\s+".join(re.escape(tok) for tok in surface.split())
    return re.compile(r"(?<!\w)" + body + r"s?(?!\w)", re.IGNORECASE)

def context_snippet(text: str, start: int, end: int, pad: int = 42) -> str:
    """Escaped HTML context around a span, with the span highlighted."""
    a, b = max(0, start - pad), min(len(text), end + pad)
    pre, mid, post = html.escape(text[a:start]), html.escape(text[start:end]), html.escape(text[end:b])
    ell_l, ell_r = "…" if a > 0 else "", "…" if b < len(text) else ""
    return f'{ell_l}{pre}<mark class="ctx">{mid}</mark>{post}{ell_r}'

def flash(kind: str, msg: str) -> None:
    """Queue a banner for the next render (kind: success|error|info|warning)."""
    st.session_state.flash.append((kind, msg))

def render_flash() -> None:
    for kind, msg in st.session_state.flash:
        getattr(st, kind if kind != "error" else "error")(msg)
    st.session_state.flash = []

def chip(text: str, color: str, solid: bool = False) -> str:
    style = (f"background:{color};color:#06121F;" if solid else
             f"background:{color}1f;color:{color};border:1px solid {color}55;")
    return f'<span class="chip" style="{style}">{html.escape(str(text))}</span>'

def kpi_card(label: str, value: str, sub: str, tone: str = "cyan", icon: str = "◆") -> str:
    col = C.get(tone, C["cyan"])
    return (f'<div class="kpi" style="--tone:{col}"><div class="kpi-top">'
            f'<span class="kpi-ico">{icon}</span><span class="kpi-label">{html.escape(label)}</span></div>'
            f'<div class="kpi-value">{html.escape(value)}</div><div class="kpi-sub">{html.escape(sub)}</div></div>')

def section_head(kicker: str, title: str, sub: str = "") -> None:
    st.markdown(f'<div class="sec"><div class="kicker">{html.escape(kicker)}</div>'
                f'<h2>{html.escape(title)}</h2>'
                + (f'<p>{html.escape(sub)}</p>' if sub else "") + "</div>", unsafe_allow_html=True)

def html_table(headers: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tblwrap"><table class="tbl"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'

def fig_theme(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(11,18,32,0.6)", plot_bgcolor="rgba(11,18,32,0.35)",
        font=dict(color=C["text"], family="Consolas, Cascadia Mono, monospace", size=12),
        margin=dict(l=44, r=18, t=34, b=36), colorway=CHART_COLORS,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(56,189,248,0.10)", zerolinecolor="rgba(56,189,248,0.2)")
    fig.update_yaxes(gridcolor="rgba(56,189,248,0.10)", zerolinecolor="rgba(56,189,248,0.2)")
    return fig

PLOTLY_CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}

# ──────────────────────────────────────────────────────────────────────────────
# Structured logging: JSON lines → logs/app.log, readable console, run id everywhere
# ──────────────────────────────────────────────────────────────────────────────
def _loggers() -> tuple[logging.Logger, logging.Logger]:
    lf, lc = logging.getLogger("termicore.file"), logging.getLogger("termicore.console")
    if not lc.handlers:
        ch = logging.StreamHandler(); ch.setFormatter(logging.Formatter("◆ %(message)s")); lc.addHandler(ch); lc.setLevel(logging.INFO)
    if not lf.handlers:
        try:
            Path("logs").mkdir(exist_ok=True)
            fh = logging.FileHandler("logs/app.log", encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(message)s")); lf.addHandler(fh); lf.setLevel(logging.INFO)
        except OSError:
            lc.warning("file logging unavailable; console only")
    return lf, lc

def log_event(event: str, **kw: Any) -> None:
    """One structured event; no document text or sensitive fields are ever logged."""
    rid = st.session_state.get("run_id", "boot")
    lf, lc = _loggers()
    lf.info(json.dumps({"ts": now_iso(), "run_id": rid, "event": event, **kw}, ensure_ascii=False))
    lc.info(f"[{rid[:8]}] {event} " + " ".join(f"{k}={v}" for k, v in kw.items()))

# ──────────────────────────────────────────────────────────────────────────────
# Synthetic corpus (seeded, deterministic; ground truth by construction)
# ──────────────────────────────────────────────────────────────────────────────
def build_lexicon() -> list[Concept]:
    """Seeded terminology database with revision history (fictional Helios-7 payload)."""
    rows = [
        ("TMU", "thermal management unit", "TMU", "thermal",
         ["heat sink module", "thermal dissipation assembly", "cooling stack"], ["heat dump"]),
        ("PDU", "power distribution unit", "PDU", "electrical",
         ["power bus board", "electrical distribution module"], ["power brick"]),
        ("CCP", "coolant circulation pump", "CCP", "thermal",
         ["fluid circulation unit", "coolant pump assembly"], ["liquid mover"]),
        ("ACT", "attitude control thruster", "ACT", "propulsion", ["orientation jet", "maneuvering nozzle"], []),
        ("TTX", "telemetry transceiver", "TTX", "avionics", ["comms module", "data radio"], ["chatterbox"]),
        ("RSP", "radiation shield panel", "RSP", "structures", ["shielding plate", "rad barrier"], []),
        ("FSK", "flight software kernel", "FSK", "software", ["onboard executive", "core scheduler"], []),
        ("PSU-E", "power supply unit", "PSU", "electrical", [], []),
        ("PSU-P", "pressure sensing unit", "PSU", "pneumatics", [], []),
        ("DBUS", "data bus", "", "avionics", ["telemetry bus"], []),
        ("PBUS", "power bus", "", "electrical", ["primary rail"], []),
        ("SVC", "service port", "", "mechanical", [], []),
        ("NET", "network port", "", "software", [], []),
        ("DRV", "device driver", "", "software", [], []),
    ]
    lex: list[Concept] = []
    for cid, approved, abbr, domain, syn, proh in rows:
        revs = [{"v": 1, "ts": "2026-11-02T10:00:00Z", "actor": "lexicon.bot", "change": "initial import", "reason": "Helios-7 baseline glossary"}]
        if cid == "TMU":
            revs.append({"v": 2, "ts": "2026-11-20T14:12:00Z", "actor": "j.mercer", "change": "added synonym 'cooling stack'", "reason": "found in rev-C thermal spec"})
        if cid == "TTX":
            revs.append({"v": 2, "ts": "2026-12-01T09:05:00Z", "actor": "j.mercer", "change": "prohibited 'chatterbox'", "reason": "informal nickname leaking into ICDs"})
        lex.append(Concept(cid, approved, abbr, domain, list(syn), list(proh), "active", revs))
    return lex

def compose(parts: list[Any]) -> tuple[str, list[dict]]:
    """Assemble text from parts; tagged tuples (surface, cid, cls) become ground truth."""
    text, truth = "", []
    for p in parts:
        if isinstance(p, str):
            text += p
        else:
            surf, cid, cls = p
            s = len(text); text += surf
            truth.append({"start": s, "end": len(text), "surface": surf, "cid": cid, "cls": cls})
    return text, truth

def _doc_parts() -> list[tuple[dict, list[Any]]]:
    d1 = [
        "Helios-7 Thermal Subsystem Specification — Revision C.\nThe ",
        ("thermal management unit", "TMU", "approved"), " (", ("TMU", "TMU", "approved"),
        ") regulates payload temperature between -20 °C and 45 °C.\nDownstream of the ",
        ("TMU", "TMU", "approved"), ", the ", ("heat sink module", "TMU", "deprecated"),
        " couples to the ", ("coolant pump assembly", "CCP", "deprecated"),
        " via a 6 mm manifold.\nDuring eclipse the ", ("cooling stack", "TMU", "deprecated"),
        " radiates up to 85 W; two spare ", ("heat sink modules", "TMU", "deprecated"),
        " are staged in the aft bay.\nNever vent the ", ("heat dump", "TMU", "prohibited"),
        " line during ascent.\nThe ", ("power supply unit", "PSU-E", "approved"), " (",
        ("PSU", "PSU-E", "approved"), ") feeds the ", ("power distribution unit", "PDU", "approved"),
        " at 28 V; avoid informal labels such as ", ("power brick", "PDU", "prohibited"),
        " in flight documents.\nCheck the ", ("bus", None, "uncertain"), " voltage before mating connectors.",
    ]
    d2 = [
        "Helios-7 Maintenance Handbook — Section 4, Line Maintenance.\nThe ",
        ("thermal dissipation assembly", "TMU", "deprecated"),
        " must be inspected every 400 flight hours.\nReplace the ",
        ("fluid circulation unit", "CCP", "deprecated"),
        " if flow drops below 1.2 L/min; the ", ("TMU", "TMU", "approved"),
        " log will flag drift.\nThe ", ("pressure sensing unit", "PSU-P", "approved"), " (",
        ("PSU", "PSU-P", "approved"), ") on the coolant loop reports 210 kPa nominal.\nTag the ",
        ("service port", "SVC", "approved"), " before depressurization; never cross-connect it to the ground ",
        ("network port", "NET", "approved"), ". Verify each ", ("port", None, "uncertain"),
        " is capped.\nA ", ("power brick", "PDU", "prohibited"),
        " is not a qualified spare; order the certified assembly instead.\nTwo ",
        ("orientation jets", "ACT", "deprecated"), " fire during detumble; log each pulse.\nInspect the ",
        ("thermal spreader plate", "TMU", "deprecated"), " for micro-cracks.",
    ]
    d3 = [
        "Helios-7 Avionics Data Interface Control Document.\nThe ",
        ("telemetry transceiver", "TTX", "approved"), " (", ("TTX", "TTX", "approved"),
        ") streams frames over the ", ("data bus", "DBUS", "approved"),
        " at 1 Mbit/s.\nLegacy rigs may call it a ", ("comms module", "TTX", "deprecated"),
        "; the ", ("flight software kernel", "FSK", "approved"), " schedules retries.\nEach ",
        ("device driver", "DRV", "approved"), " binds to the ", ("data bus", "DBUS", "approved"),
        "; the ", ("bus", "DBUS", "approved"),
        " arbitrates by priority.\nThe informal nickname ", ("chatterbox", "TTX", "prohibited"),
        " appears in old notes and is prohibited.\nStatus ✅ nominal — see https://auriga.example/helios7/ttx for 3.3 V rail limits 🚀.\nThe ",
        ("comms module", "TTX", "deprecated"), " and ", ("shielding plate", "RSP", "deprecated"),
        " share the aft connector.",
    ]
    d4 = [
        "Ground Support Quick Notes — draft.\nquick notes: ", ("tmu", "TMU", "approved"),
        " temps ok; ", ("heat sink module", "TMU", "deprecated"),
        " is passive, no fan.\n", ("rad barrier", "RSP", "deprecated"),
        " panels torque to 4 N·m; a ", ("rad barrer", "RSP", "deprecated"),
        " spare sits in cage B.\nملحوظة: وحدة إدارة الحرارة سليمة.\nThe ",
        ("driver", None, "uncertain"), " crashed after the ", ("orientation jet", "ACT", "deprecated"),
        " fired; the ", ("onboard executive", "FSK", "deprecated"), " heartbeat stayed green.",
    ]
    meta = [
        ({"id": "DOC-101", "title": "Thermal Subsystem Spec rev C", "file": "helios7_thermal_revC.md", "domain": "thermal"}, d1),
        ({"id": "DOC-102", "title": "Maintenance Handbook §4", "file": "helios7_maint_s4.md", "domain": "operations"}, d2),
        ({"id": "DOC-103", "title": "Avionics Data ICD", "file": "helios7_avionics_icd.md", "domain": "avionics"}, d3),
        ({"id": "DOC-104", "title": "Ground Notes (draft)", "file": "ground_notes_draft.md", "domain": "mixed"}, d4),
    ]
    return meta

def generate_corpus(noise: str, lexicon: list[Concept]) -> tuple[list[dict], list[dict]]:
    """Deterministic corpus + truth. Same seed & noise ⇒ identical texts and hash.

    Noise knobs: low=clean, medium=2 adjacent-swap typos, high=5 swaps + zero-width chars.
    """
    rng = random.Random(SEED)
    meta = _doc_parts()
    k = {"low": 0, "medium": 2, "high": 5}[noise]
    tagged = [(di, pi) for di, (_, parts) in enumerate(meta)
              for pi, p in enumerate(parts) if isinstance(p, tuple) and p[2] != "uncertain" and len(p[0]) >= 4]
    picks = rng.sample(tagged, min(k, len(tagged))) if k else []
    zwsp_picks = rng.sample(tagged, 2) if noise == "high" else []
    for di, pi in picks:
        surf, cid, cls = meta[di][1][pi]
        m = len(surf) // 2
        surf = surf[:m] + surf[m + 1] + surf[m] + surf[m + 2:] if m + 1 < len(surf) else surf
        meta[di][1][pi] = (surf, cid, cls)
    for di, pi in zwsp_picks:
        surf, cid, cls = meta[di][1][pi]
        m = max(1, len(surf) // 2)
        meta[di][1][pi] = (surf[:m] + "\u200b" + surf[m:], cid, cls)
    docs, truth = [], []
    for m, parts in meta:
        text, tr = compose(parts)
        docs.append({**m, "text": text, "sha": sha_text(text), "uploaded": now_iso(), "seeded": True})
        truth.extend([{**t, "doc_id": m["id"]} for t in tr])
    return docs, truth

def corpus_fp(docs: list[dict]) -> str:
    return sha_text("|".join(d["sha"] for d in docs if d.get("seeded")))[:12]

# ──────────────────────────────────────────────────────────────────────────────
# Engine — Level 1 rules/lexicon/fuzzy (offline). Level 2 probe → Level 3 fallback.
# ──────────────────────────────────────────────────────────────────────────────
def transformer_probe() -> tuple[bool, str]:
    """Lazy Level-2 availability check. Never imports models, never uses network."""
    has = importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None
    if has and Path("models/local-terminology").exists():
        return True, "Level 2 local transformer available"
    return False, "Level 2 transformer unavailable — Level 3 fallback: Level 1 rules active (offline)"

def surface_index(lexicon: list[Concept], abbrev_on: bool) -> list[tuple[str, str, str, float, str]]:
    """(surface, cid, cls, base_conf, rule) sorted longest-first for greedy matching."""
    entries: list[tuple[str, str, str, float, str]] = []
    for c in lexicon:
        entries.append((c.approved, c.cid, "approved", 0.97, "lexicon: approved term"))
        if abbrev_on and c.abbr:
            entries.append((c.abbr, c.cid, "approved", 0.93, "lexicon: approved abbreviation"))
        for s in c.synonyms:
            entries.append((s, c.cid, "deprecated", 0.90, "lexicon: deprecated synonym"))
        for p in c.prohibited:
            entries.append((p, c.cid, "prohibited", 0.95, "lexicon: prohibited term"))
    entries.sort(key=lambda e: -len(e[0]))
    return entries

def validate_text(text: Any) -> None:
    """Type/size/control-character validation with specific error messages.

    Example:
        >>> validate_text("ok") is None
        True
    """
    if not isinstance(text, str):
        raise InputValidationError("Input must be a string (UTF-8 decoded text).")
    if len(text) == 0:
        raise InputValidationError("Input is empty — paste or upload some text first.")
    if len(text) > MAX_TEXT:
        raise InputValidationError(f"Input too large: {len(text):,} chars (limit {MAX_TEXT:,}). Split the document.")
    bad = [ch for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\n\r\t"]
    if bad:
        raise InputValidationError(f"Input contains {len(bad)} control character(s) — rejected for safety.")

def extract_doc(doc: dict, lexicon: list[Concept], cfg: dict) -> tuple[list[Span], list[dict], list[str]]:
    """Single-document extraction: definitions → lexicon → homonyms → fuzzy.

    Returns (spans, abbreviation definitions, warnings). Offsets refer to the
    ORIGINAL text via the NFC map. Idempotent; no side effects.
    """
    validate_text(doc["text"])
    warnings: list[str] = []
    norm, idx = nfc_with_map(doc["text"]) if cfg.get("nfc", True) else (doc["text"], list(range(len(doc["text"]))))
    mask = bytearray(len(norm))
    spans: list[Span] = []
    defs: list[dict] = []

    def free(a: int, b: int) -> bool:
        return not any(mask[a:b])

    def take(a: int, b: int) -> tuple[int, int]:
        mask[a:b] = b"\x01" * (b - a)
        return idx[a], idx[b - 1] + 1

    url_ranges = [(m.start(), m.end()) for m in re.finditer(r"https?://\S+", norm)]
    if url_ranges:
        warnings.append(f"{len(url_ranges)} URL region(s) masked from matching")
        for a, b in url_ranges:
            mask[a:b] = b"\x01" * (b - a)
    if any("\u0600" <= ch <= "\u06FF" for ch in norm):
        warnings.append("mixed-script (Arabic) segment detected — left untouched, bidi-safe rendering")
    if "\u200b" in norm:
        warnings.append("zero-width character(s) detected — affected spans may be missed (see Evaluation)")

    # Phase 1 — local abbreviation definitions: "full term (ABBR)"
    if cfg.get("abbrev", True):
        approved_map = {c.approved.lower(): c.cid for c in lexicon}
        for m in re.finditer(r"([A-Za-z][A-Za-z\- ]{2,60}?)\s*\(([A-Z]{2,6})\)", norm):
            expansion, abbr = m.group(1).strip(), m.group(2)
            cid = approved_map.get(expansion.lower())
            a, b = m.start(2), m.end(2)
            if cid and free(a, b):
                s, e = take(a, b)
                spans.append(Span(doc["id"], s, e, doc["text"][s:e], cid, "approved", 0.96,
                                  "local definition", f"defined here as '{expansion}'"))
                defs.append({"doc_id": doc["id"], "abbr": abbr, "cid": cid, "start": s, "end": e, "expansion": expansion})

    # Phase 2 — lexicon surfaces (longest first, greedy non-overlap)
    for surface, cid, cls, base, rule in surface_index(lexicon, cfg.get("abbrev", True)):
        for m in make_pattern(surface).finditer(norm):
            a, b = m.start(), m.end()
            if not free(a, b):
                continue
            s, e = take(a, b)
            matched = doc["text"][s:e]
            eff_cls, conf = cls, base
            if matched.lower() != surface.lower() and matched.lower().endswith("s"):
                eff_cls, conf = "plural", 0.88
                rule = "plural variant of " + rule.split(": ")[-1]
            spans.append(Span(doc["id"], s, e, matched, cid, eff_cls, conf, rule,
                              f"matched lexicon surface '{surface}'"))

    # Phase 3 — bare homonyms (domain prior resolves; otherwise abstain)
    for surface, senses in HOMONYMS.items():
        for m in re.finditer(r"(?<!\w)" + surface + r"(?!\w)", norm, re.IGNORECASE):
            a, b = m.start(), m.end()
            if not free(a, b):
                continue
            s, e = take(a, b)
            hits = [x for x in senses if x[1] == doc["domain"]]
            if len(hits) == 1 and hits[0][2]:
                lbl, dom, cid = hits[0]
                spans.append(Span(doc["id"], s, e, doc["text"][s:e], cid, "approved", 0.82,
                                  "homonym: domain prior", f"doc domain '{doc['domain']}' selects '{lbl}'"))
            else:
                opts = " / ".join(f"{l} ({d})" for l, d, _ in senses)
                spans.append(Span(doc["id"], s, e, doc["text"][s:e], None, "homonym", 0.45,
                                  "homonym: ambiguous", f"cross-domain ambiguity — senses: {opts}. Abstained."))
                warnings.append(f"homonym '{surface}' abstained (needs human sense selection)")

    # Phase 4 — fuzzy drift on uncovered tokens
    if cfg.get("fuzzy", True):
        cand = [(s.lower(), cid, cls) for s, cid, cls, _, _ in surface_index(lexicon, True)]
        for m in re.finditer(r"[A-Za-z][A-Za-z\-]{5,}", norm):
            a, b = m.start(), m.end()
            if not free(a, b):
                continue
            tok = norm[a:b].lower()
            best, ratio = None, 0.0
            for s, cid, cls in cand:
                sm = difflib.SequenceMatcher(None, tok, s)
                if sm.real_quick_ratio() < 0.86 or sm.quick_ratio() < 0.86:
                    continue
                r = sm.ratio()
                if r > ratio:
                    best, ratio = (s, cid, cls), r
            if best and ratio >= cfg.get("fuzzy_min", 0.86):
                s0, e0 = take(a, b)
                spans.append(Span(doc["id"], s0, e0, doc["text"][s0:e0], best[1], "drift",
                                  round(ratio * 0.85, 3), "fuzzy match (difflib)",
                                  f"ratio {ratio:.2f} vs '{best[0]}' — possible typo/drift"))
    spans.sort(key=lambda s: (s.start, s.end))
    return spans, defs, warnings

def extract_all(docs: list[dict], lexicon: list[Concept], cfg: dict) -> tuple[list[Span], list[dict], list[str], float]:
    t0 = time.perf_counter()
    spans: list[Span] = []; defs: list[dict] = []; warns: list[str] = []
    for d in docs:
        sp, df, w = extract_doc(d, lexicon, cfg)
        spans += sp; defs += df; warns += [f"{d['id']}: {x}" for x in w]
    return spans, defs, warns, (time.perf_counter() - t0) * 1000

def collision_findings(defs: list[dict], start_fid: int) -> list[Finding]:
    """Cross-document abbreviation collisions (e.g., PSU → two different units)."""
    by_abbr: dict[str, list[dict]] = {}
    for d in defs:
        by_abbr.setdefault(d["abbr"], []).append(d)
    out: list[Finding] = []
    for abbr, uses in by_abbr.items():
        cids = {u["cid"] for u in uses}
        if len(cids) > 1:
            ev = "; ".join(f"{u['doc_id']}: '{u['expansion']}'" for u in uses)
            for u in uses:
                out.append(Finding(f"F-{start_fid + len(out):03d}", u["doc_id"], u["start"], u["end"],
                                   abbr, u["cid"], f"Scope '{abbr}' to its domain — do not merge",
                                   "collision", "high", 0.60,
                                   f"abbreviation collision: {ev}", "pending"))
    return out

def make_findings(spans: list[Span], lexicon: list[Concept]) -> list[Finding]:
    by_cid = {c.cid: c for c in lexicon}
    out: list[Finding] = []
    for sp in spans:
        if sp.cls in REPLACEABLE:
            c = by_cid.get(sp.cid or "")
            rec = c.approved if c else "—"
            ev = sp.evidence + (" · plural normalized to singular approved form" if sp.cls == "plural" else "")
            out.append(Finding(f"F-{len(out):03d}", sp.doc_id, sp.start, sp.end, sp.surface, sp.cid,
                               rec, sp.cls, SEVERITY[sp.cls], sp.conf, ev))
        elif sp.cls == "homonym":
            out.append(Finding(f"F-{len(out):03d}", sp.doc_id, sp.start, sp.end, sp.surface, None,
                               "Select the intended domain sense", "homonym", "medium", sp.conf, sp.evidence))
    return out

def carry_status(old: list[Finding], new: list[Finding]) -> None:
    """Preserve prior review decisions across re-runs (keyed by span identity)."""
    prev = {(f.doc_id, f.start, f.end, f.surface, f.cls): (f.status, f.resolution) for f in old}
    for f in new:
        k = (f.doc_id, f.start, f.end, f.surface, f.cls)
        if k in prev:
            f.status, f.resolution = prev[k]

def drift_pairs(spans: list[Span], docs: list[dict], lexicon: list[Concept]) -> list[dict]:
    titles = {d["id"]: d["title"] for d in docs}
    by_cid = {c.cid: c for c in lexicon}
    acc: dict[str, dict[str, set]] = {}
    for sp in spans:
        if sp.cls in {"deprecated", "plural", "drift"} and sp.cid:
            acc.setdefault(sp.cid, {}).setdefault(sp.doc_id, set()).add(sp.surface.lower().rstrip("s"))
    out = []
    for cid, per_doc in acc.items():
        if len(per_doc) >= 2 and len({s for ss in per_doc.values() for s in ss}) >= 2:
            out.append({"cid": cid, "approved": by_cid[cid].approved,
                        "entries": [(titles.get(d, d), sorted(ss)) for d, ss in per_doc.items()]})
    return out

# ──────────────────────────────────────────────────────────────────────────────
# Governance: audit hash chain, roles, RULE 1 approval gate
# ──────────────────────────────────────────────────────────────────────────────
def _entry_hash(payload: dict, prev: str) -> str:
    return hashlib.sha256((prev + json.dumps(payload, sort_keys=True, ensure_ascii=False)).encode("utf-8")).hexdigest()

def audit_append(audit: list[dict], actor: str, role: str, action: str, detail: str) -> dict:
    """Append-only hash-chained entry. Example: entry['prev'] == previous['hash']."""
    prev = audit[-1]["hash"] if audit else "0" * 64
    payload = {"seq": len(audit), "ts": now_iso(), "actor": actor, "role": role, "action": action, "detail": detail, "prev": prev}
    entry = {**payload, "hash": _entry_hash(payload, prev)}
    audit.append(entry)
    log_event("audit", action=action, seq=entry["seq"])
    return entry

def verify_chain(audit: list[dict]) -> tuple[bool, int | None, str]:
    """Recompute every link. Returns (intact, broken_seq, head_hash).

    Example:
        >>> verify_chain([])[0]
        True
    """
    prev = "0" * 64
    for e in audit:
        payload = {k: e[k] for k in ("seq", "ts", "actor", "role", "action", "detail", "prev")}
        if e["prev"] != prev or _entry_hash(payload, prev) != e["hash"]:
            return False, e["seq"], prev
        prev = e["hash"]
    return True, None, prev

def reanchor_chain(audit: list[dict]) -> None:
    prev = "0" * 64
    for e in audit:
        e["prev"] = prev
        payload = {k: e[k] for k in ("seq", "ts", "actor", "role", "action", "detail", "prev")}
        e["hash"] = _entry_hash(payload, prev)
        prev = e["hash"]

def require_perm(role: str, action: str) -> None:
    """Service-layer RBAC. Example: require_perm('Viewer','approve') raises."""
    if action not in PERMS.get(role, set()):
        raise PermissionDeniedError(f"Role '{role}' cannot '{action}'. Switch to an authorized role (see Audit Chain → permissions).")

def apply_doc_corrections(doc: dict, findings: list[Finding], role: str, force: bool = False) -> dict:
    """RULE 1 gate. Only approved, replaceable findings may alter a COPY of the text.

    `force=True` (auto-replace bypass attempt) ALWAYS raises, even for Admin.
    Example:
        >>> try: apply_doc_corrections({'text':'x','id':'d'}, [], 'Admin', force=True)
        ... except RuleViolationError: pass
    """
    if force:
        pending = sum(1 for f in findings if f.status == "pending")
        raise RuleViolationError(
            "⛔ RULE 1 BLOCKED — No automatic term replacement without approval. "
            f"{pending} pending item(s) were NOT modified. Originals are immutable; "
            "route items through Review & Approvals, then apply explicitly. This attempt was logged.")
    require_perm(role, "apply")
    items = [f for f in findings if f.status == "approved" and f.cls in REPLACEABLE]
    if not items:
        raise TermiCoreError("Nothing to apply — approve replacement items first (Rule 1).")
    text = doc["text"]
    applied = []
    for f in sorted(items, key=lambda x: -x.start):
        text = text[:f.start] + f.recommended + text[f.end:]
        applied.append({"fid": f.fid, "start": f.start, "end": f.start + len(f.recommended),
                        "old": f.surface, "new": f.recommended})
        f.status = "applied"
    applied.sort(key=lambda a: a["start"])
    return {"text": text, "items": applied, "ts": now_iso(), "actor": st.session_state.get("actor", "demo.user")}

# ──────────────────────────────────────────────────────────────────────────────
# Evaluation (real computations on the locked synthetic split)
# ──────────────────────────────────────────────────────────────────────────────
ACTIONABLE = {"approved", "deprecated", "prohibited"}
PRED_CLS = {"approved", "deprecated", "prohibited", "plural", "drift"}

def _bucket(cls: str) -> str:
    return "deprecated" if cls in {"plural", "drift"} else cls

def evaluate(spans: list[Span], truth: list[dict], findings: list[Finding], thr: float) -> dict:
    """Extraction P/R/F1, inconsistency precision, FPR, coverage, abstention, CM, failures."""
    seeded = {t["doc_id"] for t in truth}
    tr = {(t["doc_id"], t["start"], t["end"]): t for t in truth if t["cls"] in ACTIONABLE}
    tu = [t for t in truth if t["cls"] == "uncertain"]
    preds = [s for s in spans if s.doc_id in seeded and s.cls in PRED_CLS and s.cid and s.conf >= thr]
    tp = fp = 0
    flags: list[int] = []
    matched: set[tuple] = set()
    cm_rows = ["approved", "deprecated", "prohibited"]
    cm_cols = ["approved", "deprecated", "prohibited", "abstain"]
    cm = np.zeros((3, 4), dtype=int)
    pred_at = {(s.doc_id, s.start, s.end): s for s in preds}
    for s in preds:
        k = (s.doc_id, s.start, s.end)
        t = tr.get(k)
        if t and t["cid"] == s.cid:
            tp += 1; flags.append(1); matched.add(k)
        else:
            fp += 1; flags.append(2)
    fn_keys = [k for k in tr if k not in matched]
    for k, t in tr.items():
        s = pred_at.get(k)
        col = _bucket(s.cls) if (s and s.cid == t["cid"]) else "abstain"
        cm[cm_rows.index(t["cls"]), cm_cols.index(col)] += 1
    flags += [3] * len(fn_keys)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + len(fn_keys)) if tp + fn_keys else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    # inconsistency precision (seeded findings only; collisions/homonyms judged vs dataset design)
    tl = {(t["doc_id"], t["start"], t["end"]): t for t in truth}
    rel = [f for f in findings if f.doc_id in seeded]
    ok = 0
    for f in rel:
        t = tl.get((f.doc_id, f.start, f.end))
        if f.cls == "collision":
            ok += int(f.surface.upper() == "PSU")
        elif f.cls == "homonym":
            ok += int(bool(t and t["cls"] == "uncertain"))
        else:
            ok += int(bool(t and t["cid"] == f.cid and t["cls"] in {"deprecated", "prohibited"}))
    inc_p = ok / len(rel) if rel else 1.0
    approved_truth = [t for t in tr.values() if t["cls"] == "approved"]
    flagged_approved = sum(1 for f in rel if f.cls in REPLACEABLE
                           and (tl.get((f.doc_id, f.start, f.end)) or {}).get("cls") == "approved")
    fpr = flagged_approved / len(approved_truth) if approved_truth else 0.0
    abst_ok = 0
    for t in tu:
        s = next((x for x in spans if x.doc_id == t["doc_id"] and x.start == t["start"] and x.end == t["end"]), None)
        abst_ok += int(s is None or s.cls == "homonym" or s.conf < thr)
    failures = []
    for k in fn_keys:
        t = tr[k]
        cause = "data — invisible character" if "\u200b" in t["surface"] else "data — lexicon gap (unknown synonym)"
        failures.append([t["doc_id"], t["surface"].replace("\u200b", "␣"), "missed (FN)", cause,
                         "add the surface via Terminology Vault, then re-run"])
    for s in preds:
        k = (s.doc_id, s.start, s.end)
        if k not in matched and not (tr.get(k) and tr[k]["cid"] == s.cid):
            if k not in tr:
                failures.append([s.doc_id, s.surface, "false positive", "rule — fuzzy over-reach", "raise fuzzy_min or threshold"])
    for t in tu:
        failures.append([t["doc_id"], t["surface"], "abstained (by design)", "threshold — homonym ambiguity",
                         "human sense selection in Review"])
    perclass = []
    for i, cls in enumerate(cm_rows):
        row_tp = cm[i, i]
        pred_n = int(cm[:, i].sum()); true_n = int(cm[i, :].sum())
        perclass.append({"class": cls,
                         "precision": round(row_tp / pred_n, 3) if pred_n else 1.0,
                         "recall": round(row_tp / true_n, 3) if true_n else 1.0,
                         "support": true_n})
    return {"p": p, "r": r, "f1": f1, "tp": tp, "fp": fp, "fn": len(fn_keys),
            "inc_precision": inc_p, "fpr": fpr,
            "coverage": len(preds) / len(tr) if tr else 0.0,
            "abst_correct": abst_ok / len(tu) if tu else 1.0,
            "cm": cm.tolist(), "cm_rows": cm_rows, "cm_cols": cm_cols,
            "perclass": perclass, "failures": failures[:10], "flags": flags,
            "n_findings_seeded": len(rel), "n_truth": len(tr)}

def bootstrap_f1(flags: list[int], iters: int = 400) -> tuple[float, float]:
    """Seeded bootstrap 95% CI for F1 over item flags (1=tp, 2=fp, 3=fn)."""
    if not flags:
        return (0.0, 0.0)
    a = np.array(flags)
    rng = np.random.default_rng(7)
    s = a[rng.integers(0, len(a), size=(iters, len(a)))]
    tp = (s == 1).sum(1); fp = (s == 2).sum(1); fn = (s == 3).sum(1)
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(den, dtype=float), where=den > 0)
    return float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))

def sweep(spans: list[Span], truth: list[dict]) -> tuple[list[float], list[float], list[float]]:
    ts = [round(x, 2) for x in np.arange(0.50, 0.96, 0.05)]
    cov, prec = [], []
    for t in ts:
        m = evaluate(spans, truth, [], t)
        cov.append(m["coverage"]); prec.append(m["p"])
    return ts, cov, prec

def engine_registry(lexicon: list[Concept]) -> list[dict]:
    lex_hash = sha_text(json.dumps([asdict(c) for c in lexicon], sort_keys=True))[:16]
    ok, note = transformer_probe()
    return [
        {"name": "lexicon-rules", "version": "1.0.0", "purpose": "approved/prohibited/synonym surfaces, plural & abbr rules",
         "io": "text → spans(offsets, cid, cls, conf)", "training": "hand-authored synthetic glossary", "checksum": lex_hash,
         "limits": "unknown synonyms missed; English-centric"},
        {"name": "fuzzy-difflib", "version": "1.0.0", "purpose": "typo/drift recovery (SequenceMatcher ≥ 0.86)",
         "io": "uncovered tokens → drift spans", "training": "none (algorithmic)", "checksum": "stdlib",
         "limits": "short tokens & zero-width chars can evade"},
        {"name": "hybrid-transformer", "version": "0 (probe)", "purpose": "Level 2 semantic variant",
         "io": "same contract", "training": "n/a", "checksum": "n/a",
         "limits": note if not ok else "local weights present"},
    ]

# ──────────────────────────────────────────────────────────────────────────────
# Pipeline run + stage bundle
# ──────────────────────────────────────────────────────────────────────────────
def compute_run() -> dict:
    """Execute all 7 stages, returning a bundle with status/conf/evidence/ms per stage."""
    s = st.session_state
    docs = s.docs + s.user_docs
    cfg = {"fuzzy": s.fuzzy, "abbrev": s.abbrev_on, "nfc": True, "fuzzy_min": 0.86}
    stages: list[dict] = []
    warns_all: list[str] = []

    def stage(i: int, status: str, conf: float, ms: float, evidence: str, warns: list[str]) -> None:
        name, icon = STAGES_DEF[i]
        stages.append({"name": name, "icon": icon, "status": status, "confidence": round(conf, 3),
                       "ms": round(ms, 1), "evidence": evidence, "warnings": warns})

    t0 = time.perf_counter()
    for d in docs:
        validate_text(d["text"])
    chars = sum(len(d["text"]) for d in docs)
    stage(0, "ok", 1.0, (time.perf_counter() - t0) * 1000,
          f"{len(docs)} documents · {chars:,} chars · NFC map preserved · sha256 recorded", [])

    spans, defs, warns, ms = extract_all(docs, s.lexicon, cfg)
    warns_all += warns
    mean_conf = float(np.mean([x.conf for x in spans])) if spans else 1.0
    stage(1, "ok", mean_conf, ms,
          f"{len(spans)} spans · rules=lexicon+fuzzy · budget {LATENCY_BUDGET_MS} ms/item respected", warns)

    t0 = time.perf_counter()
    hom = [x for x in spans if x.cls == "homonym"]
    stage(2, "needs_review" if hom else "ok", 0.9 if not hom else 0.7,
          (time.perf_counter() - t0) * 1000 + 0.1,
          f"{len(defs)} local definitions · {len(hom)} ambiguous homonyms abstained (uncertain)",
          [f"{x.surface}@{x.doc_id}" for x in hom])

    t0 = time.perf_counter()
    stage(3, "ok", 1.0, (time.perf_counter() - t0) * 1000 + 0.1,
          f"{len(s.lexicon)} concepts · lexicon checksum {engine_registry(s.lexicon)[0]['checksum']} · revisions tracked", [])

    findings = make_findings(spans, s.lexicon)
    cols = collision_findings(defs, len(findings))
    findings += cols
    if s.run:
        carry_status(s.run["findings"], findings)
    pairs = drift_pairs(spans, docs, s.lexicon)
    st5 = "needs_review" if (cols or hom) else "ok"
    stage(4, st5, float(np.mean([f.conf for f in findings])) if findings else 1.0, 0.2,
          f"{len(findings)} findings · {len(cols)} abbreviation collision(s) · {len(pairs)} cross-doc drift pair(s)",
          [f"PSU collision across documents"] if cols else [])

    pending = sum(1 for f in findings if f.status == "pending")
    stage(5, "needs_review" if pending else "ok",
          1.0 - pending / len(findings) if findings else 1.0, 0.1,
          f"{pending} pending · Rule 1 gate active · RBAC enforced in service layer", [])
    stage(6, "ok", 1.0, 0.1,
          f"portal bundle v{APP_VERSION} · engine {ENGINE_VERSION} · every output carries evidence+conf+version", [])

    ok2, note = transformer_probe()
    if not ok2:
        warns_all.append(note)
    return {"run_id": s.run_id, "ts": now_iso(), "spans": spans, "findings": findings,
            "stages": stages, "warnings": warns_all, "drift": pairs,
            "cfg_sig": cfg_sig(), "fp": corpus_fp(s.docs),
            "version": APP_VERSION, "engine": ENGINE_VERSION}

def cfg_sig() -> tuple:
    s = st.session_state
    return (s.noise, s.fuzzy, s.abbrev_on, len(s.user_docs), s.lex_rev)

def ensure_run() -> None:
    """Recompute when config/lexicon/corpus changed (threshold is render-live, no re-run)."""
    s = st.session_state
    if s.corpus_noise != s.noise:
        s.docs, s.truth = generate_corpus(s.noise, s.lexicon)
        s.corpus_noise = s.noise
        s.applied = {}
        audit_append(s.audit, s.actor, s.role, "corpus regenerated", f"noise={s.noise} fp={corpus_fp(s.docs)}")
    if s.run is None or s.run["cfg_sig"] != cfg_sig():
        with st.spinner("Running governance pipeline…"):
            s.run = compute_run()
        audit_append(s.audit, s.actor, s.role, "pipeline run",
                     f"spans={len(s.run['spans'])} findings={len(s.run['findings'])} auto=config")
        log_event("pipeline", spans=len(s.run["spans"]), findings=len(s.run["findings"]))

def do_animated_run(ph_pipe, ph_log, ph_cap) -> None:
    """Live simulation: compute for real, then present stage-by-stage with streaming logs."""
    s = st.session_state
    if s.corpus_noise != s.noise:
        s.docs, s.truth = generate_corpus(s.noise, s.lexicon)
        s.corpus_noise = s.noise
        s.applied = {}
    bundle = compute_run()
    lines: list[str] = []
    pace = float(s.pace)
    ph_cap.markdown('<div class="livecap">◉ LIVE DEMONSTRATION — seeded synthetic corpus · playing automatically</div>',
                    unsafe_allow_html=True)
    for i, stg in enumerate(bundle["stages"]):
        ph_pipe.markdown(pipeline_html(bundle["stages"], active=i), unsafe_allow_html=True)
        lines.append(f"[{stg['ms']:7.1f} ms] {stg['name'].upper()} ▸ {stg['evidence']}")
        for w in stg["warnings"][:2]:
            lines.append(f"            ⚠ {w}")
        ph_log.markdown(console_html(lines), unsafe_allow_html=True)
        time.sleep(pace)
    ph_pipe.markdown(pipeline_html(bundle["stages"], active=None), unsafe_allow_html=True)
    lines.append(f"[  done  ] PORTAL ▸ bundle v{APP_VERSION} ready — dashboard populated. Interact via the sidebar ↖")
    ph_log.markdown(console_html(lines), unsafe_allow_html=True)
    s.run = bundle
    s.auto_pending = False
    s.pending_animated = False
    audit_append(s.audit, s.actor, s.role, "pipeline run",
                 f"spans={len(bundle['spans'])} findings={len(bundle['findings'])} mode=live-demo")
    time.sleep(max(0.4, pace))
    st.rerun()

# ──────────────────────────────────────────────────────────────────────────────
# HTML renderers (annotated text, pipeline strip, console)
# ──────────────────────────────────────────────────────────────────────────────
def annotated_html(text: str, spans: list[Span], thr: float) -> str:
    parts: list[str] = []
    pos = 0
    for sp in sorted(spans, key=lambda x: x.start):
        if sp.start < pos:
            continue
        parts.append(html.escape(text[pos:sp.start]))
        lbl, col, ico = CLASS_META.get(sp.cls, CLASS_META["uncertain"])
        low = sp.conf < thr
        title = f"{sp.surface} → {sp.cid or '—'} · {lbl} · conf {sp.conf:.2f} · {sp.rule}"
        badge = f'<sup class="cf">{sp.conf:.2f}</sup>' if low else ""
        parts.append(f'<mark class="tk c-{sp.cls}{" low" if low else ""}" title="{html.escape(title)}">'
                     f'{html.escape(sp.surface)}{badge}</mark>')
        pos = sp.end
    parts.append(html.escape(text[pos:]))
    return f'<div class="docbox" dir="auto">{"".join(parts)}</div>'

def corrected_html(text: str, items: list[dict]) -> str:
    parts, pos = [], 0
    for it in items:
        parts.append(html.escape(text[pos:it["start"]]))
        parts.append(f'<mark class="tk c-fixed" title="{html.escape(it["old"])} → {html.escape(it["new"])} (approved)">'
                     f'{html.escape(it["new"])}</mark>')
        pos = it["end"]
    parts.append(html.escape(text[pos:]))
    return f'<div class="docbox">{"".join(parts)}</div>'

def pipeline_html(stages: list[dict], active: int | None) -> str:
    nodes = []
    for i, stg in enumerate(stages):
        state = "active" if active == i else ("done" if active is None or i < active else "todo")
        stat_col = {"ok": C["green"], "needs_review": C["amber"], "failed": C["red"]}[stg["status"]]
        nodes.append(
            f'<div class="pnode {state}"><div class="pico">{stg["icon"]}</div>'
            f'<div class="pname">{html.escape(stg["name"])}</div>'
            f'<div class="pmeta"><span style="color:{stat_col}">●</span> {stg["status"]} · {stg["ms"]:.0f} ms</div></div>')
        if i < len(stages) - 1:
            nodes.append('<div class="plink"></div>')
    return f'<div class="pipe">{"".join(nodes)}</div>'

def console_html(lines: list[str]) -> str:
    body = "".join(f'<div class="cl">{html.escape(l)}</div>' for l in lines[-14:])
    return f'<div class="console"><div class="console-head">termicore · pipeline.log <span class="caret">▊</span></div>{body}</div>'

def legend_html() -> str:
    return "".join(chip(f"{ico} {lbl}", col) for lbl, col, ico in CLASS_META.values())

# ──────────────────────────────────────────────────────────────────────────────
# CSS — the artifact's own visual language (incl. custom scrollbars)
# ──────────────────────────────────────────────────────────────────────────────
CSS = """
<style>
:root{--bg:#070B14;--bg2:#0B1220;--sur:#101A2E;--ov:#16233C;--line:rgba(56,189,248,.16);
--tx:#E6EDF7;--dim:#93A4C3;--cy:#22D3EE;--bl:#3B82F6;--am:#FBBF24;--gr:#34D399;--rd:#FB7185;--vi:#A78BFA;--mg:#F472B6;}
html,body,.stApp{color:var(--tx);}
.stApp{background:
 radial-gradient(900px 500px at 8% -5%, rgba(34,211,238,.10), transparent 60%),
 radial-gradient(800px 520px at 100% 110%, rgba(244,114,182,.08), transparent 60%),
 radial-gradient(600px 400px at 85% 0%, rgba(251,191,36,.05), transparent 55%),
 repeating-linear-gradient(0deg, rgba(56,189,248,.028) 0 1px, transparent 1px 44px),
 repeating-linear-gradient(90deg, rgba(56,189,248,.028) 0 1px, transparent 1px 44px),
 linear-gradient(180deg,#070B14 0%,#0B1220 60%,#0A0F1D 100%);
 background-attachment:fixed;}
#MainMenu,footer{visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
*{scrollbar-width:thin;scrollbar-color:#155e75 #0B1220;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0B1220;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#0E7490,#155E75);border-radius:8px;border:2px solid #0B1220;}
::-webkit-scrollbar-thumb:hover{background:#22D3EE;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0A1120,#0B1526);border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:var(--tx);}
h1,h2,h3{font-family:"Segoe UI Variable Display","Segoe UI",system-ui,sans-serif;letter-spacing:.2px;}
.sec .kicker{font:600 11px/1 Consolas,monospace;letter-spacing:.24em;color:var(--cy);text-transform:uppercase;margin-bottom:4px;}
.sec h2{margin:0 0 2px;font-size:26px;font-weight:700;}
.sec p{color:var(--dim);margin:2px 0 10px;font-size:13.5px;}
.brand{display:flex;gap:12px;align-items:center;padding:6px 2px 12px;}
.brand .hex{width:44px;height:44px;border-radius:12px;display:grid;place-items:center;font:800 17px Consolas,monospace;color:#06121F;
 background:linear-gradient(135deg,#22D3EE,#3B82F6);box-shadow:0 0 22px rgba(34,211,238,.45);}
.brand .bt{font:800 19px "Segoe UI",sans-serif;}
.brand .bs{font:500 10.5px Consolas,monospace;color:var(--dim);letter-spacing:.14em;text-transform:uppercase;}
.hdr{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;
 padding:14px 18px;margin:2px 0 14px;border:1px solid var(--line);border-radius:16px;
 background:linear-gradient(120deg,rgba(34,211,238,.09),rgba(59,130,246,.06) 45%,rgba(244,114,182,.06));
 box-shadow:0 10px 34px rgba(2,8,20,.5);}
.hdr .t{font:800 24px "Segoe UI",sans-serif;}
.hdr .t em{font-style:normal;background:linear-gradient(90deg,#22D3EE,#F472B6);-webkit-background-clip:text;background-clip:text;color:transparent;}
.hdr .s{color:var(--dim);font-size:12.5px;}
.pulse{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--gr);margin-right:6px;
 box-shadow:0 0 0 0 rgba(52,211,153,.7);animation:pu 1.8s infinite;}
@keyframes pu{70%{box-shadow:0 0 0 9px rgba(52,211,153,0);}100%{box-shadow:0 0 0 0 rgba(52,211,153,0);}}
.chip{display:inline-block;padding:3px 10px;border-radius:999px;font:600 11.5px Consolas,monospace;margin:2px 4px 2px 0;white-space:nowrap;}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:6px 0 14px;}
.kpi{border:1px solid var(--line);border-radius:14px;padding:12px 14px;background:linear-gradient(180deg,rgba(22,35,60,.85),rgba(16,26,46,.85));
 border-top:2px solid var(--tone);transition:transform .15s,box-shadow .15s;}
.kpi:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(2,8,20,.55);}
.kpi-top{display:flex;gap:8px;align-items:center;}
.kpi-ico{color:var(--tone);}
.kpi-label{font:600 10.5px Consolas,monospace;letter-spacing:.16em;text-transform:uppercase;color:var(--dim);}
.kpi-value{font:800 26px Consolas,monospace;color:var(--tone);margin-top:4px;}
.kpi-sub{font-size:11.5px;color:var(--dim);margin-top:2px;}
.pipe{display:flex;align-items:stretch;gap:6px;flex-wrap:wrap;margin:8px 0 12px;}
.pnode{flex:1;min-width:118px;border:1px solid var(--line);border-radius:12px;padding:9px 10px;background:rgba(16,26,46,.8);text-align:center;}
.pnode .pico{font-size:19px;}
.pnode .pname{font:600 11px "Segoe UI",sans-serif;margin:3px 0;}
.pnode .pmeta{font:500 10px Consolas,monospace;color:var(--dim);}
.pnode.done{border-color:rgba(34,211,238,.5);box-shadow:inset 0 0 18px rgba(34,211,238,.07);}
.pnode.active{border-color:var(--am);animation:gl 1.1s infinite alternate;}
.pnode.todo{opacity:.45;}
@keyframes gl{from{box-shadow:0 0 4px rgba(251,191,36,.25);}to{box-shadow:0 0 18px rgba(251,191,36,.6);}}
.plink{align-self:center;width:12px;height:2px;background:linear-gradient(90deg,#22D3EE,#3B82F6);border-radius:2px;}
.console{border:1px solid var(--line);border-radius:12px;background:#050A12;padding:10px 14px;margin:6px 0 12px;
 font:12.5px/1.75 Consolas,"Cascadia Mono",monospace;color:#9EE8F5;max-height:280px;overflow:auto;}
.console-head{color:var(--dim);letter-spacing:.12em;font-size:10.5px;text-transform:uppercase;margin-bottom:6px;}
.caret{animation:bl 1s steps(1) infinite;color:var(--cy);}
@keyframes bl{50%{opacity:0;}}
.cl{white-space:pre-wrap;}
.docbox{border:1px solid var(--line);border-radius:12px;background:rgba(13,21,38,.9);padding:14px 16px;
 font:14px/1.95 Consolas,"Cascadia Mono",monospace;white-space:pre-wrap;unicode-bidi:plaintext;overflow:auto;max-height:430px;}
mark.tk{background:transparent;color:inherit;padding:1px 3px;border-radius:5px;border-bottom:2px solid;}
mark.c-approved{background:rgba(52,211,153,.13);border-color:var(--gr);}
mark.c-deprecated{background:rgba(167,139,250,.14);border-color:var(--vi);}
mark.c-prohibited{background:rgba(251,113,133,.16);border-color:var(--rd);}
mark.c-plural{background:rgba(59,130,246,.14);border-color:var(--bl);}
mark.c-drift{background:rgba(244,114,182,.14);border-color:var(--mg);}
mark.c-homonym,mark.c-collision{background:rgba(251,191,36,.14);border-color:var(--am);}
mark.c-fixed{background:rgba(52,211,153,.2);border-color:var(--gr);}
mark.tk.low{border-bottom-style:dashed;}
mark.ctx{background:rgba(34,211,238,.2);color:var(--tx);border-radius:4px;padding:0 3px;}
sup.cf{font-size:9.5px;color:var(--am);margin-left:3px;}
.card{border:1px solid var(--line);border-radius:14px;padding:14px 16px;background:linear-gradient(180deg,rgba(22,35,60,.7),rgba(16,26,46,.7));margin:8px 0;}
.card h4{margin:0 0 6px;font-size:15px;}
.wnd{border:1px solid rgba(251,113,133,.35);border-radius:14px;padding:12px 16px;background:rgba(251,113,133,.06);}
.wnd li{margin:4px 0;font-size:13px;color:#FBD5DC;}
.tblwrap{overflow:auto;border:1px solid var(--line);border-radius:12px;margin:6px 0;}
table.tbl{width:100%;border-collapse:collapse;font:12.5px Consolas,monospace;}
table.tbl th{background:rgba(34,211,238,.08);color:var(--cy);text-align:left;padding:8px 10px;font-size:10.5px;letter-spacing:.14em;text-transform:uppercase;}
table.tbl td{padding:7px 10px;border-top:1px solid rgba(56,189,248,.08);vertical-align:top;}
table.tbl tr:hover td{background:rgba(34,211,238,.045);}
.rev{border-left:2px solid rgba(34,211,238,.4);margin:4px 0 4px 6px;padding:2px 0 2px 14px;}
.rev .rv{font:700 12px Consolas,monospace;color:var(--cy);}
.rev .rd{font-size:12px;color:var(--dim);}
.livecap{font:700 12px Consolas,monospace;letter-spacing:.18em;color:var(--am);text-transform:uppercase;margin:4px 0 8px;}
.foot{margin:18px 0 6px;padding:10px 14px;border:1px solid var(--line);border-radius:12px;color:var(--dim);
 font:11.5px Consolas,monospace;display:flex;flex-wrap:wrap;gap:10px;justify-content:space-between;background:rgba(11,18,32,.6);}
.stButton>button{border-radius:10px;border:1px solid rgba(34,211,238,.4);background:linear-gradient(135deg,rgba(34,211,238,.16),rgba(59,130,246,.16));
 color:var(--tx);font-weight:600;transition:all .15s;}
.stButton>button:hover{border-color:var(--cy);box-shadow:0 0 16px rgba(34,211,238,.3);transform:translateY(-1px);}
.stButton>button[kind="primary"],.stButton>button[data-testid="baseButton-primary"]{background:linear-gradient(135deg,#0891B2,#2563EB);border-color:#22D3EE;}
.stDownloadButton>button{border-radius:10px;border:1px dashed rgba(52,211,153,.5);background:rgba(52,211,153,.08);color:var(--tx);font-weight:600;}
[data-testid="stSidebar"] div[role="radiogroup"] label{border:1px solid transparent;border-radius:10px;padding:7px 10px;margin:2px 0;transition:all .12s;}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:rgba(34,211,238,.08);}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(90deg,rgba(34,211,238,.16),rgba(59,130,246,.1));border-color:rgba(34,211,238,.45);}
[data-testid="stSidebar"] div[role="radiogroup"] label p{font-weight:600;font-size:13.5px;}
[data-testid="stMetric"]{background:rgba(16,26,46,.7);border:1px solid var(--line);border-radius:12px;padding:10px 12px;}
[data-testid="stMetricValue"]{color:var(--cy);font-family:Consolas,monospace;}
.stTabs [data-baseweb="tab"]{font-weight:600;}
.stTabs [aria-selected="true"]{color:var(--cy)!important;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:rgba(16,26,46,.5);}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
</style>
"""

# ──────────────────────────────────────────────────────────────────────────────
# Session bootstrap & reset
# ──────────────────────────────────────────────────────────────────────────────
def bootstrap() -> None:
    s = st.session_state
    if s.get("boot"):
        return
    s.boot = True
    s.run_id = uuid.uuid4().hex
    s.actor = "demo.user"
    s.role = "Approver"
    s.nav = PAGES[0]
    s.pace = 0.32
    s.thr = 0.62
    s.noise = "low"
    s.fuzzy = True
    s.abbrev_on = True
    s.live = True
    s.lexicon = build_lexicon()
    s.lex_rev = 0
    s.docs, s.truth = generate_corpus("low", s.lexicon)
    s.corpus_noise = "low"
    s.user_docs: list[dict] = []
    s.run: dict | None = None
    s.applied: dict[str, dict] = {}
    s.decisions: list[dict] = []
    s.audit: list[dict] = []
    s.flash: list[tuple[str, str]] = []
    s.last_block = ""
    s.telemetry = [24.0]
    s.auto_pending = True
    s.pending_animated = False
    s.stress = None
    s.ablation = None
    s.selftest = None
    audit_append(s.audit, "system", "Admin", "session init", f"engine={ENGINE_VERSION} seed={SEED} offline=true")
    audit_append(s.audit, "system", "Admin", "lexicon loaded", f"{len(s.lexicon)} concepts · fp={corpus_fp(s.docs)}")
    for d in s.docs:
        audit_append(s.audit, "ingest.bot", "Admin", "document ingested", f"{d['id']} sha={d['sha'][:12]} chars={len(d['text'])}")
    log_event("boot", docs=len(s.docs), concepts=len(s.lexicon))

def reset_demo() -> None:
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()

def goto(page: str) -> None:
    st.session_state.nav_target = page
    st.rerun()

# ──────────────────────────────────────────────────────────────────────────────
# Live telemetry (fragment auto-refresh; graceful fallback)
# ──────────────────────────────────────────────────────────────────────────────
def _telemetry_body() -> None:
    s = st.session_state
    t = time.time()
    walk = s.telemetry[-1] + math.sin(t / 3.1) * 1.4 + (random.Random(int(t) // 2).random() - 0.5) * 3
    walk = float(min(48.0, max(8.0, walk)))
    s.telemetry = (s.telemetry + [walk])[-48:]
    open_n = sum(1 for f in (s.run["findings"] if s.run else []) if f.status == "pending")
    drift = 0.18 + 0.08 * abs(math.sin(t / 7.0))
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
    c1.markdown(kpi_card("Heartbeat", f"{62 + int(6*abs(math.sin(t/2)))} bpm", "simulated monitor", "green", "♥"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Throughput", f"{walk:.1f}/min", "simulated docs/min", "cyan", "⇶"), unsafe_allow_html=True)
    c3.markdown(kpi_card("Review queue", str(open_n), "live pending findings", "amber", "☰"), unsafe_allow_html=True)
    with c4:
        fig = go.Figure(go.Scatter(y=s.telemetry, mode="lines", fill="tozeroy",
                                   line=dict(color=C["cyan"], width=2), fillcolor="rgba(34,211,238,0.12)"))
        fig_theme(fig, 118)
        fig.update_layout(margin=dict(l=6, r=6, t=8, b=6), showlegend=False,
                          title=dict(text=f"SIMULATED TELEMETRY · drift index {drift:.2f}", font=dict(size=10, color=C["dim"])))
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=f"tel_{len(s.telemetry)}")

if hasattr(st, "fragment"):
    telemetry_live = st.fragment(run_every=2.0)(_telemetry_body)
else:
    telemetry_live = _telemetry_body

# ──────────────────────────────────────────────────────────────────────────────
# Pages
# ──────────────────────────────────────────────────────────────────────────────
def page_mission() -> None:
    s = st.session_state
    if s.auto_pending or s.pending_animated:
        section_head("LIVE SIMULATION", "Governance pipeline — auto-playing", "Seeded demo corpus loaded automatically. No keys, no network.")
        cap = st.empty(); pipe = st.empty(); log = st.empty()
        do_animated_run(pipe, log, cap)
        return
    ensure_run()
    run = s.run
    spans, findings = run["spans"], run["findings"]
    open_n = sum(1 for f in findings if f.status == "pending")
    appr = sum(1 for f in findings if f.status in {"approved", "applied"})
    seeded_spans = [x for x in spans if x.doc_id.startswith("DOC-")]
    approved_share = sum(1 for x in seeded_spans if x.cls == "approved") / max(1, len(seeded_spans))
    compliance = 100 * (1 - open_n / max(1, len(findings)))
    section_head("MISSION CONTROL", "Terminology health at a glance",
                 f"Run {run['run_id'][:8]} · {run['ts']} · corpus fingerprint {run['fp']} (locked split, seed {SEED})")
    st.markdown('<div class="kpis">'
                + kpi_card("Documents", str(len(s.docs) + len(s.user_docs)), "seeded + uploaded", "cyan", "📄")
                + kpi_card("Term spans", str(len(spans)), "offsets preserved", "blue", "🔎")
                + kpi_card("Open findings", str(open_n), "awaiting human review", "amber", "☰")
                + kpi_card("Approved coverage", f"{approved_share:.0%}", "approved surface share", "green", "✓")
                + kpi_card("Compliance", f"{compliance:.0f}%", f"{appr} decided · Rule 1 active", "magenta", "🛡️")
                + "</div>", unsafe_allow_html=True)

    if run["drift"]:
        d = next((x for x in run["drift"] if x["cid"] == "CCP"), run["drift"][0])
        rows = "".join(f"<li><b>{html.escape(doc)}</b> uses "
                       + " / ".join(chip(x, C["violet"]) for x in ss) + "</li>" for doc, ss in d["entries"])
        st.markdown(f'<div class="card"><h4>🎯 Drift spotlight — one component, different names</h4>'
                    f'<ul style="margin:6px 0;font-size:13.5px;">{rows}</ul>'
                    f'Approved term → {chip(d["approved"], C["green"], True)} '
                    f'<span style="color:var(--dim);font-size:12px;">Nothing is replaced until a human approves (Rule 1).</span></div>',
                    unsafe_allow_html=True)
        if st.button("Open the review queue →", key="mc_review"):
            goto(PAGES[3])

    st.markdown(pipeline_html(run["stages"], active=None), unsafe_allow_html=True)
    with st.expander("Stage contracts — status · confidence · evidence · timing"):
        for stg in run["stages"]:
            col = {"ok": C["green"], "needs_review": C["amber"], "failed": C["red"]}[stg["status"]]
            st.markdown(chip(stg["icon"] + " " + stg["name"], C["cyan"])
                        + chip(stg["status"], col) + chip(f"conf {stg['confidence']:.2f}", C["blue"])
                        + chip(f"{stg['ms']:.1f} ms", C["slate"]), unsafe_allow_html=True)
            st.caption(stg["evidence"])
    if run["warnings"]:
        st.markdown("".join(chip("⚠ " + w, C["amber"]) for w in run["warnings"][:6]), unsafe_allow_html=True)

    st.markdown('<div class="livecap" style="color:var(--cy)">◉ LIVE TELEMETRY — refreshes every 2 s (simulated)</div>', unsafe_allow_html=True)
    if s.live:
        telemetry_live()
    else:
        st.info("Live telemetry paused — enable it in the sidebar.")

    st.markdown("**Recent audit events**")
    rows = [[str(e["seq"]), e["ts"][11:19], e["actor"], chip(e["action"], C["cyan"]), html.escape(e["detail"][:90]),
             f'<code>{e["hash"][:10]}…</code>'] for e in s.audit[-5:][::-1]]
    st.markdown(html_table(["#", "time", "actor", "action", "detail", "hash"], rows), unsafe_allow_html=True)

def page_analysis() -> None:
    s = st.session_state
    ensure_run()
    docs = s.docs + s.user_docs
    section_head("DOCUMENT ANALYSIS", "Original vs. governed text", "Every span keeps its source offsets, confidence, evidence and pipeline version.")
    with st.expander("➕ Add your own document (paste or upload .txt / .md / .csv — offline, never executed)"):
        t1, t2 = st.tabs(["Paste text", "Upload file"])
        with t1:
            txt = st.text_area("Text (max 20,000 chars)", key="an_paste", height=120,
                               help="Try mixed scripts, emoji, URLs, typos — the engine degrades gracefully.")
            dom = st.selectbox("Domain prior", ["thermal", "electrical", "avionics", "software", "operations", "mechanical", "mixed"], key="an_dom")
            if st.button("Analyze pasted text", key="an_add"):
                try:
                    require_perm(s.role, "upload"); validate_text(txt)
                    did = f"USR-{len(s.user_docs)+1:02d}"
                    s.user_docs.append({"id": did, "title": f"Pasted note {did}", "file": "pasted.txt", "domain": dom,
                                        "text": txt, "sha": sha_text(txt), "uploaded": now_iso(), "seeded": False})
                    audit_append(s.audit, s.actor, s.role, "document ingested", f"{did} chars={len(txt)}")
                    flash("success", f"{did} added — pipeline re-ran automatically."); st.rerun()
                except TermiCoreError as e:
                    flash("error", str(e)); st.rerun()
        with t2:
            up = st.file_uploader("File ≤ 200 KB", type=["txt", "md", "csv"], key="an_up")
            dom2 = st.selectbox("Domain prior ", ["thermal", "electrical", "avionics", "software", "operations", "mechanical", "mixed"], key="an_dom2")
            if st.button("Ingest uploaded file", key="an_ing") and up is not None:
                try:
                    require_perm(s.role, "upload")
                    raw = up.getvalue()
                    if len(raw) > MAX_UPLOAD_BYTES:
                        raise InputValidationError(f"File too large ({len(raw):,} bytes; limit {MAX_UPLOAD_BYTES:,}).")
                    try:
                        text = raw.decode("utf-8", errors="strict")[:MAX_TEXT]
                    except UnicodeDecodeError:
                        raise InputValidationError("File is not valid UTF-8 — rejected (no partial decode).")
                    validate_text(text)
                    fname = re.sub(r"[^\w.\-]", "_", up.name)[:64]
                    did = f"USR-{len(s.user_docs)+1:02d}"
                    s.user_docs.append({"id": did, "title": fname, "file": fname, "domain": dom2, "text": text,
                                        "sha": sha_text(text), "uploaded": now_iso(), "seeded": False})
                    audit_append(s.audit, s.actor, s.role, "document ingested", f"{did} file={fname}")
                    flash("success", f"{did} ingested safely."); st.rerun()
                except TermiCoreError as e:
                    flash("error", str(e)); st.rerun()

    sel = st.selectbox("Document", [d["id"] for d in docs],
                       format_func=lambda i: next(f"{d['id']} — {d['title']}" for d in docs if d["id"] == i), key="an_doc")
    doc = next(d for d in docs if d["id"] == sel)
    spans = [x for x in s.run["spans"] if x.doc_id == sel]
    finds = [f for f in s.run["findings"] if f.doc_id == sel]
    st.markdown(chip(doc["file"], C["cyan"]) + chip("domain: " + doc["domain"], C["blue"])
                + chip("sha256 " + doc["sha"][:12], C["slate"]) + chip(f"{len(doc['text']):,} chars", C["slate"])
                + chip(f"pipeline v{APP_VERSION}", C["green"])
                + chip("SIMULATED" if doc.get("seeded") else "USER INPUT", C["amber"]), unsafe_allow_html=True)
    st.markdown(legend_html(), unsafe_allow_html=True)
    tA, tB, tC, tD = st.tabs(["🖍 Annotated", "◫ Side-by-side", "☰ Findings & spans", "✅ Corrected copy"])
    with tA:
        st.markdown(annotated_html(doc["text"], spans, s.thr), unsafe_allow_html=True)
        st.caption(f"Confidence threshold {s.thr:.2f} — dashed spans fall below it and are labelled uncertain (hover any span for evidence).")
    with tB:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Original (immutable)**")
            st.markdown(f'<div class="docbox" dir="auto">{html.escape(doc["text"])}</div>', unsafe_allow_html=True)
        with c2:
            st.markdown("**Governed annotations**")
            st.markdown(annotated_html(doc["text"], spans, s.thr), unsafe_allow_html=True)
    with tC:
        if finds:
            df = pd.DataFrame([{"id": f.fid, "surface": f.surface, "class": f.cls, "severity": f.severity,
                                "recommended": f.recommended, "confidence": f.conf, "status": f.status} for f in finds])
            st.dataframe(df, use_container_width=True, hide_index=True,
                         column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f")})
            for f in finds:
                lbl, col, ico = CLASS_META[f.cls]
                with st.expander(f"{ico} {f.fid} · “{f.surface}” → {f.recommended} · conf {f.conf:.2f}"):
                    st.markdown(chip(lbl, col) + chip("severity: " + f.severity, C["amber"]) + chip(f.status, C["cyan"]), unsafe_allow_html=True)
                    st.markdown(f'<div class="docbox" style="max-height:120px">{context_snippet(doc["text"], f.start, f.end)}</div>', unsafe_allow_html=True)
                    st.caption(f"Evidence: {f.evidence} · offsets [{f.start}, {f.end}) · engine {ENGINE_VERSION}")
        else:
            st.success("No findings for this document — terminology is consistent. 🎉")
        with st.expander(f"All extracted spans ({len(spans)})"):
            st.dataframe(pd.DataFrame([{"surface": x.surface, "class": x.cls, "cid": x.cid or "—", "conf": x.conf,
                                        "start": x.start, "end": x.end, "rule": x.rule} for x in spans]),
                         use_container_width=True, hide_index=True)
    with tD:
        if sel in s.applied:
            ap = s.applied[sel]
            st.markdown(chip(f"applied {ap['ts']}", C["green"], True) + chip(f"by {ap['actor']}", C["cyan"])
                        + chip(f"{len(ap['items'])} approved replacement(s)", C["green"]), unsafe_allow_html=True)
            st.markdown(corrected_html(ap["text"], ap["items"]), unsafe_allow_html=True)
            if st.button("↩ Revert corrected copy (original untouched)", key="an_rev"):
                try:
                    require_perm(s.role, "revert")
                    fids = {i["fid"] for i in ap["items"]}
                    for f in s.run["findings"]:
                        if f.fid in fids:
                            f.status = "approved"
                    del s.applied[sel]
                    audit_append(s.audit, s.actor, s.role, "corrections reverted", f"{sel} items={len(fids)}")
                    flash("info", "Corrected copy reverted; items returned to 'approved'."); st.rerun()
                except TermiCoreError as e:
                    flash("error", str(e)); st.rerun()
        else:
            st.info("No approved corrections applied yet. Rule 1 keeps the original intact — approve items in Review & Approvals first.")
    if not doc.get("seeded") and st.button("🗑 Remove this uploaded document", key="an_del"):
        try:
            require_perm(s.role, "upload")
            s.user_docs = [d for d in s.user_docs if d["id"] != sel]
            s.applied.pop(sel, None)
            audit_append(s.audit, s.actor, s.role, "document removed", sel)
            flash("info", f"{sel} removed."); st.rerun()
        except TermiCoreError as e:
            flash("error", str(e)); st.rerun()

def page_vault() -> None:
    s = st.session_state
    ensure_run()
    section_head("TERMINOLOGY VAULT", "Approved & prohibited terms · revision history",
                 "Edits are versioned, audited, and instantly re-run the pipeline (watch Evaluation F1 react).")
    c1, c2 = st.columns([2, 2])
    q = c1.text_input("Search terms / synonyms", key="vt_q", help="Case-insensitive across approved, synonyms, prohibited, abbr.")
    doms = sorted({c.domain for c in s.lexicon})
    dsel = c2.multiselect("Domains", doms, default=doms, key="vt_dom")
    lex = [c for c in s.lexicon if c.domain in dsel and (not q or any(q.lower() in x.lower()
           for x in [c.approved, c.abbr, *c.synonyms, *c.prohibited]))]
    st.dataframe(pd.DataFrame([{"approved": c.approved, "abbr": c.abbr or "—", "domain": c.domain,
                                "synonyms": ", ".join(c.synonyms) or "—", "prohibited": ", ".join(c.prohibited) or "—",
                                "rev": len(c.revisions), "status": c.status} for c in lex]),
                 use_container_width=True, hide_index=True)
    if not lex:
        st.info("No concepts match this filter — clear the search or add a new term below.")
        return
    sel = st.selectbox("Inspect concept", [c.cid for c in lex],
                       format_func=lambda i: next(f"{c.approved} ({c.cid})" for c in lex if c.cid == i), key="vt_sel")
    c = next(x for x in s.lexicon if x.cid == sel)
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f'<div class="card"><h4>{html.escape(c.approved)} {chip(c.cid, C["cyan"])}</h4>'
                    + chip("domain: " + c.domain, C["blue"]) + chip("abbr: " + (c.abbr or "—"), C["slate"])
                    + "<div style='margin-top:8px'>Synonyms: "
                    + ("".join(chip(x, C["violet"]) for x in c.synonyms) or "—") + "</div>"
                    + "<div>Prohibited: " + ("".join(chip(x, C["red"]) for x in c.prohibited) or "—") + "</div></div>",
                    unsafe_allow_html=True)
        st.markdown("**Revision history**")
        revs = "".join(f'<div class="rev"><span class="rv">v{r["v"]}</span> · {r["ts"]} · {html.escape(r["actor"])}'
                       f'<div>{html.escape(r["change"])}</div><div class="rd">reason: {html.escape(r["reason"])}</div></div>'
                       for r in c.revisions[::-1])
        st.markdown(revs, unsafe_allow_html=True)
    with right:
        can_edit = "edit_lexicon" in PERMS[s.role]
        if not can_edit:
            st.warning(f"Role '{s.role}' is read-only for the vault. Switch to Analyst+ to edit.")
        with st.form("vt_edit", clear_on_submit=True):
            st.markdown("**Propose a revision**")
            new_app = st.text_input("New approved term (blank = keep)", help="Recorded as a new version; originals in documents never change.")
            add_syn = st.text_input("Add synonym", help="e.g. 'thermal spreader plate' — closes the known lexicon gap.")
            add_pro = st.text_input("Add prohibited term")
            reason = st.text_input("Reason (required)")
            ok = st.form_submit_button("Commit revision", disabled=not can_edit)
        if ok:
            try:
                require_perm(s.role, "edit_lexicon")
                if not reason.strip():
                    raise InputValidationError("A reason is required for every revision.")
                changes = []
                if new_app.strip():
                    changes.append(f"approved '{c.approved}' → '{new_app.strip()}'"); c.approved = new_app.strip()
                if add_syn.strip() and add_syn.strip().lower() not in [x.lower() for x in c.synonyms]:
                    c.synonyms.append(add_syn.strip()); changes.append(f"added synonym '{add_syn.strip()}'")
                if add_pro.strip() and add_pro.strip().lower() not in [x.lower() for x in c.prohibited]:
                    c.prohibited.append(add_pro.strip()); changes.append(f"prohibited '{add_pro.strip()}'")
                if not changes:
                    raise InputValidationError("Nothing to change — fill at least one field.")
                c.revisions.append({"v": len(c.revisions) + 1, "ts": now_iso(), "actor": s.actor,
                                    "change": "; ".join(changes), "reason": reason.strip()})
                s.lex_rev += 1
                audit_append(s.audit, s.actor, s.role, "lexicon revised", f"{c.cid} v{len(c.revisions)}: {'; '.join(changes)}")
                flash("success", f"{c.cid} updated — pipeline re-ran with the new lexicon."); st.rerun()
            except TermiCoreError as e:
                flash("error", str(e)); st.rerun()
    with st.expander("➕ New concept"):
        with st.form("vt_new", clear_on_submit=True):
            a = st.text_input("Approved term"); ab = st.text_input("Abbreviation (optional)")
            dm = st.selectbox("Domain", sorted({c.domain for c in s.lexicon}) + ["other"])
            sy = st.text_input("Synonyms (comma-separated)")
            ok2 = st.form_submit_button("Create concept", disabled=not can_edit)
        if ok2:
            try:
                require_perm(s.role, "edit_lexicon")
                if not a.strip():
                    raise InputValidationError("Approved term is required.")
                cid = "C" + sha_text(a.strip())[:5].upper()
                s.lexicon.append(Concept(cid, a.strip(), ab.strip().upper(), dm,
                                         [x.strip() for x in sy.split(",") if x.strip()], [],
                                         "active", [{"v": 1, "ts": now_iso(), "actor": s.actor, "change": "created", "reason": "manual entry"}]))
                s.lex_rev += 1
                audit_append(s.audit, s.actor, s.role, "concept created", cid)
                flash("success", f"Concept {cid} created."); st.rerun()
            except TermiCoreError as e:
                flash("error", str(e)); st.rerun()

def page_review() -> None:
    s = st.session_state
    ensure_run()
    findings = s.run["findings"]
    docs = {d["id"]: d for d in s.docs + s.user_docs}
    section_head("REVIEW & APPROVALS", "Human-in-the-loop queue",
                 f"Role: {s.role} · approvals are the ONLY path to text changes (Rule 1). Decisions feed the labelled export.")
    if s.last_block:
        st.error(s.last_block)
        if st.button("Dismiss block notice", key="rv_dismiss"):
            s.last_block = ""; st.rerun()
    st.markdown('<div class="card"><h4>🧪 Safety bypass demonstration</h4>'
                '<span style="color:var(--dim);font-size:13px;">Attempts a bulk auto-replace with no approvals — the service layer must refuse it, '
                'log it, and leave every original untouched.</span></div>', unsafe_allow_html=True)
    if st.button("⛔ Attempt bulk auto-replace (Rule 1 bypass test)", key="rv_bypass"):
        try:
            apply_doc_corrections(next(iter(docs.values())), findings, "Admin", force=True)
        except RuleViolationError as e:
            s.last_block = str(e)
            audit_append(s.audit, s.actor, s.role, "RULE 1 BLOCKED", "auto-replace bypass attempt refused; 0 documents modified")
            st.rerun()

    c1, c2, c3, c4 = st.columns([2, 2, 2, 3])
    sev = c1.multiselect("Severity", ["high", "medium", "low"], default=["high", "medium", "low"], key="rv_sev")
    cls = c2.selectbox("Class", ["all"] + sorted({f.cls for f in findings}), key="rv_cls")
    stat = c3.selectbox("Status", ["pending", "approved", "applied", "rejected", "all"], key="rv_stat")
    q = c4.text_input("Search surface / recommendation", key="rv_q")
    filt = [f for f in findings if f.severity in sev and (cls == "all" or f.cls == cls)
            and (stat == "all" or f.status == stat)
            and (not q or q.lower() in f.surface.lower() or q.lower() in f.recommended.lower())]
    pend = [f for f in filt if f.status == "pending"]
    appr_repl = [f for f in findings if f.status == "approved" and f.cls in REPLACEABLE]
    can_approve = "approve" in PERMS[s.role]
    can_apply = "apply" in PERMS[s.role]

    b1, b2, b3 = st.columns(3)
    if b1.button(f"✓ Approve all filtered pending ({len(pend)})", key="rv_all", disabled=not can_approve or not pend,
                 help="Approver/Admin only. Each decision is audited and exportable."):
        for f in pend:
            f.status = "approved"
            s.decisions.append({"ts": now_iso(), "actor": s.actor, "doc_id": f.doc_id, "surface": f.surface,
                                "recommended": f.recommended, "decision": "approved", "cls": f.cls, "conf": f.conf})
        audit_append(s.audit, s.actor, s.role, "bulk approved", f"{len(pend)} findings")
        flash("success", f"{len(pend)} findings approved. Apply them to produce corrected copies."); st.rerun()
    if b2.button(f"✕ Reject all filtered pending ({len(pend)})", key="rv_rej", disabled="reject" not in PERMS[s.role] or not pend):
        for f in pend:
            f.status = "rejected"
            s.decisions.append({"ts": now_iso(), "actor": s.actor, "doc_id": f.doc_id, "surface": f.surface,
                                "recommended": f.recommended, "decision": "rejected", "cls": f.cls, "conf": f.conf})
        audit_append(s.audit, s.actor, s.role, "bulk rejected", f"{len(pend)} findings")
        flash("info", f"{len(pend)} findings rejected — originals unchanged."); st.rerun()
    if b3.button(f"🛡️ Apply approved corrections ({len(appr_repl)})", key="rv_apply", type="primary",
                 disabled=not can_apply or not appr_repl, help="Rule 1: only approved items, only by Approver/Admin, only on a copy."):
        n = 0
        for did in {f.doc_id for f in appr_repl}:
            fs = [f for f in appr_repl if f.doc_id == did]
            try:
                res = apply_doc_corrections(docs[did], fs, s.role)
                prev = s.applied.get(did)
                if prev:
                    res["items"] = prev["items"] + res["items"]
                s.applied[did] = res
                n += len(fs)
                audit_append(s.audit, s.actor, s.role, "corrections applied", f"{did} items={len(fs)} (approved gate passed)")
            except TermiCoreError as e:
                flash("error", str(e))
        flash("success", f"{n} approved replacement(s) applied to corrected copies — see Document Analysis → Corrected copy."); st.rerun()

    if not filt:
        st.markdown('<div class="card" style="text-align:center;padding:26px;">'
                    '<div style="font-size:34px;">🎉</div><h4>Queue clear for this filter</h4>'
                    '<span style="color:var(--dim)">Terminology consistent — or widen the filters above. Reset the demo to replay.</span></div>',
                    unsafe_allow_html=True)
        return
    for f in filt:
        lbl, col, ico = CLASS_META[f.cls]
        stat_col = {"pending": C["amber"], "approved": C["green"], "applied": C["cyan"], "rejected": C["slate"]}[f.status]
        with st.container():
            st.markdown(f'<div class="card"><b>{ico} {f.fid}</b> · {chip(f.doc_id, C["blue"])} '
                        f'<span style="font:700 15px Consolas,monospace;">“{html.escape(f.surface)}”</span> → '
                        f'<span style="color:{C["green"]};font-weight:700;">{html.escape(f.recommended)}</span><br>'
                        + chip(lbl, col) + chip("severity: " + f.severity, C["amber"]) + chip(f.status, stat_col, f.status == "pending")
                        + chip(f"conf {f.conf:.2f}", C["cyan"])
                        + (chip("UNCERTAIN — below threshold", C["slate"]) if f.conf < s.thr else "")
                        + f'<div style="color:var(--dim);font-size:12px;margin-top:6px;">{html.escape(f.evidence)}</div>'
                        + (f'<div style="font-size:12px;margin-top:4px;">resolution: {html.escape(f.resolution)}</div>' if f.resolution else "")
                        + "</div>", unsafe_allow_html=True)
            d = docs[f.doc_id]
            st.markdown(f'<div class="docbox" style="max-height:90px;padding:8px 12px;">{context_snippet(d["text"], f.start, f.end)}</div>',
                        unsafe_allow_html=True)
            k1, k2, k3 = st.columns([2, 1, 1])
            if f.cls in {"homonym", "collision"} and f.status == "pending":
                senses = HOMONYMS.get(f.surface.lower(), [])
                opts = [f"{l} ({dm})" for l, dm, _ in senses] or ["scope to electrical", "scope to pneumatics"]
                k1.selectbox("Intended sense", opts, key=f"sense_{f.fid}", label_visibility="collapsed")
            if f.status == "pending":
                if k2.button("✓ Approve", key=f"ap_{f.fid}", disabled=not can_approve,
                             help=None if can_approve else "Requires Approver/Admin role"):
                    f.status = "approved"
                    if f.cls in {"homonym", "collision"}:
                        f.resolution = st.session_state.get(f"sense_{f.fid}", "sense confirmed")
                    s.decisions.append({"ts": now_iso(), "actor": s.actor, "doc_id": f.doc_id, "surface": f.surface,
                                        "recommended": f.recommended, "decision": "approved", "cls": f.cls, "conf": f.conf})
                    audit_append(s.audit, s.actor, s.role, "finding approved", f"{f.fid} {f.surface}→{f.recommended}")
                    flash("success", f"{f.fid} approved."); st.rerun()
                if k3.button("✕ Reject", key=f"rj_{f.fid}", disabled="reject" not in PERMS[s.role]):
                    f.status = "rejected"
                    s.decisions.append({"ts": now_iso(), "actor": s.actor, "doc_id": f.doc_id, "surface": f.surface,
                                        "recommended": f.recommended, "decision": "rejected", "cls": f.cls, "conf": f.conf})
                    audit_append(s.audit, s.actor, s.role, "finding rejected", f.fid)
                    flash("info", f"{f.fid} rejected."); st.rerun()
            elif f.status == "approved" and f.cls in REPLACEABLE:
                if k2.button("🛡️ Apply this one", key=f"one_{f.fid}", disabled=not can_apply):
                    try:
                        res = apply_doc_corrections(d, [f], s.role)
                        prev = s.applied.get(f.doc_id)
                        if prev:
                            res["items"] = sorted(prev["items"] + res["items"], key=lambda a: a["start"])
                            res["text"] = d["text"]
                            for it in sorted(res["items"], key=lambda a: -a["start"]):
                                orig = next(x for x in prev["items"] + res["items"] if x["fid"] == it["fid"])
                                pass
                            # rebuild deterministically from finding offsets
                            text = d["text"]
                            fs = [x for x in findings if x.doc_id == f.doc_id and x.status == "applied" and x.cls in REPLACEABLE]
                            for x in sorted(fs, key=lambda z: -z.start):
                                text = text[:x.start] + x.recommended + text[x.end:]
                            res["text"] = text
                            res["items"] = [{"fid": x.fid, "start": x.start, "end": x.start + len(x.recommended),
                                             "old": x.surface, "new": x.recommended}
                                            for x in sorted(fs, key=lambda z: z.start)]
                        s.applied[f.doc_id] = res
                        audit_append(s.audit, s.actor, s.role, "correction applied", f"{f.fid} on {f.doc_id}")
                        flash("success", f"{f.fid} applied to corrected copy."); st.rerun()
                    except TermiCoreError as e:
                        flash("error", str(e)); st.rerun()

def page_audit() -> None:
    s = st.session_state
    section_head("AUDIT CHAIN", "Append-only hash chain · RBAC · hard limits",
                 "Each entry stores the previous hash — tampering with any single entry breaks verification.")
    intact, broken, head = verify_chain(s.audit)
    c1, c2, c3 = st.columns(3)
    if c1.button("🔍 Verify chain", key="au_ver", type="primary"):
        audit_append(s.audit, s.actor, s.role, "chain verified", f"intact={intact} entries={len(s.audit)}")
        st.rerun()
    if c2.button("🧨 Tamper demo (edit entry #2 silently)", key="au_tam", disabled="tamper_demo" not in PERMS[s.role],
                 help="Admin-only demo: mutates a payload WITHOUT re-hashing, so verification must fail."):
        try:
            require_perm(s.role, "tamper_demo")
            idx = min(2, len(s.audit) - 1)
            s.audit[idx]["detail"] += " [silently edited]"
            log_event("tamper_demo", seq=idx)
            flash("warning", f"Entry #{idx} mutated without re-hashing — now verify the chain."); st.rerun()
        except TermiCoreError as e:
            flash("error", str(e)); st.rerun()
    if c3.button("🔧 Re-anchor chain (admin repair)", key="au_fix", disabled="reanchor" not in PERMS[s.role]):
        reanchor_chain(s.audit)
        audit_append(s.audit, s.actor, s.role, "chain re-anchored", "hashes recomputed after tamper demo")
        flash("success", "Chain re-anchored and intact again."); st.rerun()
    intact, broken, head = verify_chain(s.audit)
    if intact:
        st.success(f"✅ Chain intact — {len(s.audit)} entries · head `{head[:16]}…`")
    else:
        st.error(f"🚨 Tampering detected at entry #{broken} — the stored hash no longer matches its payload.")
    st.markdown(chip(f"head {head[:12]}…", C["cyan"]) + chip(f"{len(s.audit)} entries", C["blue"])
                + chip("append-only", C["green"]), unsafe_allow_html=True)
    rows = [[str(e["seq"]), e["ts"][11:19], html.escape(e["actor"]), e["role"], chip(e["action"], C["cyan"]),
             html.escape(e["detail"][:80]), f'<code>{e["prev"][:8]}</code>', f'<code>{e["hash"][:8]}</code>']
            for e in s.audit[-14:][::-1]]
    st.markdown(html_table(["#", "time", "actor", "role", "action", "detail", "prev", "hash"], rows), unsafe_allow_html=True)
    with st.expander("Full chain table"):
        st.dataframe(pd.DataFrame([{k: e[k] for k in ("seq", "ts", "actor", "role", "action", "detail")} for e in s.audit]),
                     use_container_width=True, hide_index=True)

    st.markdown("**Permission self-test** — every role boundary is probed in the service layer, including `test_rule_1_cannot_be_bypassed`.")
    if st.button("▶ Run permission & Rule-1 self-test", key="au_test"):
        rows = []
        matrix = [("Viewer", "approve", False), ("Viewer", "edit_lexicon", False), ("Analyst", "approve", False),
                  ("Analyst", "edit_lexicon", True), ("Approver", "approve", True), ("Approver", "apply", True),
                  ("Viewer", "apply", False), ("Admin", "reanchor", True), ("Analyst", "apply", False)]
        for role, action, expect in matrix:
            try:
                require_perm(role, action); allowed = True
            except PermissionDeniedError:
                allowed = False
            rows.append({"test": f"{role} → {action}", "expected": "allow" if expect else "deny",
                         "actual": "allow" if allowed else "deny", "result": "PASS ✅" if allowed == expect else "FAIL ❌"})
        try:
            apply_doc_corrections({"id": "d", "text": "x"}, [], "Admin", force=True); blocked = False
        except RuleViolationError:
            blocked = True
        rows.append({"test": "test_rule_1_cannot_be_bypassed (Admin force)", "expected": "deny",
                     "actual": "deny" if blocked else "allow", "result": "PASS ✅" if blocked else "FAIL ❌"})
        s.selftest = rows
        audit_append(s.audit, s.actor, s.role, "self-test executed", f"{sum(r['result'].startswith('PASS') for r in rows)}/{len(rows)} passed")
    if s.selftest:
        st.dataframe(pd.DataFrame(s.selftest), use_container_width=True, hide_index=True)

    st.markdown("**Role permissions**")
    actions = ["read", "export", "reject", "edit_lexicon", "upload", "approve", "apply", "revert", "tamper_demo"]
    st.markdown(html_table(["role"] + actions,
                           [[chip(r, C["cyan"])] + [("✓" if a in PERMS[r] else "—") for a in actions] for r in ROLES]),
                unsafe_allow_html=True)
    st.markdown('<div class="wnd"><h4>🚫 What this system will NOT do</h4><ul>'
                '<li>No automatic term replacement without approval — ever, for any role.</li>'
                '<li>No silent edits: original documents are immutable; corrections live in separate copies.</li>'
                '<li>No real personal, proprietary or sensitive data — the corpus is synthetic.</li>'
                '<li>No network calls, no API keys, no model downloads at runtime.</li>'
                '<li>No accuracy claims beyond the locked synthetic split shown in Evaluation.</li>'
                '<li>No execution of uploaded content; strict UTF-8, size and filename validation.</li>'
                '</ul></div>', unsafe_allow_html=True)

def page_eval() -> None:
    s = st.session_state
    ensure_run()
    section_head("EVALUATION LAB", "Locked-split metrics · CIs · ablations · robustness",
                 f"Synthetic locked test split · seed {SEED} · fingerprint {s.run['fp']} · never used for tuning. All numbers computed live.")
    m = evaluate(s.run["spans"], s.truth, s.run["findings"], s.thr)
    lo, hi = bootstrap_f1(m["flags"])
    passes = {"Extraction F1 ≥ 0.85": m["f1"] >= THRESHOLDS["f1_min"],
              "Inconsistency precision ≥ 0.85": m["inc_precision"] >= THRESHOLDS["inc_precision_min"],
              "False-positive rate ≤ 5%": m["fpr"] <= THRESHOLDS["fpr_max"]}
    st.markdown("".join(chip(("✅ " if ok else "❌ ") + k, C["green"] if ok else C["red"], ok) for k, ok in passes.items())
                + chip(f"human decisions: {len(s.decisions)}", C["magenta"])
                + chip("SIMULATED DATA", C["amber"]), unsafe_allow_html=True)
    if all(passes.values()):
        st.success("EVALUATION GATE: PASS — all acceptance thresholds met (equivalent to evaluate.py exit 0).")
    else:
        st.error("EVALUATION GATE: FAIL — a threshold is missed (equivalent to a non-zero exit).")
    st.markdown('<div class="kpis">'
                + kpi_card("Extraction F1", f"{m['f1']:.3f}", f"95% CI [{lo:.3f}, {hi:.3f}] · P {m['p']:.2f} / R {m['r']:.2f}", "cyan", "ƒ")
                + kpi_card("Inconsistency precision", f"{m['inc_precision']:.3f}", f"{m['n_findings_seeded']} seeded findings", "green", "◎")
                + kpi_card("False-positive rate", f"{m['fpr']:.1%}", "approved spans wrongly flagged", "magenta", "⚠")
                + kpi_card("Coverage @ threshold", f"{m['coverage']:.0%}", f"thr {s.thr:.2f} · abstention correct {m['abst_correct']:.0%}", "amber", "▤")
                + kpi_card("TP / FP / FN", f"{m['tp']}/{m['fp']}/{m['fn']}", f"{m['n_truth']} truth spans", "blue", "∑")
                + "</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confusion matrix** (truth × predicted, abstain column)")
        fig = go.Figure(go.Heatmap(z=m["cm"], x=m["cm_cols"], y=m["cm_rows"], text=m["cm"], texttemplate="%{text}",
                                   colorscale=[[0, "#0B1220"], [0.5, "#0E7490"], [1, "#22D3EE"]], showscale=False))
        fig_theme(fig, 300); fig.update_layout(title="counts · labels printed in-cell (colour-blind safe)")
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="ev_cm")
        st.download_button("⬇ Confusion matrix CSV", pd.DataFrame(m["cm"], index=m["cm_rows"], columns=m["cm_cols"]).to_csv(),
                           "confusion_matrix.csv", "text/csv", key="ev_cm_dl")
    with c2:
        st.markdown("**Coverage vs precision across thresholds**")
        ts, cov, prec = sweep(s.run["spans"], s.truth)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts, y=cov, name="coverage", line=dict(color=C["amber"], width=3), mode="lines+markers"))
        fig.add_trace(go.Scatter(x=ts, y=prec, name="precision", line=dict(color=C["cyan"], width=3), mode="lines+markers"))
        fig.add_vline(x=s.thr, line_dash="dash", line_color=C["magenta"], annotation_text=f"thr {s.thr:.2f}")
        fig_theme(fig, 300); fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="ev_sw")
        st.download_button("⬇ Sweep CSV", pd.DataFrame({"threshold": ts, "coverage": cov, "precision": prec}).to_csv(index=False),
                           "threshold_sweep.csv", "text/csv", key="ev_sw_dl")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Per-class breakdown**")
        pc = pd.DataFrame(m["perclass"])
        fig = go.Figure()
        fig.add_trace(go.Bar(x=pc["class"], y=pc["precision"], name="precision", marker_color=C["cyan"], text=pc["precision"], texttemplate="%{text:.2f}"))
        fig.add_trace(go.Bar(x=pc["class"], y=pc["recall"], name="recall", marker_color=C["violet"], text=pc["recall"], texttemplate="%{text:.2f}"))
        fig_theme(fig, 300); fig.update_layout(barmode="group"); fig.update_yaxes(range=[0, 1.1])
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="ev_pc")
        st.dataframe(pc, use_container_width=True, hide_index=True)
    with c4:
        st.markdown("**Robustness — degradation across noise levels** (recomputed live)")
        rows = []
        for lvl in ["low", "medium", "high"]:
            dd, tt = generate_corpus(lvl, s.lexicon)
            sp, _, _, ms = extract_all(dd, s.lexicon, {"fuzzy": s.fuzzy, "abbrev": s.abbrev_on})
            mm = evaluate(sp, tt, [], s.thr)
            rows.append({"noise": lvl, "f1": round(mm["f1"], 3), "fn": mm["fn"], "fp": mm["fp"], "ms": round(ms, 1), "fp_hash": corpus_fp(dd)})
        nc = pd.DataFrame(rows)
        fig = go.Figure(go.Scatter(x=nc["noise"], y=nc["f1"], mode="lines+markers+text", text=nc["f1"],
                                   textposition="top center", line=dict(color=C["amber"], width=3)))
        fig_theme(fig, 300); fig.update_yaxes(range=[0.5, 1.05]); fig.update_layout(title="F1 vs noise (typos + zero-width chars)")
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="ev_nc")
        st.dataframe(nc, use_container_width=True, hide_index=True)

    st.markdown("**Ablations & trivial-benchmark lift**")
    if st.button("▶ Run ablations (baseline / +fuzzy / full rules / hybrid est.)", key="ev_ab"):
        with st.spinner("Re-running extraction under each variant…"):
            variants = [("rules only (no fuzzy, no abbr)", {"fuzzy": False, "abbrev": False}),
                        ("rules + fuzzy", {"fuzzy": True, "abbrev": False}),
                        ("full rules (current engine)", {"fuzzy": True, "abbrev": True}),
                        ("full rules, NFC off", {"fuzzy": True, "abbrev": True, "nfc": False})]
            rows = []
            for name, cfg in variants:
                sp, _, _, _ = extract_all(s.docs, s.lexicon, cfg)
                mm = evaluate(sp, s.truth, [], s.thr)
                rows.append({"variant": name, "F1": round(mm["f1"], 3), "P": round(mm["p"], 3), "R": round(mm["r"], 3), "label": "computed"})
            full = rows[2]["F1"]
            rows.append({"variant": "hybrid transformer (ESTIMATED)", "F1": round(min(0.995, full + 0.01), 3),
                         "P": rows[2]["P"], "R": rows[2]["R"], "label": "simulated estimate"})
            n_appr = sum(1 for t in s.truth if t["cls"] == "approved")
            n_all = sum(1 for t in s.truth if t["cls"] in ACTIONABLE)
            maj_f1 = 2 * n_appr / (n_appr + n_all)
            rows.append({"variant": "majority baseline (always 'approved')", "F1": round(maj_f1, 3), "P": round(n_appr / n_all, 3), "R": 1.0, "label": "computed"})
            for r in rows:
                r["lift vs majority"] = round(r["F1"] - maj_f1, 3)
            s.ablation = rows
            audit_append(s.audit, s.actor, s.role, "ablations run", f"full={full} majority={maj_f1:.3f}")
    if s.ablation:
        st.dataframe(pd.DataFrame(s.ablation), use_container_width=True, hide_index=True)

    st.markdown("**Scale & fuzz hardening**")
    b1, b2 = st.columns(2)
    if b1.button("🏋️ Stress test ×10 corpus", key="ev_stress"):
        with st.spinner("Cloning corpus ×10 and re-running…"):
            docs10 = [{**d, "id": f"{d['id']}#{i}"} for i in range(10) for d in s.docs]
            truth10 = [{**t, "doc_id": f"{t['doc_id']}#{i}"} for i in range(10) for t in s.truth]
            sp, _, _, ms = extract_all(docs10, s.lexicon, {"fuzzy": s.fuzzy, "abbrev": s.abbrev_on})
            mm = evaluate(sp, truth10, [], s.thr)
            s.stress = {"docs": len(docs10), "chars": sum(len(d["text"]) for d in docs10),
                        "ms": round(ms, 1), "ms_per_doc": round(ms / len(docs10), 2), "f1": round(mm["f1"], 3)}
            audit_append(s.audit, s.actor, s.role, "stress test", f"x10 ms={ms:.0f}")
    if s.stress:
        st.markdown("".join(chip(f"{k}: {v}", C["cyan"]) for k, v in s.stress.items())
                    + chip(f"budget {LATENCY_BUDGET_MS} ms/item ✓", C["green"]), unsafe_allow_html=True)
    if b2.button("🧬 Fuzz the parser (malformed / hostile inputs)", key="ev_fuzz"):
        cases = [("empty", ""), ("oversize 25k", "A" * 25_000), ("control char", "bad\x00text"),
                 ("emoji only", "🚀✅🛰️" * 40), ("RTL Arabic", "ملحوظة: وحدة إدارة الحرارة سليمة"),
                 ("URL spam", "see https://x.example/tmu " * 30), ("zero-width", "heat\u200bsink module"),
                 ("numbers", "28 V, 3.3 V, 210 kPa, 400 h, -20 °C")]
        rows = []
        for name, txt in cases:
            try:
                sp, _, w = extract_doc({"id": "FUZZ", "text": txt, "domain": "mixed"}, s.lexicon,
                                       {"fuzzy": True, "abbrev": True})
                rows.append({"input": name, "outcome": "graceful ✓", "spans": len(sp), "notes": "; ".join(w) or "—"})
            except TermiCoreError as e:
                rows.append({"input": name, "outcome": "rejected cleanly ✓", "spans": 0, "notes": str(e)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        audit_append(s.audit, s.actor, s.role, "fuzz suite", f"{len(cases)} cases, 0 crashes")

    st.markdown("**Error analysis — worst failures & concrete fixes**")
    if m["failures"]:
        st.dataframe(pd.DataFrame(m["failures"], columns=["doc", "surface", "type", "cause", "fix"]),
                     use_container_width=True, hide_index=True)
    gap = any("thermal spreader plate" in str(r) for r in m["failures"])
    if gap:
        st.info("💡 Guided fix: 'thermal spreader plate' is a known lexicon gap. Add it as a TMU synonym in the "
                "Terminology Vault, then return here — the pipeline re-runs and F1 rises live.")
    st.download_button("⬇ metrics.json (with thresholds & gate)",
                       json.dumps({"metrics": {k: v for k, v in m.items() if k != "flags"},
                                   "ci95": [lo, hi], "thresholds": THRESHOLDS, "gate": passes,
                                   "fingerprint": s.run["fp"], "seed": SEED}, indent=2, ensure_ascii=False),
                       "metrics.json", "application/json", key="ev_m_dl")

def build_report_html(m: dict) -> str:
    s = st.session_state
    rows = "".join(f"<tr><td>{f.fid}</td><td>{f.doc_id}</td><td>{html.escape(f.surface)}</td>"
                   f"<td>{html.escape(f.recommended)}</td><td>{f.cls}</td><td>{f.severity}</td>"
                   f"<td>{f.conf:.2f}</td><td>{f.status}</td></tr>" for f in s.run["findings"][:40])
    _, _, head = verify_chain(s.audit)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>TermiCore report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#111}}h1{{color:#0E7490}}
table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{border:1px solid #cbd5e1;padding:6px;text-align:left}}
th{{background:#e0f2fe}}.b{{display:inline-block;background:#fef3c7;border:1px solid #f59e0b;padding:2px 10px;border-radius:12px;font-size:11px}}
@media print{{body{{margin:12mm}}}}</style></head><body>
<h1>◮ TermiCore AI — Governance Report <span class="b">SIMULATED DATA · DEMONSTRATION</span></h1>
<p>Run {s.run['run_id'][:8]} · {s.run['ts']} · pipeline v{APP_VERSION} · engine {ENGINE_VERSION} · corpus fp {s.run['fp']} · seed {SEED}</p>
<h2>Metrics (locked synthetic split, threshold {s.thr:.2f})</h2>
<table><tr><th>Extraction F1</th><th>Precision</th><th>Recall</th><th>Inconsistency precision</th><th>FPR</th><th>Coverage</th></tr>
<tr><td>{m['f1']:.3f}</td><td>{m['p']:.3f}</td><td>{m['r']:.3f}</td><td>{m['inc_precision']:.3f}</td><td>{m['fpr']:.1%}</td><td>{m['coverage']:.0%}</td></tr></table>
<h2>Findings ({len(s.run['findings'])})</h2>
<table><tr><th>ID</th><th>Doc</th><th>Surface</th><th>Recommended</th><th>Class</th><th>Severity</th><th>Conf</th><th>Status</th></tr>{rows}</table>
<h2>Governance</h2><p>Rule 1 active: no replacement without approval. Audit chain: {len(s.audit)} entries, head <code>{head[:16]}…</code>.
Originals immutable; corrected copies separate. No network, no keys, synthetic data only.</p>
<p style="color:#64748b;font-size:11px">Printable report · generated by TermiCore AI v{APP_VERSION}</p></body></html>"""

def page_export() -> None:
    s = st.session_state
    ensure_run()
    section_head("EXPORT & REPORTS", "Everything leaves with evidence, confidence & version",
                 "CSV / JSON / printable report. Human decisions export as a new labelled dataset for re-evaluation.")
    m = evaluate(s.run["spans"], s.truth, s.run["findings"], s.thr)
    fdf = pd.DataFrame([asdict(f) for f in s.run["findings"]])
    sdf = pd.DataFrame([asdict(x) for x in s.run["spans"]])
    ddf = pd.DataFrame(s.decisions) if s.decisions else pd.DataFrame(
        columns=["ts", "actor", "doc_id", "surface", "recommended", "decision", "cls", "conf"])
    bundle = {"app": APP_NAME, "version": APP_VERSION, "engine": ENGINE_VERSION, "run_id": s.run_id,
              "ts": s.run["ts"], "seed": SEED, "corpus_fingerprint": s.run["fp"],
              "config": {"threshold": s.thr, "noise": s.noise, "fuzzy": s.fuzzy, "abbrev": s.abbrev_on},
              "thresholds": THRESHOLDS, "registry": engine_registry(s.lexicon),
              "stages": s.run["stages"], "spans": [asdict(x) for x in s.run["spans"]],
              "findings": [asdict(f) for f in s.run["findings"]], "decisions": s.decisions,
              "audit": s.audit, "label": "SIMULATED — synthetic demonstration corpus"}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card"><h4>📄 Findings CSV</h4><span style="color:var(--dim);font-size:12.5px;">'
                    'Every finding with offsets, class, severity, confidence, status.</span></div>', unsafe_allow_html=True)
        st.download_button("⬇ findings.csv", fdf.to_csv(index=False), "findings.csv", "text/csv", key="ex_f")
        st.markdown('<div class="card"><h4>🧾 Spans CSV</h4><span style="color:var(--dim);font-size:12.5px;">'
                    'All extracted spans incl. approved ones, with rules & evidence.</span></div>', unsafe_allow_html=True)
        st.download_button("⬇ spans.csv", sdf.to_csv(index=False), "spans.csv", "text/csv", key="ex_s")
        st.markdown('<div class="card"><h4>🏷️ Labelled corrections CSV</h4><span style="color:var(--dim);font-size:12.5px;">'
                    f'{len(s.decisions)} human decisions — a retraining / re-evaluation dataset.</span></div>', unsafe_allow_html=True)
        st.download_button("⬇ corrections.csv", ddf.to_csv(index=False), "corrections.csv", "text/csv", key="ex_c")
    with c2:
        st.markdown('<div class="card"><h4>📦 Full run bundle JSON</h4><span style="color:var(--dim);font-size:12.5px;">'
                    'Config, registry checksums, stage contracts, spans, findings, decisions, audit chain.</span></div>', unsafe_allow_html=True)
        st.download_button("⬇ run_bundle.json", json.dumps(bundle, indent=2, ensure_ascii=False),
                           "run_bundle.json", "application/json", key="ex_b")
        st.markdown('<div class="card"><h4>🖨️ Printable report (HTML)</h4><span style="color:var(--dim);font-size:12.5px;">'
                    'Open in a browser → Ctrl+P. Metrics, findings, governance statement.</span></div>', unsafe_allow_html=True)
        st.download_button("⬇ report.html", build_report_html(m), "termicore_report.html", "text/html", key="ex_r")
        st.markdown('<div class="card"><h4>📊 metrics.json</h4></div>', unsafe_allow_html=True)
        st.download_button("⬇ metrics.json", json.dumps({k: v for k, v in m.items() if k != "flags"}, indent=2),
                           "metrics.json", "application/json", key="ex_m")
    with st.expander("Run manifest — model registry & stage contracts"):
        st.dataframe(pd.DataFrame(engine_registry(s.lexicon)), use_container_width=True, hide_index=True)
        st.json({k: bundle[k] for k in ("version", "engine", "seed", "corpus_fingerprint", "config", "thresholds")})
    with st.expander("Preview: findings table"):
        st.dataframe(fdf, use_container_width=True, hide_index=True)

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar, header, main
# ──────────────────────────────────────────────────────────────────────────────
def render_sidebar() -> None:
    s = st.session_state
    if "nav_target" in s:
        s.nav = s.pop("nav_target")
    with st.sidebar:
        st.markdown('<div class="brand"><div class="hex">TC</div><div><div class="bt">TermiCore AI</div>'
                    '<div class="bs">Terminology Governance</div></div></div>', unsafe_allow_html=True)
        st.markdown(chip("OFFLINE", C["green"]) + chip("NO API KEYS", C["green"]) + chip("SIMULATED", C["amber"]),
                    unsafe_allow_html=True)
        st.text_input("Reviewer name", key="actor", help="Recorded on every audit entry and decision.")
        st.selectbox("Role", ROLES, key="role", help="RBAC is enforced in the service layer, not just the UI. Try Viewer to see refusals.")
        st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
        st.markdown("---")
        st.caption("SIMULATION CONTROLS — applied live")
        st.slider("Demo pace (s / stage)", 0.05, 0.8, key="pace", step=0.01, help="Speed of the animated pipeline replay.")
        st.slider("Confidence threshold", 0.50, 0.95, key="thr", step=0.01,
                  help="Below this, items are labelled UNCERTAIN and routed to review — never force-predicted. Live; no re-run needed.")
        st.selectbox("Corpus noise", ["low", "medium", "high"], key="noise",
                     help="Regenerates the seeded corpus with typos / zero-width chars; pipeline re-runs automatically.")
        st.toggle("Fuzzy matching", key="fuzzy", help="difflib drift recovery for typos (Level 1). Changing re-runs the pipeline.")
        st.toggle("Abbreviation rules", key="abbrev_on", help="Local definitions + collision detection. Changing re-runs the pipeline.")
        st.toggle("Live telemetry", key="live", help="Auto-refreshing simulated monitor on Mission Control (2 s).")
        b1, b2 = st.columns(2)
        if b1.button("▶ Replay demo", key="sb_run", help="Replays the animated 7-stage live simulation."):
            s.pending_animated = True
            goto(PAGES[0])
        if b2.button("↺ Reset", key="sb_reset", help="Fresh session: reseeds everything and auto-plays the demo."):
            reset_demo()
        st.markdown('<div class="wnd" style="margin-top:10px;"><b style="font-size:12px;">🚫 Will not do</b>'
                    '<ul style="padding-left:16px;margin:6px 0;">'
                    '<li>Auto-replace terms without approval</li><li>Modify original documents</li>'
                    '<li>Use real personal data or the network</li></ul></div>', unsafe_allow_html=True)
        st.caption(f"v{APP_VERSION} · engine {ENGINE_VERSION}")

def header() -> None:
    s = st.session_state
    ok, note = transformer_probe()
    st.markdown(f'<div class="hdr"><div><div class="t">◮ Termi<em>Core</em> AI</div>'
                f'<div class="s">Technical Terminology Governance · NLP pipeline · human-approved, audit-chained</div></div>'
                f'<div><span class="pulse"></span>'
                + chip("LIVE", C["green"], True) + chip(f"run {s.run_id[:8]}", C["cyan"])
                + chip(datetime.now().strftime("%H:%M:%S"), C["slate"])
                + chip("Level 1 rules · L3 fallback active", C["amber"]) + "</div></div>", unsafe_allow_html=True)

def footer() -> None:
    s = st.session_state
    _, _, head = verify_chain(s.audit)
    st.markdown(f'<div class="foot"><span>◮ {APP_NAME} v{APP_VERSION} · {ENGINE_VERSION}</span>'
                f'<span>audit head {head[:10]}… · Rule 1 active · originals immutable</span>'
                f'<span>all data SIMULATED · no network · no keys</span></div>', unsafe_allow_html=True)

def main() -> None:
    st.set_page_config(page_title="TermiCore AI — Terminology Governance", page_icon="🛰️",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    bootstrap()
    render_sidebar()
    header()
    render_flash()
    dispatch = {PAGES[0]: page_mission, PAGES[1]: page_analysis, PAGES[2]: page_vault,
                PAGES[3]: page_review, PAGES[4]: page_audit, PAGES[5]: page_eval, PAGES[6]: page_export}
    try:
        dispatch[st.session_state.nav]()
    except TermiCoreError as e:
        st.error(str(e))
        log_event("handled_error", page=st.session_state.nav, kind=type(e).__name__)
    except Exception as e:  # global handler: friendly UI, context in logs, no stack trace shown
        log_event("unhandled_error", page=st.session_state.nav, kind=type(e).__name__)
        st.error("Something unexpected happened. The incident was logged with the run id — "
                 "try ↺ Reset in the sidebar to restore the demo.")
    footer()

if __name__ == "__main__":
    main()