"""Shared helpers for the Bikol NMT project: corpus loading, language tags, input format."""
import html
import re
import unicodedata

import pandas as pd

BASE_MODEL = "facebook/nllb-200-distilled-600M"
BIKOL_TAG = "tgl_Latn"   # NLLB has no Bikol code; Tagalog is the closest supported language
ENG_TAG = "eng_Latn"

COLS = {"eng": "English", "viga": "Viga_Northern_Bikol", "baras": "Baras_Southern_Bikol"}
VARIANT_LABEL = {"viga": "Viga", "baras": "Baras"}
DIRECTIONS = {
    "viga2eng": ("viga", "eng"),
    "eng2viga": ("eng", "viga"),
    "baras2eng": ("baras", "eng"),
    "eng2baras": ("eng", "baras"),
}
# language codes used by the REST API -> internal keys
API_LANGS = {"bcl_North": "viga", "bcl_South": "baras", "eng_Latn": "eng"}

_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "}


def tag_of(key):
    return ENG_TAG if key == "eng" else BIKOL_TAG


def clean_text(s):
    """Strip HTML / control chars, normalise unicode (NFC) and quotes, collapse whitespace."""
    s = html.unescape(str(s))
    s = _TAG_RE.sub(" ", s)
    s = _CTRL_RE.sub(" ", s)
    for a, b in _QUOTES.items():
        s = s.replace(a, b)
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def prep_source(text, src, tgt):
    """Prefix the Bikol variant ([Viga]/[Baras]) so one adapter can serve both variants."""
    variant = src if src != "eng" else tgt
    return f"[{VARIANT_LABEL[variant]}] {text}"


def load_corpus(path, sheet="Parallel_Corpus"):
    """Load + clean the corpus. Returns columns: id, domain, eng, viga, baras, split."""
    raw = pd.read_excel(path, sheet_name=sheet)
    df = pd.DataFrame({
        "id": raw["Sentence_ID"], "domain": raw["Domain"],
        "eng": raw[COLS["eng"]], "viga": raw[COLS["viga"]], "baras": raw[COLS["baras"]],
        "split": raw["Split"].astype(str).str.strip().str.title(),
    })
    for c in ("eng", "viga", "baras"):
        df[c] = df[c].map(clean_text)
    df = df[(df.eng != "") & (df.viga != "") & (df.baras != "")]
    df = df.drop_duplicates(subset=["eng"]).drop_duplicates(subset=["viga"]).reset_index(drop=True)
    return df


def check_no_leakage(df):
    """Raise if any sentence (in any column) occurs in more than one split."""
    for c in ("eng", "viga", "baras"):
        seen = {}
        for split, grp in df.groupby("split"):
            for s in set(grp[c]):
                if s in seen and seen[s] != split:
                    raise AssertionError(f"Leakage in {c}: {s!r} in {seen[s]} and {split}")
                seen[s] = split
    return True


def build_pairs(df, split, directions=None):
    """Turn the corpus into (src, tgt) training pairs for the requested directions."""
    directions = directions or list(DIRECTIONS)
    sub = df[df.split == split]
    rows = []
    for d in directions:
        s, t = DIRECTIONS[d]
        for a, b in zip(sub[s], sub[t]):
            rows.append({"direction": d, "src": prep_source(a, s, t), "tgt": b,
                         "src_code": tag_of(s), "tgt_code": tag_of(t)})
    return rows
