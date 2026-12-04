"""FastAPI service + Bootstrap UI for Bikol <-> English translation (NLLB-200 + LoRA)."""
import math
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import API_LANGS, BASE_MODEL, prep_source, tag_of

ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "bikol_lora_adapter")
DB_PATH = os.environ.get("FEEDBACK_DB", "feedback.db")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STATE = {}
LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, ADAPTER_DIR).merge_and_unload().to(DEVICE).eval()
    STATE.update(tok=tok, model=model)
    with sqlite3.connect(DB_PATH) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            source_text TEXT, source_lang TEXT, target_lang TEXT,
            model_output TEXT, suggested_translation TEXT, note TEXT)""")
    yield


app = FastAPI(title="Bikol NMT", version="1.0", lifespan=lifespan)


class TranslateIn(BaseModel):
    source_text: str
    source_lang: str      # bcl_North | bcl_South | eng_Latn
    target_lang: str


class FeedbackIn(BaseModel):
    source_text: str
    source_lang: str
    target_lang: str
    model_output: str
    suggested_translation: Optional[str] = None
    note: Optional[str] = None


@app.post("/api/v1/translate")
def translate(req: TranslateIn):
    if req.source_lang not in API_LANGS or req.target_lang not in API_LANGS:
        raise HTTPException(400, f"Language must be one of {list(API_LANGS)}")
    src, tgt = API_LANGS[req.source_lang], API_LANGS[req.target_lang]
    if (src == "eng") == (tgt == "eng"):
        raise HTTPException(400, "One side must be English and the other a Bikol variant.")
    text = req.source_text.strip()
    if not text:
        raise HTTPException(400, "source_text is empty.")
    tok, model = STATE["tok"], STATE["model"]
    with LOCK:
        t0 = time.perf_counter()
        tok.src_lang = tag_of(src)
        enc = tok(prep_source(text, src, tgt), return_tensors="pt", truncation=True, max_length=64).to(DEVICE)
        with torch.no_grad():
            out = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(tag_of(tgt)),
                                 num_beams=4, max_new_tokens=96, output_scores=True,
                                 return_dict_in_generate=True)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
    translated = tok.decode(out.sequences[0], skip_special_tokens=True)
    conf = float(math.exp(out.sequences_scores[0].item()))   # length-normalised beam probability
    return {"status": "success", "translated_text": translated,
            "confidence_score": round(conf, 3), "inference_latency_ms": round(ms)}


@app.post("/api/v1/feedback")
def feedback(f: FeedbackIn):
    with sqlite3.connect(DB_PATH) as db:
        db.execute("INSERT INTO feedback (source_text, source_lang, target_lang, model_output, "
                   "suggested_translation, note) VALUES (?,?,?,?,?,?)",
                   (f.source_text, f.source_lang, f.target_lang, f.model_output,
                    f.suggested_translation, f.note))
    return {"status": "logged"}


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE}


INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bikol Translator</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet"></head>
<body class="bg-light"><div class="container py-4">
<h1 class="h3 mb-1">Catanduanes Bikol Translator</h1>
<p class="text-muted">Northern (Viga) / Southern (Baras) Bikol &harr; English &middot; NLLB-200 + LoRA</p>
<div class="row g-3">
 <div class="col-md-6"><div class="card h-100"><div class="card-header">
  <select id="src" class="form-select"><option value="bcl_North">Northern Bikol (Viga)</option>
  <option value="bcl_South">Southern Bikol (Baras)</option><option value="eng_Latn">English</option></select></div>
  <div class="card-body"><textarea id="inp" class="form-control" rows="6" placeholder="Type a sentence..."></textarea></div>
  <div class="card-footer d-flex gap-2"><button id="go" class="btn btn-primary">Translate</button>
  <button id="swap" class="btn btn-outline-secondary">&#8644; Swap</button>
  <button id="clr" class="btn btn-outline-secondary ms-auto">Clear</button></div></div></div>
 <div class="col-md-6"><div class="card h-100"><div class="card-header">
  <select id="tgt" class="form-select"><option value="eng_Latn" selected>English</option>
  <option value="bcl_North">Northern Bikol (Viga)</option><option value="bcl_South">Southern Bikol (Baras)</option></select></div>
  <div class="card-body"><div id="out" class="form-control bg-white" style="min-height:9.5rem"></div>
  <div class="mt-2 small text-muted" id="meta"></div></div>
  <div class="card-footer d-flex gap-2"><button id="copy" class="btn btn-outline-primary">Copy</button>
  <button id="rep" class="btn btn-outline-danger ms-auto">Report Inaccurate Translation</button></div></div></div>
</div>
<div id="alert" class="alert mt-3 d-none"></div>
<div class="modal fade" id="fb" tabindex="-1"><div class="modal-dialog"><div class="modal-content">
 <div class="modal-header"><h5 class="modal-title">Report inaccurate translation</h5>
 <button type="button" class="btn-close" data-bs-dismiss="modal"></button></div>
 <div class="modal-body"><label class="form-label">Correct translation (optional)</label>
 <textarea id="fix" class="form-control mb-2" rows="2"></textarea>
 <label class="form-label">Note (optional)</label><input id="note" class="form-control"></div>
 <div class="modal-footer"><button id="send" class="btn btn-danger">Submit</button></div></div></div></div>
</div>
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
<script>
const $ = id => document.getElementById(id); let last = null;
function show(msg, kind) { const a = $('alert'); a.className = 'alert mt-3 alert-' + kind; a.textContent = msg; }
async function translate() {
  const body = {source_text: $('inp').value, source_lang: $('src').value, target_lang: $('tgt').value};
  if (!body.source_text.trim()) return show('Enter some text first.', 'warning');
  $('go').disabled = true; $('out').textContent = '...';
  try {
    const r = await fetch('api/v1/translate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) { $('out').textContent = ''; return show(j.detail || 'Error', 'danger'); }
    $('alert').className = 'd-none'; $('out').textContent = j.translated_text; last = {...body, model_output: j.translated_text};
    $('meta').textContent = 'confidence ' + j.confidence_score + ' \u00b7 ' + j.inference_latency_ms + ' ms';
  } catch (e) { show('Request failed: ' + e, 'danger'); } finally { $('go').disabled = false; }
}
$('go').onclick = translate;
$('inp').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) translate(); });
$('swap').onclick = () => { const s = $('src').value; $('src').value = $('tgt').value; $('tgt').value = s; $('inp').value = $('out').textContent; $('out').textContent = ''; $('meta').textContent = ''; };
$('clr').onclick = () => { $('inp').value = ''; $('out').textContent = ''; $('meta').textContent = ''; };
$('copy').onclick = () => navigator.clipboard.writeText($('out').textContent).then(() => show('Copied to clipboard.', 'success'));
$('rep').onclick = () => { if (!last) return show('Translate something first.', 'warning'); new bootstrap.Modal($('fb')).show(); };
$('send').onclick = async () => {
  await fetch('api/v1/feedback', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({...last, suggested_translation: $('fix').value || null, note: $('note').value || null})});
  bootstrap.Modal.getInstance($('fb')).hide(); show('Thanks - logged for retraining.', 'success'); $('fix').value = ''; $('note').value = '';
};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML
