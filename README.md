# Low-Resource NMT for Northern (Viga) & Southern (Baras) Catanduanes Bikol

CSTRACKC2 (Data Mining) · Group 3 · Catanduanes State University

Bidirectional translation between English and two Catanduanes Bikol variants by fine-tuning
`facebook/nllb-200-distilled-600M` with LoRA (r=16, alpha=32, dropout=0.05, lr=3e-4, q_proj/v_proj).

## Repository layout
| Path | Purpose |
|---|---|
| `group_3_Bikol_NMT_Corpus.xlsx` | Parallel corpus (1,590 aligned English / Viga / Baras sentences, 70/15/15 split) |
| `common.py` | Corpus cleaning, leakage check, language tags, input format |
| `train.py` | LoRA fine-tuning script |
| `main.py` | FastAPI service (`POST /api/v1/translate`, `POST /api/v1/feedback`) + Bootstrap 5 UI at `/` |
| `Bikol_NMT_Colab.ipynb` | End-to-end notebook: corpus analysis, training, API, evaluation, error analysis |
| `bikol_lora_adapter/` | Trained LoRA adapter weights |
| `results/` | Metrics (BLEU, chrF++, TER), latency table, error analysis, figures |

## Corpus sourcing and cleaning
Sentences were authored and aligned by the group across 9 domains (Home, Food, School, Work, Market, Travel,
Health, Community, Greetings). Cleaning (`common.clean_text`): HTML/control-character stripping, Unicode NFC,
quote normalisation, whitespace collapsing, exact-duplicate removal. `check_no_leakage` asserts that no sentence
appears in more than one split.

## Language tags
NLLB-200 has no Bikol code. Both variants use `tgl_Latn` as the Bikol tag; the variant is signalled by a
`[Viga]` / `[Baras]` prefix on the Bikol side so a single adapter serves all four directions.

## Reproduce
```bash
pip install -r requirements.txt
python train.py --corpus group_3_Bikol_NMT_Corpus.xlsx --out bikol_lora_adapter   # T4: ~15-25 min
uvicorn main:app --host 0.0.0.0 --port 8000                                          # UI at http://localhost:8000
```

```bash
curl -X POST http://localhost:8000/api/v1/translate -H "Content-Type: application/json" \
  -d '{"source_text": "Ako gasipilyo pakatapos magkaon.", "source_lang": "bcl_North", "target_lang": "eng_Latn"}'
```
`source_lang` / `target_lang`: `bcl_North` (Viga), `bcl_South` (Baras), `eng_Latn`.

## Results
See `results/benchmark_comparison.csv` (zero-shot vs LoRA), `results/latency_table.csv` and `results/error_analysis.csv`.
