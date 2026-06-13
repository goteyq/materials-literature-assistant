# Unified Chat Workflow

This demo is now organized around one natural-language entry:

```powershell
python .\app.py --message "..."
```

The backend routes the message to the right stage.

## Stage Mapping

### Stage 1: literature discovery and screening

Use a search-style request:

```powershell
python .\app.py --message "Search 100 papers on LDH intercalation with organic guests, focus on ZnAl-LDH and MgAl-LDH, and archive the most relevant 20 papers."
```

Outputs:

- `outputs/stage_1/stage_1_query_plan.json`
- `outputs/stage_1/stage_1_filtered_records.json`
- `outputs/stage_1/stage_1_selected_archive.json`

### Stage 2: process downloaded PDFs and rebuild the knowledge base

Put the PDFs in `PDF\`, then run:

```powershell
python .\app.py --message "Process the downloaded PDFs and rebuild the extraction, RAG, and precedent library."
```

What it does:

1. Matches PDFs to `paper_id`
2. Renames matched files to `PAPER_XXXX.pdf`
3. Parses full text
4. Builds chunks
5. Extracts structured records
6. Rebuilds Stage 3 embeddings
7. Rebuilds Stage 4 precedent assets

### Stage 3: evidence-grounded question answering

Ask a literature question against the processed corpus:

```powershell
python .\app.py --message "What characterization methods are commonly used to confirm successful intercalation in ZnAl-LDH systems?"
```

This uses:

- structured paper records
- chunk retrieval
- embedding retrieval when available
- evidence-grounded answer generation

### Stage 4: precedent-based feasibility and route recommendation

Ask a predictive question in natural language:

```powershell
python .\app.py --message "Would cefadroxil likely intercalate into ZnAl-LDH, and which route should I try first?"
```

This uses:

1. natural-language host/guest parsing
2. host normalization
3. guest resolution and descriptor lookup
4. precedent retrieval
5. feasibility scoring
6. route ranking
7. recommendation generation

## Legacy Stage 1 Command

The old entry still works:

```powershell
python .\app.py --request "Please search 100 LDH organic guest intercalation papers..." 
```

That path is kept only for backward compatibility.

## Final Web Packaging

For the final local web demo, the frontend can be a single chat window.

The backend only needs to:

1. send user text to `app.py` logic
2. return `response_text`
3. optionally read `artifacts` and `diagnostics` for side panels or logs
