# Groww Review Pulse · Milestone 5

An AI workflow that turns **raw Groww Play Store reviews** into:
1. a **weekly internal product pulse** (≤250 words), and
2. a **retrieval-grounded (RAG) fee explainer** for the fee users are most confused about, built only from retrieved official Groww facts with a citation on every bullet,

then **logs and shares them through MCP tools, only after a human approves**.

| | |
|---|---|
| **Product** | Groww (same product as Milestone 4) |
| **Prototype** | https://groww-review-pulse-danxzish.streamlit.app |
| **Input** | 8,000 public Play Store reviews, 11 Oct – 14 Dec 2026 (~9 weeks) → `data/groww_reviews.csv` |
| **Fee issue found** | **Brokerage & DP charges on stock orders not visible upfront**: 86 reviews mention it, 14 explicitly say charges weren't shown or explained |
| **Retrieval** | BM25 over 11 official fact chunks (`data/fee_corpus.json`) for the fee explainer, and over the reviews for LLM evidence (`pulse/retriever.py`) |
| **MCP actions** | `append_to_doc` (notes doc / Google Doc) and `create_email_draft` (.eml / Gmail draft), both approval-gated |

---

## How it works

```
reviews CSV ──► Step 1 Review intelligence (pulse/analyze.py)
                 • keep substantive reviews (≥6 words) in an 8–12 week window
                 • cluster into ≤5 themes → rank by issue volume (1–3★) → top 3
                 • pick 3 real quotes (most-upvoted, verbatim, PII-scrubbed)
                 • detect the most frequent fee/charge confusion
              ─► Step 2 Weekly pulse (pulse/generate.py)   ≤250 words, enforced by an assert
              ─► Step 3 Fee explainer (RAG, pulse/retriever.py)
                    query = detected fee issue + users' own complaint sentences
                    BM25 over official fact chunks → threshold → top ≤6 → each bullet cited [1]/[2]
                    nothing above threshold → refuse (no explainer)    2 official links, "Last checked"
              ─► Step 4 HUMAN APPROVAL  ◄── the exact payloads are shown first
              ─► MCP server (mcp_server/server.py)
                    append_to_doc(entry)        → outputs/product_pulse_notes.md
                    create_email_draft(...)     → outputs/email_drafts/*.eml   (never sent)
```

### Why seeded themes instead of pure clustering
An unsupervised TF-IDF + NMF pass (`analyze.nmf_check`) mostly separates *praise* ("easy to use", "user friendly") and *Hindi-language* reviews. That isn't useful to a product team. So the workflow uses a **seeded theme classifier**: five product themes, each defined by a transparent keyword lexicon. Each review goes to its best-matching theme, and themes are ranked by the number of 1–3★ reviews. NMF still confirms the same signals (support, charges/brokerage, ease of use).

### Results (this run)
| Theme | Reviews | Issue reviews (1–3★) | Avg ★ |
|---|---|---|---|
| **App performance & order execution** | 198 | **145** | 2.26 |
| **Customer support & issue resolution** | 138 | **117** | 1.70 |
| **Fees, brokerage & hidden charges** | 154 | **98** | 2.59 |
| Withdrawals, payments & account/KYC | 105 | 73 | 2.35 |
| Ease of use & features | 371 | 58 | 4.37 |

**Fee issue identified:** inside the fee theme, 86 reviews are about brokerage/DP charges on stock orders (vs 27 for MTF interest/pledge and 20 for F&O charges). The recurring confusion is that charges aren't visible at order time, so a trade that looks profitable pays out less. Example: *"Whenever I sell stocks, the per-order charges and other deductions are not clearly displayed."* (3★). The explainer therefore covers brokerage (₹20 or 0.1%, min ₹5, on buys and sells), the DP charge on sells, statutory charges, GST, and **where to see charges** in the app.

## Retrieval & context engineering (RAG)

**Fee explainer: retrieve → ground → cite.**
1. **Corpus:** `data/fee_corpus.json` holds 11 short fact chunks taken from 2 official Groww pages (pricing and the "where can I see my fees" help page). Each chunk has a source ID and a product scope (`stocks` / `mtf`).
2. **Query:** the detected fee issue label **plus the users' own complaint sentences** (query expansion from reviews), with a small synonym map from complaint words to official vocabulary ("hidden", "deducted" → charges; "shown", "displayed" → see).
3. **Retrieve:** dependency-free BM25 (`pulse/retriever.py`) ranks the chunks. A metadata boost favours chunks whose scope matches the issue, so stock-order complaints don't pull in MTF facts.
4. **Threshold:** chunks must score ≥ 4.5 and ≥ 35% of the best chunk. If nothing passes, the workflow **refuses** rather than guessing. F&O and account-modification fees aren't in the corpus, so they're refused (tested).
5. **Ground & cite:** the bullets are the retrieved chunk text, verbatim and in reading order, each ending with `[1]` or `[2]` for its source. No LLM writes fee facts.

This run retrieves 6 chunks (brokerage, DP charge, statutory charges, GST, and the two "where to see charges" chunks) and correctly leaves out all 5 MTF/pledge chunks. The app's **"How this explainer was retrieved"** panel shows the query, every chunk's score and which were used.

**Key observation: retrieved evidence as LLM context.** For each top theme, BM25 retrieves the 3 most relevant 1–3★ reviews. When `GEMINI_API_KEY` is set, these (PII-scrubbed) reviews plus the theme counts are the only context Gemini gets to sharpen the key observation. Its rewrite is rejected if it adds a number that isn't in the context or goes over 50 words. The evidence is shown in the app under Step 2.

## Where MCP approval happens

1. **In the app (Step 4):** both tool calls are shown with their exact payloads (doc JSON, email subject and body). The **"Approve & run MCP actions"** button stays disabled until you tick *"I have reviewed both payloads"*. **Reject** takes no action.
2. **In the MCP server itself:** each tool requires an `approval_token`, an HMAC-SHA256 of the exact payload. The client can only mint it inside the Approve handler (`pulse/mcp_client.run_approved_actions`). A missing or forged token, or a payload changed after approval, is **rejected by the server**. The app's **"Try calling the tools WITHOUT approval"** button demonstrates this.
3. **CLI:** `python run_pipeline.py` prints the pending actions and only runs them if you type `approve`.
4. **Real Google Doc + Gmail run:** done through Claude's Google Drive and Gmail MCP connectors after the user typed "approve" in chat. It created the Google Doc *"Groww Weekly Product Pulse — Log"* and a Gmail draft (not sent). See `docs/google_doc_entry.md` and `docs/email_draft.md`.

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q                        # retrieval tests: right chunks, citations, refusals
streamlit run app.py                       # full UI incl. approval gate
python run_pipeline.py --date "16 Dec 2026"  # CLI with typed approval
python -m scripts.fetch_reviews --weeks 10   # refresh reviews from Play Store
python -m mcp_server.server                  # run the MCP server standalone (stdio)
```

Optional: `export GEMINI_API_KEY=...` lets Gemini sharpen the "key observation" sentence. The rewrite is rejected if it adds numbers that aren't in the analysis or goes over 50 words. Set `PULSE_APPROVAL_SECRET` in production.

**Use the server from Claude Desktop / any MCP client**:
```json
{ "mcpServers": { "groww-pulse-actions": { "command": "python", "args": ["-m", "mcp_server.server"], "cwd": "/path/to/groww-review-pulse" } } }
```

## Deliverables in this repo

| Deliverable | File |
|---|---|
| Weekly product pulse | [`docs/weekly_pulse.md`](docs/weekly_pulse.md) |
| Fee explainer | [`docs/fee_explainer.md`](docs/fee_explainer.md) |
| Notes/Doc snippet (appended entry) | [`docs/google_doc_entry.md`](docs/google_doc_entry.md) |
| Email draft text | [`docs/email_draft.md`](docs/email_draft.md) |
| Reviews CSV sample (40 rows) | [`docs/reviews_sample.csv`](docs/reviews_sample.csv) (full: `data/groww_reviews.csv`) |
| Source list (5 URLs) | [`docs/sources.md`](docs/sources.md) |

## Privacy & guardrails
- Reviewer names and review IDs are dropped at collection. Quotes are scrubbed for emails, phone numbers, PAN and long numbers.
- Quotes are verbatim user sentences, never paraphrased or generated.
- Fee facts come only from chunks retrieved from `data/fee_corpus.json`, sourced from Groww's official pricing and help pages, and every bullet cites its source. If retrieval finds nothing above the threshold, the workflow refuses to produce an explainer.
- No email is ever sent. Drafts only.

## Known limits
- Keyword lexicons can mis-assign mixed reviews (e.g. "charges" plus "support"); each review gets one best theme.
- English reviews only (`lang=en`); Hinglish written in Roman script is partly covered, Devanagari is not.
- The last week in the trend chart is partial (data ends 14 Dec).
- Streamlit Cloud's filesystem is temporary, so the notes doc and .eml files reset when the app restarts. Use the download buttons.
- Fee figures change; re-check the sources before each weekly run.
- The fee corpus is small (11 chunks) and the BM25 thresholds were tuned on it; a larger corpus would need re-tuning or embeddings.
