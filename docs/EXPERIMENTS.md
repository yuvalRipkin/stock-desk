# Experiments

30 FinanceBench questions over 5 filings, 3 runs each; full records in `results/<name>.json`.
Numbers are metrics v3. Comparisons are paired over the same questions (`make compare`): B − A
[95% bootstrap CI of per-question mean accuracy], questions up / down and McNemar p on majority-of-runs outcomes; significant = CI excludes 0 and p < 0.05,
suggestive = CI only. Entries before the statistics section below were first written against a
"±7 noise floor"; their comparisons are restated in place with paired tests.

**Test split use:** the held-out test split has been run three times, for 013, 014 and 022, each
chosen in advance as a final measurement; no tuning decision has been or will be made on it.

## 000: error analysis of the naive baseline (2026-11-23)

- **Hypothesis:** before automating evals, find out by hand where naive RAG fails.
- **Change:** none; 15 questions at k=5, graded by hand.
- **Result:** 6/15 correct; all 9 failures were retrieval misses, 7 of them "Not found".
- **Decision:** build the runner to measure page hit, evidence hit, refusals and distinct pages.
- **Example:** 00799 (Amcor quick ratio): "quick ratio" never appears on the balance sheet, so it never ranks.

## 001: naive baseline, k=5

- **Hypothesis:** baseline for everything after.
- **Change:** vector search, 1000-char chunks with 200 overlap, top 5 chunks.
- **Result:** accuracy 38.9%, evidence hit 40.0%, refusal 34.4%.
- **Decision:** baseline. Reproduce from `61083a6`.
- **Example:** k=5 often yields only 3–4 distinct pages, so questions needing two statements lose one.

## 002: k=10

- **Hypothesis:** more chunks reach more of the evidence.
- **Change:** `RETRIEVAL_K=10`.
- **Result:** accuracy 50.0% (+11), evidence hit 50.0% (+3 questions), refusal 21.1%.
- **Decision:** adopt k=10; input tokens roughly double, latency barely moves. Reproduce from `50dacfe`.
- **Example:** with the gold passage retrieved, 64% of answers are correct; without it, 35%.

## 003 / 004: one chunk per page (dedup)

- **Hypothesis:** 002's gain came from more distinct pages, not more context.
- **Change:** keep the best chunk per page; 5 distinct pages (003) or 10 (004).
- **Result:** worse: 003 accuracy 33.3%, evidence hit 40.0%; 004 evidence hit unchanged at 50.0%.
- **Decision:** rejected; same-page chunks are one split passage, not duplicates. Retriever removed (003 is at `a20aa8d`).
- **Example:** 00917 (AMD operating margin): dedup dropped page 42's second chunk, which held the Xilinx answer; 3/3 → 0/3.

## 005: page expansion

- **Hypothesis:** send whole pages, so a passage split across chunks arrives intact.
- **Change:** search k=10 chunks, send the full text of the first 5 distinct pages.
- **Result:** evidence hit 56.7% (+2 over 002), accuracy 54.4%, ~15,200 chars of context.
- **Decision:** adopt; the 5-page cap cut 3 gold pages ranked 6th–7th, so test a higher cap. Reproduce from `937b7ab`.
- **Example:** 03620 (PepsiCo EBITDA less capex): full pages 61 and 63 hold all three inputs; 0/3 → 3/3.

## 005b: accidental repeat of 005

- **Hypothesis:** none; a run meant as 007 ran before the exhibit code existed, so it repeats 005.
- **Change:** none; 88 of 90 records retrieved identical pages.
- **Result:** accuracy 48.9% vs 54.4%, same evidence hit; 9 questions changed their correct count.
- **Decision:** at the time, read as a ±7-point noise floor for accuracy. Wrong; see the statistics section: paired, −5.6 [−15.6, +3.3], 1 up / 2 down. Reproduce from `1655a7f`.
- **Example:** 01328: 3/3 → 0/3 with the same pages.

## 006: 8 pages

- **Hypothesis:** a higher cap recovers the gold pages 005 cut.
- **Change:** `MAX_PAGES=8`.
- **Result:** evidence hit 63.3% (+2), page hit 63.3%, accuracy 56.7%, but context +47% (~22,500 chars).
- **Decision:** deferred; it costs too much context for the gain, so look for a cheaper way to fill 5 pages. Reproduce from `0c5b142`.
- **Example:** 00476 (AmEx cover page 0, ranked 6th): back in the context.

## 007: exclude exhibit pages

- **Hypothesis:** attached exhibits (plans, agreements) take page slots from real 10-K pages.
- **Change:** `EXCLUDE_EXHIBITS=true` filters out pages from the first exhibit after SIGNATURES.
- **Result:** evidence hit 63.3% (= 006) at ~15,500 chars (−31% vs 006), accuracy 55.6%.
- **Decision:** adopt; best config so far (expand, k=10, 5 pages, no exhibits). Reproduce from `b1087e4`.
- **Example:** 01009 (PepsiCo geographies): 3 exhibit pages replaced by gold pages 3 and 4; 1/3 → 3/3.

## Metrics v2: refusal rule

- **Hypothesis:** "Not found" anywhere in an answer marked real but hedged answers as refusals.
- **Change:** a refusal is the phrase alone; everything else is judged. Results rescored without rerunning RAG.
- **Result:** 9 of 720 records changed; 2 became correct; 005b and 007 accuracy +1.1.
- **Decision:** adopted (`metrics_version` in each file); since extended by v3, see 012.
- **Example:** 01964 run 2: "Customer deposits were the largest liability… Not found in the filing." is now judged correct.

## 008: multi-query rewriting

- **Hypothesis:** questions use analyst terms, 10-Ks use line items; rewrite queries into filing language.
- **Change:** an LLM writes 3 queries in 10-K terms; question + rewrites are merged with RRF, then expanded as in 007.
- **Result:** evidence hit 64.4% ± 6.9 (no gain); retrieval varies by run (5/30 stable vs 30/30); p50 latency 3x.
- **Decision:** rejected; `QUERY_REWRITE` stays `none`. If revisited, cache rewrites so runs are deterministic. Code removed; reproduce from `78ebc0f`.
- **Example:** 01964 (AmEx largest liability): good rewrites, same pages as 007; gold page 97 still never ranks.

## 009: section-header chunking

- **Hypothesis:** chunks that carry their 10-K section ("Consolidated Balance Sheets") rank for questions phrased by statement.
- **Change:** `CHUNKING=section_header`: pages also split at section headings; `[<SEC Item> > <statement>]` prepended before embedding (table `section_hdr_1000`).
- **Result:** evidence hit 63.3% (identical per question), accuracy 48.9%, refusals 26.7% (+11); every extra refusal had different pages.
- **Decision:** rejected: headers dilute number-dense statement chunks (similarity drops 3–5x more than for MD&A). 009a (boundaries only) was skipped: it changes only 34 of 1,229 pages and 3 gold pages, none of them page 97. Code removed; reproduce from `977579e`.
- **Example:** 03620 (PepsiCo EBITDA less capex): cash-flow page 63 fell from 5th to 8th behind MD&A page 55; 3/3 → 0/3. 01964's page 97 rose to 8th, still cut by the 5-page cap.
- **Known quirk:** PepsiCo prints its statements inside Item 7, so they are labeled under Item 7, as filed.

## 010: cross-encoder re-ranking

- **Hypothesis:** a cross-encoder ranks the gold page into the 5-page budget (01964's page 97 was 8th in 009).
- **Change:** fetch 30 chunks (007's filters), re-rank (question, chunk) pairs with `BAAI/bge-reranker-base` on MPS, then pages as in 007.
- **Result:** evidence hit 43.3% vs 63.3% (−6 questions), accuracy 45.6%, refusals 34.4%; ~0.8 s per question to re-rank. Fixed 01964, 00585, 04481 (00585 and 04481 never answered before); broke 00563, 00917, 01091, 03620 (3/3 → 0/3).
- **Decision:** rejected. Not a bug: higher score = more relevant, inputs are chunks under the 512-token limit. The model is confident on statement tables (page 97 scores 0.70) but scores every chunk near zero on prose questions, where its order is noise (00917: all ≤ 0.01). Code is in `b8ecfa4`, removed afterwards. Follow-up, not done: fuse vector and re-ranker rankings with RRF.
- **Example:** 01091 (Boeing legal proceedings): gold page 112 fell from 2nd to 20th behind the 10-K index page (score 0.03).

## 011: text-embedding-3-large

- **Hypothesis:** a stronger embedding ranks the right pages higher with nothing else changed.
- **Change:** 007's config on `naive_1000_large`: same chunks (1000/200), embedded with `text-embedding-3-large` (3,072 dims).
- **Result:** accuracy 67.8% vs 55.6% (+12.2 [+1.1, +25.6], 5 up / 0 down, p = 0.06: suggestive), evidence hit 66.7% vs 63.3% (+5 questions, −4, with 3 of the 4 still correct), refusals 7.8% vs 15.6%, no latency cost.
- **Decision:** adopted; now the default config. Trade-off: 3,072 dims doubles vector storage and exceeds pgvector's 2,000-dimension index limit; fine for exact search at ~4,600 rows. At scale, use the API's `dimensions` parameter to shorten vectors. Reproduce from `428a31a`.
- **Example:** 01964 (AmEx largest liability) 1/3 → 3/3 with gold page 97 retrieved at last; also 04481 and 00757 0/3 → 3/3, 00222 0/3 → 2/3, 00476 and 01290 0/3 → 1/3.

## 012: answer prompt v2

- **Hypothesis:** answers fail on generation too: conclusions before arithmetic (00684 said "Yes", then computed a decline) and refusals on judgment questions.
- **Change:** `ANSWER_PROMPT=v2`: list figures with pages, show arithmetic, reason from the filing's explanations on judgment questions, end with an "Answer:" line consistent with the steps; refuse only when facts are missing. Retrieval as in 011.
- **Result:** accuracy 73.3% vs 67.8% (+5.6 [−1.1, +13.3], 3 up / 0 down, p = 0.25: not significant), identical retrieval, refusals 4.4% (metrics v3; 4 refusals hid behind an "Answer:" line), answers ~1,170 chars, p50 latency 1.2 → 1.9 s. A number-by-number check of wrong answers without gold evidence found no fabricated figures.
- **Decision:** adopted; now the default. Known cost: overconfidence when a key page is missing (00678, Boeing gross margin: income statement not retrieved, concluded from program margins; 1/3 → 0/3). Reproduce from `440aeae`.
- **Example:** 00723 (AmEx operating margin, a judgment question): refused 3/3 in 011, correct 2/3 in 012 ("not the right metric for a spend-centric business").

## 013 / 014: held-out test

- **Split rule:** split by filing. Dev (5 filings, 30 questions) was used for every decision above; test (79 filings, 120 questions, `data_manifest_test.txt`) is for final measurement only, never for decisions.
- **Change:** none. Day-1 config (001: naive, k=5, 3-small, prompt v1) as 014 vs final config (012) as 013, both on `--split test`, 3 runs.
- **Result:** accuracy 38.1% ± 1.3 → 71.9% ± 1.7 (+33.8; dev gain was +34.4), evidence hit 47.5% → 79.2%, page hit 53.3% → 79.2%, refusals 40.0% → 5.0%, context 4.5k → 15.5k chars. Latency not compared: the two runs ran in parallel, and a size-32 page-text cache thrashed on the 79 test filings, so nearly every question re-parsed its PDF (fixed: pages table, see README).
- **Decision:** the dev-tuned config holds up on unseen questions: +33.9 [+25.3, +42.5], 44 up / 2 down, McNemar p < 0.001 (dev: +34.4). Retrieval is filtered to the question's filing (single-document setting), so results are not directly comparable to shared-store FinanceBench numbers. Reproduce from `0f6c092`.
- **Setup notes:** some test PDFs are AES-encrypted and need `pypdf[crypto]`; 14 PDFs have empty pages (63 in all, no gold pages); the exhibit cutoff was found in 29 of 79 filings (nothing is excluded in the rest). A btree index on `(doc_name, page)` cut per-query execution from ~50–62 ms to ~7–14 ms at 54,666 rows.

## 015: BM25 + vector hybrid

- **Hypothesis:** exact-term matching ranks pages that vector search misses (targets 00735, 01028: gold page never retrieved).
- **Change:** `HYBRID=bm25`: BM25 (`rank_bm25`, per-filing in-memory index, exhibits excluded) ranks 10 chunks, fused with vector's 10 by RRF, then pages as in 012. Dev only.
- **Result:** evidence hit 56.7% vs 66.7% (−3 questions: 00585, 01079, 01964; none gained), accuracy 61.1% vs 73.3% (−12.2 [−24.4, −1.1], 0 up / 4 down, p = 0.13: suggestive), refusals 6.7%. 00735 and 01028 not fixed. 01964 and 00684 3/3 → 0/3, 00723 2/3 → 0/3. Cause: with equal RRF weights and a 5-page cap, BM25's rank-2/3 hits tie vector's and push out vector's 4th–5th pages; BM25 matches words ("liability", "margin"), not the statement.
- **Decision:** rejected; `HYBRID` stays `none`. Not tuned further (e.g. BM25 weighting), to avoid open-ended tuning on dev. Code removed; reproduce from `d808549`.
- **Example:** 01964 (AmEx largest liability): BM25-only pages 84 (Other matters) and 63 (Corporate & Other) took slots 3 and 5; balance sheet page 97 (vector rank 4) fell out.

## 016: LangGraph agent

- **Hypothesis:** an agent that can search again with new wording and calculate with a tool fixes questions where one search misses a page or the arithmetic goes wrong.
- **Change:** `ANSWER_MODE=agent`: a ReAct loop (gpt-5.4-mini) with `search_filings` (012's retrieval, bound to the question's filing) and `calculate` (safe `ast` arithmetic), at most 6 tool calls (`MAX_AGENT_STEPS`); page and evidence hit over all pages from all searches. Dev only.
- **Result:** accuracy 83.3% vs 73.3% (+10.0 [−2.2, +23.3], 4 up / 2 down, p = 0.69: promising, not significant), evidence hit 87.8% vs 66.7% (+21.1 [+5.6, +37.8], 8 up / 1 down, p = 0.04, but over 6.1 distinct pages and 24.6k context chars vs 5.0 and 15.9k: not a matched budget), refusals 0%. 14.6k input / 384 output tokens per question: ~$0.0127 vs ~$0.0041 for 012 at list price (3.1x, before prompt caching; 012 tokens reconstructed with tiktoken). p50 latency 5.5 s vs 1.9 s. 1.78 searches and 0.78 calculate calls per question; step limit reached in 11/90 runs. Evidence hit now varies between runs because the model words the queries differently each run (01964, 00735, 01028, 01981); retrieval for a given query is unchanged.
- **Findings:** no invented filing figures in the 15 wrong answers. But 3 copying errors into `calculate` (03620: 11,212 for 11,512; 00723: 9,505 and 9,559), each reported as the result; and 11/90 answers cite `calculate` results without calling it (the arithmetic was right). Losses: 01964 3/3 → 1/3, the agent's keyword query ("current liabilities, long-term debt…") missed balance sheet page 97, which the verbatim question found in 012; 00723 2/3 → 1/3, the judgment question was treated as a calculation (6 calls on a pretax-margin proxy, business-model pages 6–7 never retrieved).
- **Decision:** stepping stone, not final; `ANSWER_MODE` stays `rag` by default. Next: search the original question first, quote `calculate` inputs and results verbatim, and measure cache reads (recorded per LLM call from now on: `cache_read_tokens`, `llm_usage`). Reproduce from `316a371`.
- **Example:** 00678 (Boeing gross margin) 0/3 → 3/3: the agent's own query ("gross margin net sales cost of sales … gross profit") retrieved the income statement (page 54) that 012 never found.

## 017: prefetch the verbatim question

- **Hypothesis:** searching the question verbatim before the loop (012's query, which found 01964's balance sheet) gives the agent the right pages up front and saves a model call.
- **Change:** `AGENT_PREFETCH=true`: `search_filings` on the question verbatim in code; its pages go in the first message; the prompt says to search again only if something is missing. Not counted in `MAX_AGENT_STEPS`. Otherwise 016.
- **Result:** accuracy 70.0% vs 83.3% (−13.3 [−23.3, −3.3], 1 up / 6 down, p = 0.13: suggestive), evidence hit 76.7% vs 87.8%: 00517, 00678, 00684, 00995 lost all evidence (3/3 → 0/3), though only 00678 lost accuracy with it (the other three were mostly answered from other pages); 01964 gained (1/3 → 3/3, accuracy 3/3). Largest accuracy losses: 00678 3/3 → 0/3, 00222 2/3 → 0/3, 04481 3/3 → 1/3. The model accepted the prefetched pages: no further tool call in 59/90 runs, a new search in 15/90. p50 latency 3.3 s vs 5.5 s.
- **Timing (first breakdown):** mean 4.0 s per question: model calls 3.3 s (81%; 1.66 calls at ~2.0 s each), searches 0.76 s (19%: embedding 0.37 s, DB 0.03 s, page loading ~0, PDF parse 0.35 s). Without the cold start (5 first-time PDF parses, ~6.4 s each, all in run 1) model calls are 89%. Latency rises with model calls: 3.2 s at 1 call, 6.9 s at 3, 9.9 s at 6. Embedding (~0.3 s) is most of a warm search.
- **Decision:** rejected; `AGENT_PREFETCH` stays false. The agent's own first query (016, worded like a 10-K) beats the verbatim question; prefetching anchors the model on worse pages. Latency is decided by model calls, not retrieval. Code removed; reproduce from `8919ec7`.
- **Example:** 00678 (Boeing gross margin) 3/3 → 0/3: the verbatim question never returned the income statement (page 54), and the model did not search for it.

## 018: prefetch + evidence checklist

- **Hypothesis:** forcing a checklist of needed figures with their pages makes the model search for what the prefetched pages lack.
- **Change:** `AGENT_PREFETCH_PROMPT=v2`: before answering, list each needed figure with its page or MISSING; search for every missing item (one query each, in one step); no general knowledge or substitute figures. Otherwise 017.
- **Result:** accuracy 70.0% (run-to-run std 8.8), evidence hit 75.6% (no change from 017: 0.0 [−7.8, +8.9]; vs 016: −13.3 [−22.2, −4.4], 1 up / 4 down, p = 0.38). Checklist written in 87/90 runs, with missing items in 24, followed by a search in 16 of those; 17 runs still had missing items at the end. 00678 recovered (3/3); 00517, 00684, 00995 stayed at 0/3 evidence (the checklist marked nothing missing, citing the wrong pages). p50 latency 4.1 s.
- **Decision:** rejected. The checklist only catches gaps the model notices; it can't fix pages it wrongly accepts. Prefetch prompt v2 is kept for reference. Code removed; reproduce from `be017b6`.

## 019: agent v2 (list tools, arithmetic discipline, short answer)

- **Hypothesis:** fewer model calls (several searches or expressions per call), stricter arithmetic and a shorter answer cut latency and cost, and remove 016's copying errors and uncalled `calculate` claims.
- **Change:** `AGENT_VERSION=v2` on 016 (since split: `AGENT_TOOLS=v2`, `AGENT_ANSWER_FORMAT=v2`): `search_filings(queries)` runs up to 3 queries per call (each page once), `calculate(expressions)` up to 10; one step per call. Prompt: put all searches and all writable expressions in one call each, copy inputs digit by digit, never write a self-computed number or claim an uncalled result; answer as Figures / Calculation / at most two sentences of Assessment / Answer.
- **Result:**

  | | 016 | 019 |
  |---|---|---|
  | Accuracy [95% CI] ± run std | 83.3% [72.2–93.3] ± 3.3 | 75.6% [61.1–87.8] ± 3.8 |
  | Evidence hit | 87.8% | 85.6% |
  | Latency p50 / mean | 5.5 s / 6.1 s | 4.6 s / 5.0 s |
  | Tool calls per question | 2.56 (limit hit 11/90) | 1.32 (limit hit 0/90) |
  | Tokens in / out | 14.6k / 384 | 9.4k / 252 |
  | Cost per question | $0.0127 (list) | $0.0082 (list), $0.0069 with measured cache reads (20%) |
  | Answer length | 1,179 chars | 703 chars |

  2.32 model calls per question at 1.55 s each (017: 1.98 s); latency still follows model calls (4.3 s at 2 calls, 6.3 s at 3). ~3 queries per search call, 2.8 expressions per calculate call.
- **Arithmetic discipline:** 0 copying errors into `calculate` (016: 3); arithmetic without a `calculate` call in 4/90 answers (016: 11/90 cited uncalled results). Not gone: 00517 run 1 shows `55893 / 66608 * 100 = 83.87247558544594` with no call.
- **Losses:** 00517 3/3 → 1/3, 00678 3/3 → 1/3, 01079 2/3 → 0/3, 00222 2/3 → 0/3, 00723 and 00799 1/3 → 0/3; gains 01964 1/3 → 3/3, 03620 2/3 → 3/3. Likely cause: the short format cuts reasoning on judgment questions. 00678 had the figures (revenues page 54; cost of sales 94.7% vs 95.2%, page 27) but skipped the calculation and concluded gross margin "isn't useful" for Boeing; 00517 split revenue by products/services instead of segments; 01079 stated FY2022/FY2021 had no acquisitions.
- **Decision:** rejected on direction (paired vs 016: −7.8 [−18.9, +2.2], 1 up / 4 down, p = 0.38: not significant either way); the defaults stay at 016 (v1 / v1). Next (020): `AGENT_TOOLS=v2` with `AGENT_ANSWER_FORMAT=v1`, the list tools and discipline with the full answer format, to separate the two effects. Code removed; reproduce from `1fae2c7`.

## 020: agent tools v2 with the full answer format

- **Hypothesis:** 019's loss came from the short answer format, not the list tools; with 016's full format (v1), the list tools keep their cost and latency savings without the accuracy loss.
- **Change:** `AGENT_TOOLS=v2`, `AGENT_ANSWER_FORMAT=v1`; otherwise 016.
- **Result:** accuracy 77.8% [65.6–88.9] vs 016's 83.3%: −5.6 [−15.6, +4.4], 2 up / 3 down, p = 1.0; vs 019 +2.2 [−7.8, +13.3]. Evidence hit 83.3% vs 87.8%. 1.02 search calls (3 queries each) and 0.3 `calculate` calls per question (016: 1.78 and 0.78), step limit never reached; 9.7k in / 362 out tokens, ~$0.0089 at list price, $0.0075 with measured cache reads (21%), vs ~$0.0127; p50 5.1 s vs 5.5 s; answers 1,149 chars. No `calculate` claims, but most untraceable numbers are the model's own arithmetic (groundedness table, README).
- **Decision:** not adopted, as 019 (direction negative, not significant either way); the agent defaults stay at 016 (v1 / v1). The full format does recover judgment questions: 00222 and 00723 0/3 → 2/3, 00517 1/3 → 3/3 vs 019. Code removed; reproduce from `b604137`.
- **Example:** 01964 (AmEx largest liability) 1/3 → 3/3: one call with three statement-worded queries finds balance sheet page 97; 01009 (PepsiCo geographies) 3/3 → 1/3.

## Statistics: paired tests over questions (2026-11-29)

- **Hypothesis:** the "±7 noise floor" from 005b was the wrong yardstick: one rerun, measuring only rerun nondeterminism on the same 30 questions, applied as a threshold without a test.
- **Change:** `stockdesk.evals.stats` (`make compare`): per-config 95% bootstrap CI over questions (10,000 resamples), and for B − A a paired bootstrap CI of per-question mean accuracy, plus questions up / down and an exact McNemar test, both on one binarization (correct in a majority of runs), so p follows from the counts shown. New results files store the CIs (`question_ci`); "± std" is now labelled run-to-run std.
- **Result:** per-config CIs on dev are about ±15 points (012: 73.3% [58.9–86.7]). Only the test gain (013 vs 014) and 016's evidence hit (unmatched budget) are significant; 002, 010, 011, 015, 017, 018 are suggestive; 005–009, 012, 016's accuracy and 019 are not significant.
- **Decision:** decisions stand but are restated with their evidence; 016 is promising, not significant. Next changes need a bigger effect, or a bigger dev split, to be measurable.
- **Example:** 016 vs 012: +10.0 [−2.2, +23.3], 4 up / 2 down, p = 0.69, earlier reported as "beyond the noise floor".
- **Fix (same day):** up / down were first counted on per-question means (any change in correct runs) while McNemar used majority outcomes, so p could not be reproduced from the counts shown (017 showed 1 up / 10 down with p = 0.13). Both now use majority outcomes; the p-values and verdicts are unchanged, the counts are not.

| Comparison (B vs A) | Metric | B − A [95% CI] | Up / down | McNemar p | Verdict |
|---|---|---|---|---|---|
| 002 vs 001 | accuracy | +11.1 [+1.1, +22.2] | 5 / 1 | 0.219 | suggestive |
| 003 vs 001 | accuracy | −5.6 [−18.9, +7.8] | 2 / 3 | 1.000 | not significant |
| 004 vs 002 | accuracy | −4.4 [−15.6, +7.8] | 2 / 5 | 0.453 | not significant |
| 005 vs 002 | evidence hit | +6.7 [−10.0, +23.3] | 4 / 2 | 0.688 | not significant |
| 005b vs 005 | accuracy | −5.6 [−15.6, +3.3] | 1 / 2 | 1.000 | not significant |
| 006 vs 005 | evidence hit | +6.7 [0.0, +16.7] | 2 / 0 | 0.500 | not significant |
| 007 vs 005 | evidence hit | +6.7 [0.0, +16.7] | 2 / 0 | 0.500 | not significant |
| 008 vs 007 | accuracy | −1.1 [−10.0, +7.8] | 2 / 1 | 1.000 | not significant |
| 009 vs 007 | accuracy | −6.7 [−17.8, +3.3] | 3 / 2 | 1.000 | not significant |
| 010 vs 007 | evidence hit | −20.0 [−36.7, −3.3] | 1 / 7 | 0.070 | suggestive |
| 011 vs 007 | accuracy | +12.2 [+1.1, +25.6] | 5 / 0 | 0.062 | suggestive |
| 012 vs 011 | accuracy | +5.6 [−1.1, +13.3] | 3 / 0 | 0.250 | not significant |
| 015 vs 012 | accuracy | −12.2 [−24.4, −1.1] | 0 / 4 | 0.125 | suggestive |
| 016 vs 012 | accuracy | +10.0 [−2.2, +23.3] | 4 / 2 | 0.688 | promising, not significant |
| 016 vs 012 | evidence hit | +21.1 [+5.6, +37.8] | 8 / 1 | 0.039 | significant (unmatched page budget) |
| 017 vs 016 | accuracy | −13.3 [−23.3, −3.3] | 1 / 6 | 0.125 | suggestive |
| 018 vs 016 | accuracy | −13.3 [−22.2, −4.4] | 1 / 4 | 0.375 | suggestive |
| 019 vs 016 | accuracy | −7.8 [−18.9, +2.2] | 1 / 4 | 0.375 | not significant |
| 020 vs 016 | accuracy | −5.6 [−15.6, +4.4] | 2 / 3 | 1.000 | not significant |
| 020 vs 019 | accuracy | +2.2 [−7.8, +13.3] | 4 / 2 | 0.688 | not significant |
| 021 vs 012 | accuracy | +1.1 [−6.7, +11.1] | 1 / 1 | 1.000 | not significant |
| 021 vs 012 | evidence hit | +10.0 [0.0, +23.3] | 3 / 0 | 0.250 | not significant |
| 021 vs 016 | accuracy | −8.9 [−20.0, +2.2] | 1 / 3 | 0.625 | not significant |
| 021 vs 016 | evidence hit | −11.1 [−27.8, +4.4] | 2 / 6 | 0.289 | not significant |
| 013 vs 014 (test) | accuracy | +33.9 [+25.3, +42.5] | 44 / 2 | < 0.001 | significant |
| 022 vs 013 (test) | accuracy | +7.5 [+1.9, +13.3] | 13 / 3 | 0.021 | significant |
| 022 vs 013 (test) | evidence hit | +11.1 [+5.3, +17.5] | 17 / 2 | 0.001 | significant |

## 021: RAG at the agent's context budget

- **Hypothesis:** 016's lead over 012 comes mostly from reading more pages (6.1 distinct pages, 24.6k context chars vs 5.0 and 15.9k), not from searching; RAG with 8 pages would close most of the gap.
- **Change:** `MAX_PAGES=8` on 012's config (22.4k context chars, 7.1 distinct pages). Dev only.
- **Result:** accuracy 74.4% [60.0–87.8] vs 012 +1.1 [−6.7, +11.1] (1 up / 1 down, p = 1.0) and vs 016 −8.9 [−20.0, +2.2] (1 / 3, p = 0.63); evidence hit 76.7% vs 66.7% (+10.0 [0.0, +23.3], 3 / 0) and 87.8%; refusals 0%. 5.3k in / 287 out tokens, $0.0053 at list price ($0.0018 in runs 2–3, which hit the prompt cache from run 1); p50 1.8 s, p95 3.0 s with page text from the pages table (no PDF cold start).
- **Decision:** hypothesis rejected: extra pages close about half the evidence-hit gap but about 1 of the agent's 10 accuracy points, so the agent's lead is not mostly context (though 016 vs 012 is itself not significant). `MAX_PAGES` stays 5. 022 (016 on test, n = 120) is the agent's real test. Reproduce from `ec53c44`.
- **Example:** 00678 (Boeing gross margin): 0/3 at 8 pages, as at 5; the income statement (page 54) never ranks for the question's wording, while the agent's own query finds it (3/3). 00735 (PepsiCo legal) 0/3 → 3/3 vs 012 from the extra pages.

## 022: the agent on the held-out test split

- **Hypothesis:** 016's dev lead over 012 (+10.0, not significant at n = 30, and not explained by context per 021) holds on the 120 unseen test questions.
- **Change:** none; 016's config (`ANSWER_MODE=agent`, tools v1, format v1, ≤ 6 steps) on `--split test`, 3 runs, compared with 013 (012 on test). Measured once; no decision taken on test.
- **Result:** accuracy 79.4% [72.8–85.6] vs 71.9%: +7.5 [+1.9, +13.3], 13 up / 3 down, McNemar p = 0.021, significant. Evidence hit 90.3% vs 79.2% (+11.1 [+5.3, +17.5], 17 / 2, p = 0.001); refusals 0.3% vs 5.0%. 2.84 tool calls per question, step limit in 31/360; 6.2 distinct pages, 27.3k context chars; 19.0k in / 321 out tokens, $0.0094 measured (49% cache reads), $0.0157 at list price without caching, vs ~$0.0041 for RAG (012, dev); p50 3.5 s, p95 5.8 s, no errors.
- **Decision:** the agent is the more accurate config on unseen questions, at 2.3x the cost as measured (3.8x at list price without caching; 012's $0.0041 had no cache reads recorded). `ANSWER_MODE` stays `rag` by default until that trade-off is decided and the judge is validated (the gain is measured by the same judge). Reproduce from `ab4d4e6`.
- **Example:** gains are mostly multi-input calculations: 04103 (General Mills cash conversion cycle) and 06655 (Amazon DPO) 0/3 → 3/3, 06741 (Walmart 3-year EBITDA margin) 0/3 → 3/3; losses 10136 (General Mills metric) 3/3 → 0/3, 00215 (Verizon capital intensity) and 02024 2/3 → 1/3.

## 023: RAG in the open setting (routed, no doc_name)

- **Hypothesis:** with routing right on all 30 dev questions (routing_dev_v2), withholding `doc_name` costs RAG little.
- **Change:** `make eval NAME=023_open_rag OPEN=1` on 012's config: each question routed first (`routing.resolve`: one structured-output call extracts company / fiscal year / quarter / report type, then deterministic matching over all 84 ingested filings), then answered from the routed filing. Routing tuned on dev only: one prompt rule (a forecast for year N is in year N−1's report), dev routing 29/30 → 30/30; then one run on all 150, 131/150 (87.3%; test 101/120). Caveat: the test questions were read while the router was being built, so the test routing accuracy (84.2%) may be slightly optimistic.
- **Result:** accuracy 68.9% [53.3–83.3] vs 73.3%: −4.4 [−11.1, +2.2], 0 up / 2 down, p = 0.50. Routed to the gold filing 89/90 (00494 ambiguous in one run); evidence hit 65.6% vs 66.7% (−1.1). Routing adds ~0.9 s p50 and ~$0.0005 (≈540 in / 30 out tokens).
- **Decision:** routing is adopted as the path for questions without a `doc_name` (`/ask`, CLI). The given-filing setting stays the benchmark default; open is reported alongside. Test not run in the open setting.
- **Example:** routing misses on test (not tuned on): earnings-release questions that name only the year go to the 10-K (MGM 00382, Amcor 01928); same-year 8-Ks are ambiguous (PepsiCo 00705); questions without a company are unresolved (00288).

## 024: the agent in the open setting

- **Hypothesis:** the agent, starting from the routed filing with `find_filings` and `search_filings(query, doc_name)`, matches 016 on dev (routing is right on dev).
- **Change:** `ANSWER_MODE=agent make eval OPEN=1`. Open setting only: three tools, `search_filings` defaults to the routed filing, prompt names it. With a `doc_name` given, the tools and prompt are 016's, byte for byte.
- **Result:** accuracy 68.9% [54.4–82.2] ± 10.2 vs 83.3%: −14.4 [−27.8, −2.2], 2 up / 5 down, p = 0.45 (suggestive); evidence hit 68.9% vs 87.8% (−18.9); routing 100%. 1.4 searches per question vs 1.8.
- **Decision:** rejected; the drop is the agent, not routing. With the filing as an argument it often wrote bare queries (10.6 words on average vs 12.8), and retrieval ranks on the query alone.
- **Example:** 00757 (AMD customer concentration) 3/3 → 0/3: query "customer concentration" vs 016's "customer concentration FY2022 major customer net sales 10% or more AMD annual report"; same for 00585, 00995, 01290.

## 025: open-setting agent with full search queries

- **Hypothesis:** telling the open-setting agent to put the company, period and line items in every query recovers 024's loss.
- **Change:** one prompt bullet (open setting only): write queries in full, e.g. "AMD FY2022 net revenue by segment"; `doc_name` only picks the filing.
- **Result:** accuracy 78.9% [66.7–90.0] ± 5.1: vs 016 −4.4 [−11.1, +2.2], 1 up / 1 down, p = 1.0; vs 024 +10.0 [−2.2, +23.3], 4 / 1. Evidence hit 80.0% vs 87.8% (−7.8 [−16.7, 0.0]); 1.2 searches per question; routing 98.9%; $0.0079 per question at list price, p50 5.2 s. `find_filings` called twice, other filings searched 3 times in 90 answers.
- **Decision:** adopted for the open setting. The remaining gap is not significant; it searches less than 016. Measuring the open setting on test is the user's call.
- **Example:** 00757 0/3 → 3/3 (13.0 words per query on average), query "AMD FY2022 customer concentration disclosure significant customers revenue concentration".

## Judge v2 (pending judge review)

- **Why:** v1's number rule ("up to 1%") left format cases to chance ($5,466M vs $5,466.3M, 0.0142 vs 1.42%) and had no rule for yes/no and judgment questions with wrong supporting figures.
- **Change:** `JUDGE_PROMPT_V2` (`JUDGE_VERSION = 2`): figures equal up to rounding, units or format, hedges allowed; yes/no and judgment questions need the gold conclusion and no materially wrong supporting figure. v1 is kept byte for byte (test). Every stored answer of all 29 eval results files (3,300 records, dev and test) was re-judged without re-running anything (`evals.rejudge`); verdicts are in `results/judge_v2/`, beside the v1 ones, results files untouched. Cost $7.10 at gpt-5.4 list price (aggregator figure, $2.50 / $15.00 per 1M tokens).
- **Result:** accuracy moves by at most ±5.6 points per config, most by 0–2. Key comparisons under v2 (v1 in brackets): 013 − 014 (test) +32.5 [+23.6, +41.4], 42 up / 4 down, p < 0.001 (+33.9, 44 / 2); 022 − 013 (test) +7.8 [+1.9, +13.9], 16 / 3, p = 0.004 (+7.5, 13 / 3, p = 0.021); 016 − 012 (dev) +10.0 [−3.3, +23.3], 4 / 2, p = 0.69 (same). Test accuracies: 014 39.4% [31.1–48.1], 013 71.9% [63.9–79.4], 022 79.7% [73.3–85.8]. Every conclusion stands.
- **Consistency:** 4,141 identical or near-identical answer pairs to the same question (502 within a file, 3,639 across files): 17 got different v2 verdicts, from 2 questions. 00757 (AMD customer concentration): the same "yes, concentration risk" answer without the 16% figure is accepted in some runs and rejected in others, a real judge inconsistency on what the gold requires. 01279: the two 019 answers differ in one supporting figure (investing "provided" cash), which v2 is meant to penalize.
- **Decision:** pending human review: README headline numbers stay v1 until the judge is validated against labels (`results/judge_labels_draft.csv` does not exist yet, so no review sheet was written). Note: `results/005b_expand_k10_repeat.json` carried the internal name "007_expand_p5_noexhibits" from when it was added (`415b42c`); its config (no exhibit exclusion) shows it is the repeat of 005. Its `name` field (and its v2 verdict file's) was corrected to "005b_expand_k10_repeat"; nothing else in either file changed.

## Judge v3: yes/no answers without an unasked-for figure (pending judge review)

- **Why:** under v2 the same "Yes, AMD reported customer concentration" answer (00757) was accepted in some runs and rejected in others for omitting the 16% figure the question did not ask for.
- **Change:** `JUDGE_PROMPT_V3` = v2 plus "a yes/no answer with the correct conclusion is correct even without a supporting figure the question didn't ask for; a wrong supporting figure makes it incorrect" (`JUDGE_VERSION = 3`, now the default; v1 and v2 unchanged, tested). Only yes/no questions (those opening with an auxiliary verb: does, is, has, ...) were re-judged; every other record keeps its v2 verdict (`rejudge --version 3 --base 2`, `results/judge_v3/`). 1,104 records re-judged, $2.36.
- **Result:** per config 0–4 records change and accuracy moves by at most 2.2 points. 00757 now passes where its answer is right; 00684 (Amcor gross margin) runs that said "Yes, improved" against a gold "No" now fail (v2 had passed one); 00723 (AMEX operating margin) answers that both call the metric unsuitable and conclude it "deteriorated" now fail in some configs (debatable). Key comparisons (v3): 013 − 014 +32.8 [+23.9, +41.7], 43 / 3, p < 0.001; 022 − 013 +8.1 [+2.2, +14.2], 15 / 3, p = 0.008; 016 − 012 +11.1 [−1.1, +24.4], 4 / 2, p = 0.69. Conclusions unchanged.
- **Decision:** v3 grades new runs; README headline numbers stay v1 until the judge is validated against human labels.

## 026: the agent with XBRL facts (dev, judge v3)

- **Hypothesis:** standard statement items read from the company's XBRL facts (edgartools) are more reliable than reading them off retrieved pages, and fill gaps when a page is not retrieved.
- **Change:** `AGENT_XBRL=true`: 016's agent and prompt plus `get_financial_facts(concept, period)`, bound to the filing's company (ticker from the FinanceBench name) with the filing's own fiscal year as the default period; the prompt adds the tool, when to use it, and "say where each figure came from: (XBRL: …) or (page N)". Off by default; 016 unchanged (byte-identity test). 3 runs, dev, judged by v3; 016 compared under its v3 verdicts.
- **Result:** 77.8% [64.4–90.0] ± 1.9 vs 82.2%: −4.4 [−13.3, +4.4], 2 up / 2 down, McNemar p = 1.0: no measurable difference. 1.18 XBRL calls per question (1.36 searches vs 016's 1.78); 28 of 106 XBRL calls failed, mostly on concept names the model invented (`pretax_income`, `current_assets`; the real ones are `income_before_tax`, `total_current_assets`), a few on facts a bank does not report (AXP operating income, COGS). Up: 00585 (Boeing tax rate, 1/3 → 2/3), 01964 (AmEx largest liability, 1/3 → 3/3, no XBRL used: run variance). Down: 00222 (AMD quick ratio, 2/3 → 0/3: current-assets lookups failed and the ratio was built wrong), 01009 (PepsiCo geographies, 3/3 → 1/3, no XBRL used: dropped North America). 016 has no refusals on dev, so the refusals on missing COGS, inventory, payables or PP&E (seen on test) cannot be checked here. Evidence hit 74.4% vs 87.8% (fewer searches). $0.0079 per question as measured (12.1k in / 414 out tokens, with cache reads; $0.0109 at list price without caching) vs ~$0.0127 for 016 at list price; p50 5.0 s, p95 7.7 s (016: 5.5 s / 10.6 s, with PDF cold starts).
- **Decision:** not adopted. XBRL gave no measurable gain on dev because the agent has no refusals there: 016 already answers every dev question, so the missing-figure refusals XBRL could fix do not occur (they do on test, which was not run). No FinanceBench config uses XBRL; the agent defaults stay at 016, and `AGENT_XBRL` stays as 026 ran (tool text, prompt and plain errors pinned by a test). The tool stays for live filings (open setting), improved after 026 and not evaluated on FinanceBench: its description lists all 66 standard concepts with their meanings (a snapshot of edgartools' registry, checked by a test), an unknown name gets an error naming the closest valid ones (fuzzy on names and meanings, with abbreviations such as pretax, COGS and PP&E spelled out: 026's invented `pretax_income`, `current_assets` and `income_tax_expense_benefit` now point to `income_before_tax`, `total_current_assets` and `income_tax_expense`), a concept the company never reports says so (COGS for a bank), and one reported but not for the period lists the periods it has.
