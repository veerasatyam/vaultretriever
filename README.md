# VaultRetriever

Non-interactive encrypted retrieval over an **encrypted corpus**, with a **compact oblivious (bucketed) return**, for
**local RAG**. The cloud server stores only AES-256-GCM ciphertext, receives one CKKS-encrypted query, and sends back a
fixed-size encrypted answer. The user's device holds every key and runs the language model.

Built from *GoldenRetriever* (Gao et al., arXiv:2607.29019): we keep its one-round, threshold-based CKKS retrieval and
change what it leaves open (plaintext corpus, full B x T return, trusted third party, fixed threshold).

| # | Contribution | Code |
|---|---|---|
| C1 | Corpus stored as 544-byte AES-256-GCM rows (`doc_id | nonce | ct | tag`), a B x 544 byte matrix the server computes on | `vault/crypto/rows.py` |
| C2 | Byte-domain polarization with an explicit error budget `delta' < 1/(510 n_b)` | `vault/he/polarize.py` |
| C3 | Bucketed oblivious return `Y = A diag(m) X` (IBLT style, 3 hashes from the public nonce); the GCM tag detects pure buckets, the device peels collisions, including *scaled* rows from the threshold's transition band | `vault/he/buckets.py`, `vault/decode.py` |
| C4 | Two parties: the device holds the CKKS secret key, AES and X25519 keys (passphrase-encrypted vault) and runs the LLM | `app/` |
| C5 | Adaptive per-query threshold `mu + alpha sigma` under encryption, with a depth-free tangent approximation of sigma | `vault/he/threshold.py` |
| C6 | BEIR SciFact evaluation (BM25 hard negatives) against FAISS and a GoldenRetriever re-implementation, plus an embedding-inversion leakage test | `experiments/`, `baselines/` |

## How a query works

```
device                                              server (honest but curious)
------                                              ---------------------------
embed question -> unit vector q (384-d)
Enc(q replicated)  ---- one CKKS ciphertext ---->   s = gamma * D q          (Halevi-Shoup diagonals, BSGS)
                                                    t = s - mu - alpha*sigma (rotate-and-sum stats)
                                                    m = f5(cheb_119(squash(t)))   0/1 mask, slots >= B zeroed
                                                    Y = A diag(m) X          (n_buckets x 544 values, always)
decrypt, round to bytes  <--- fixed-size reply ---  compressed to one RNS tower
GCM-verify each bucket, peel collisions
local LLM answers from the recovered chunks
```

Parameters: OpenFHE CKKS, ring 2^15, 17 levels, 33-bit scale, 128-bit security, no bootstrapping. Every rotation is
built from power-of-two keys. Depth: similarity 1, threshold 3, squash 5, indicator 12, f5 15, buckets 16.

## Repository layout

```
vault/          shared library (crypto exists once, tested once)
  crypto/       rows.py (AES-GCM rows), keywrap.py (X25519 / RSA-OAEP), ckks.py (OpenFHE), he_thread.py
  he/           packing.py, similarity.py, threshold.py, polarize.py, buckets.py
  decode.py     rounding, GCM check, (scaled) peeling decoder
  pipeline.py   the server-side homomorphic pipeline
  embed.py      sentence-transformers (bge-small), offline hash embedder, LSA
  protocol.py   wire formats
server/         FastAPI: main.py, store.py, engine.py, audit_log.py
app/            Streamlit device app: Home.py, pages/ (Upload, Ask, Share, Server View),
                keyvault.py, client.py, device.py, generator.py
baselines/      faiss_plain.py, golden_retriever.py
experiments/    datasets.py, rq1..rq5, leakage_inversion.py, plots.py
tests/          unit tests per module + full-protocol and two-user app tests
paper/          notes for the write-up
scripts/        demo_cli.py
```

`server/` never imports `app/` or `vault/decode.py`; `tests/test_import_graph.py` enforces it.

## Install

Python 3.10 to 3.13 on Linux or macOS (OpenFHE wheels: `pip install openfhe`). On Windows use WSL2 or Docker.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch, much smaller
pip install -r requirements.txt
```

## Run

**Tests** (small insecure ring so they finish in a few minutes):

```bash
pytest
```

**One-command demo in the terminal** (in-process server, 128-bit parameters, sample documents in `data/sample_docs/`):

```bash
python scripts/demo_cli.py            # add --fast for a quick look with insecure parameters
```

**The app** (two terminals: the cloud server and the device):

```bash
uvicorn server.main:create_app --factory --port 8000
streamlit run app/Home.py
```

Create an account (generates CKKS keys and uploads the evaluation keys), upload files on **Upload**, ask on **Ask**,
share with another account on **Share**, and open **Server View** to see exactly what the server stores and receives:
544-byte ciphertext rows, encrypted titles, and the same response size for every question, including ones with no match.

Or with Docker: `docker compose up` and open http://localhost:8501.

### Local LLM

The answer step is pluggable (`app/generator.py`), set in the app sidebar or `VR_GENERATOR`:

* `extractive` (default): no model, picks and cites the best-matching sentences. Runs on any laptop.
* `ollama:llama3.2:3b` or `ollama:qwen2.5:3b`: install [Ollama](https://ollama.com), `ollama pull llama3.2:3b`.
* `hf:Qwen/Qwen2.5-0.5B-Instruct`: through `transformers` on CPU.

### Embeddings

`auto` uses `BAAI/bge-small-en-v1.5` (downloaded on first use). Without internet access it falls back to an offline
hash embedder (`hash`). Everyone who shares documents must use the same model.

## Experiments

```bash
python -m experiments.rq1_quality --B 100 --negatives hard --n-he 20     # quality vs FAISS and GoldenRetriever
python -m experiments.rq2_buckets                                       # decode success, response sizes
python -m experiments.rq3_error_budget                                  # polarizers vs the error budget
python -m experiments.rq4_threshold                                     # fixed tau vs adaptive mu + alpha sigma
python -m experiments.rq5_end_to_end --Bs 100,500,1000,2000             # per-stage latency, sizes
python -m experiments.leakage_inversion [--vec2text]                    # what Mode A embeddings leak
python -m experiments.plots                                             # results/RESULTS.md + figures
```

`--embedder` picks the model (`auto`, `st:<name>`, `lsa`, `hash`); `--dataset` takes `scifact` or any BEIR name
(`nfcorpus`, `fiqa`, ...). SciFact is fetched from the AllenAI release; other BEIR sets from the BEIR mirror.

The numbers in `results/` were produced in a sandbox that could not download Hugging Face models, so they use the
`lsa` embedder (TF-IDF + SVD fitted on the corpus). **Re-run with the default `--embedder auto` (bge-small) for the
paper.** The cryptographic results (latency, sizes, decode behaviour, error budget) do not depend on the embedder.

## Findings so far

See `results/RESULTS.md` for the tables. In short:

* **Latency.** About 11 s (B = 100) to 17 s (B = 1,000) and 23 s (B = 2,000) of server time per query on 4 CPU cores
  at 128-bit security (GoldenRetriever reports 1,052 s at B = 100 and 4,361 s at B = 1,000; our re-implementation of
  it with the same packing runs in about 8 s, so most of that gap is packing, not the method). Similarity (512
  diagonals) does not grow with B up to 16,384 chunks; the bucket step grows linearly with B.
* **Response size.** One 0.53 MB ciphertext for 30 buckets at any B up to 16,384, against 18 MB (B = 1,000) for
  returning every masked row and 4.2 MB for GoldenRetriever's B x 128 tokens.
* **Quality (SciFact, B = 100, BM25 hard negatives, LSA embedder).** At the same selection budget (at most 12 chunks
  in 95% of queries), the adaptive threshold reaches recall 0.56 against 0.14 for the best fixed tau; plaintext FAISS
  top-10 reaches 0.61. Under encryption, the exact selection was recovered in 17 of 20 queries with 30 buckets (one
  ciphertext) and 19 of 20 with 60 buckets (two ciphertexts).
* **Leakage (Mode A).** A ridge-regression bag-of-words attack recovers 10 words per chunk at 92% precision from LSA
  embeddings and 53% from the hash embedder (13% for a frequency prior). Plaintext embeddings leak topic words; Mode B
  is the fix.
* **Error budget.** GoldenRetriever's f7 bound is not met at its own delta = 0.02 (5.6e-6 against 8.3e-7). Under
  bucketing the tolerance is 1/(510 n_b); a degree-119 indicator (error ~5e-3) followed by f5 (depth 3, mask folded in) meets it at the loads used.
  The OpenFHE generic `EvalPoly` loses ~1e-4 on f7's large coefficients, so the polynomials are evaluated in explicit
  low-depth factorisations.
* **Adaptive threshold.** On SciFact hard negatives, mu + alpha sigma gives higher recall than any fixed tau at the
  same number of selected chunks, and almost never selects nothing or more than the bucket budget.
* **Transition band.** Rows whose score lands within about +-0.03 of the threshold get a mask strictly between 0 and 1.
  The decoder recovers them by scale (they come back with their mask as a confidence). The bucket step adds CKKS
  noise of about 0.03 (median) to 0.2 (max) per value, so recovery is reliable for masks above about 0.5, which is
  exactly the rows the threshold selects; smaller ones leave a residue that is reported, not treated as a failure.

## Security notes and limitations

* Threat model: honest-but-curious server; malicious servers, side channels and traffic analysis are out of scope.
  Authentication is not implemented (research prototype on a trusted network).
* **Mode A** (implemented) keeps chunk embeddings in plaintext on the server; this is the one content leak, and
  `experiments/leakage_inversion.py` measures it. Mode B (CKKS-encrypted embeddings) would need 512 ciphertexts per
  16,384 chunks (several GB) with these parameters and is left as future work.
* The server learns: number of chunks, which user queries and when, the fixed response size. It never sees text,
  queries, scores, the mask or how many chunks matched.
* If more chunks pass the threshold than the buckets can hold (about n_buckets / 1.3), decoding is incomplete and the
  device reports it; raise alpha or the bucket count.
* Bucket decoding gets harder as B grows: every bucket sums about 3B / n_buckets masked rows, so the CKKS noise and
  the small masks of rows just below the threshold add up. In RQ5 the bucketed decode was complete in 6 of 8 runs at
  B = 500 to 2,000 (the full-return ablation in 8 of 8). More buckets (60 = two ciphertexts) or a stronger polarizer
  (f3 o f3, which needs one more level than ring 2^15 allows at 128-bit security without bootstrapping) are the fixes
  to evaluate.
* One query ciphertext is 9.4 MB and the evaluation keys are uploaded once (several hundred MB at 128-bit security).
* OpenFHE is only called from one long-lived thread (`vault/crypto/he_thread.py`); calling it from short-lived
  threads, as web servers do, crashes the process.
