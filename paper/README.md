# Paper notes

The design and evaluation plan live in the project doc "VaultRetriever: a new project built from GoldenRetriever".
Tables and figures for the paper are generated into `results/RESULTS.md` and `results/figures/` by
`python -m experiments.plots`.

Points the implementation added to the design:

1. Depth budget actually used (OpenFHE, ring 2^15, 17 levels, 33-bit scale, 128-bit security):
   similarity 1, adaptive threshold 3, squash 5, degree-119 indicator 12, f5 15 (validity mask folded in), buckets 16.
2. The tangent approximation sigma ~ var/(2 sigma0) + sigma0/2 makes the adaptive threshold depth-free;
   by AM-GM it never under-estimates sigma.
3. A cheap odd squash 1.5x - 0.5x^3 doubles the safe input range of the Chebyshev indicator.
4. Scale-aware peeling: rows in the indicator's transition band come back as c * row; the decoder finds c from
   integrality and accepts only on a valid GCM tag (false acceptance 2^-128). The CKKS noise floor
   (0.03 median, 0.2 max per value after the bucket step) prevents recovery below c ~ 0.5; such rows leave a small residue that is reported.
5. OpenFHE's generic EvalPoly loses ~1e-4 on f7's large coefficients at these scales; low-depth explicit
   factorisations (f7 = x^4 (x^2 (70 - 20x) + 35 - 84x), depth 3) fix it.
6. A deserialized OpenFHE ciphertext is 3-6x slower to add/multiply until re-homed on the local context
   (adding it to a local Enc(0)); this alone took similarity from 19 s to 7 s.
