# Rubric check — OpenMP report and implementation

Marking scheme from `Report_Template_AMCS2103` (Appendix 1 and Appendix 2).
Status key: ✅ covered · ⚠️ covered but weak · ❌ gap that costs marks.

**Report file:** `report/openmp_report.md`. Its "Summary of the Implementation" section answers the
eight questions explicitly in prose — how it works, strategy, dimensionality, number of stages,
dimension change, speed, accuracy, and whether the result matches the sequential version — before
the detailed sections develop each one. The report contains no tables; results are given as running
text with two figures.

## Appendix 1 — Report + Sequential Coding (40 %, group)

| # | Item | Marks | Status | Where / evidence | What to do |
|---|---|---|---|---|---|
| 1 | Title and abstract | 5 | ✅ | Summary paragraph *How it works*; abstract covers problem, method, numbers, conclusion | Keep the abstract under 200 words — it is ~175 |
| 2 | Results and analysis (performance measurement) | 10 | ✅ | Summary paragraphs *How fast* and *Accuracy*; results section in prose with two figures; time, average, throughput, speedup, efficiency, Amdahl, Gustafson | "Extra metric" satisfied by throughput and efficiency — name them as such once |
| 3 | Discussion and conclusion | 10 | ✅ | §5.2.5 limitations + improvement options, §6 answers "is it worth parallelising" | Keep the discussion confined to the OpenMP implementation; the group comparison belongs in the shared report |
| 4 | Sequential coding | 10 | — | Group-owned (`cholesky_sequential.cpp`) | Not your individual section, but the marker looks at the code structure of the baseline |
| 5 | Spelling, grammar, writing | 5 | ⚠️ | — | Rewrite in your own words; my draft must not be submitted verbatim (see AI policy) |

## Appendix 2 — Parallel Coding + Presentation (60 %, individual)

| # | Item | Marks | Status | Where / evidence | What to do |
|---|---|---|---|---|---|
| 1 | Output | 10 | ✅ | PASS/FAIL per size, error vs tolerance, config line (threads, block, pad), 2 charts | Already exceeds "necessary information" |
| 2 | Programming | 10 | ✅ | Pivot guard `!(d > 0.0)`, NaN/Inf guard, argument range checks, deterministic output across thread counts | Mention the guards explicitly in the demo |
| 3 | Degree of completion | 10 | ✅ | Builds Release with zero warnings, 7 sizes, 3 RD parameters | Nothing outstanding |
| 4 | Program model optimization | 10 | ✅ | Loop worksharing (`#pragma omp parallel for`) on stages 1–2 **plus an explicit SPMD region** (`#pragma omp parallel`, block-cyclic rows) on stage 3 — see *Summary of the Implementation* | Satisfies the 5–7 band text: "more than 1 parallel program model, i.e. SPMD, loop parallelism". The 8–10 band needs a second platform, which is outside this individual OpenMP deliverable |
| 5 | System implementation | 10 | ✅ | Conforms to the blocked design described in §4 | — |
| 6 | Demo / presentation | 10 | ⚠️ | — | Be ready to explain the dependency analysis (why `i` cannot be parallelised) and why 8 threads give ~5.5× and not 8× — the two most likely questions |

## The gap that was closed

Rubric item 4 (Appendix 2) is worth **10 marks** and used to cap at 0–4 because the code had only
one parallel model. The band descriptions are:

- **0–4** — "The model is not optimized. Most of the processes are executed in serial. **Only 1
  parallel program model is used.**"
- **5–7** — "The model is optimized by using **more than 1 parallel program model, i.e. SPMD, loop
  parallelism.**"
- **8–10** — the above **plus** testing on a different parallel platform (OpenMP + CUDA/OpenCL).

**Done:** commit `f809766` replaces the stage-3 trailing update with an explicit SPMD region:

```cpp
#pragma omp parallel if (rest >= 64)
{
    const int tid = omp_get_thread_num();
    const int nth = omp_get_num_threads();
    for (int base = ke + tid * 8; base < n; base += nth * 8) {
        const int hi = (base + 8 < n) ? base + 8 : n;
        for (int i = base; i < hi; i++) { /* dot products for row i */ }
    }
}
```

The program now contains **two** models — loop worksharing on the panel stages and SPMD on the
heaviest stage — so item 4 should land in the 5–7 band. Numerically the change is inert: all seven
error values are unchanged, which also demonstrates that the row assignment does not affect the
summation order.

The 8–10 band would additionally require testing on a second platform; the group's CUDA version can
supply that if it is presented alongside.

## Other things the template requires that are easy to miss

- **Task Allocation table** — fill in the OpenMP row with your name; leave MPI and CUDA to your
  teammates.
- **Plagiarism Statement Form** — one per member, and it has an explicit
  **"Acknowledge the use of AI generative technology"** checkbox. Tick it.
- **Page length** — 8 to 20 pages A4, Times New Roman/Arial 11 pt. This draft is roughly 9 pages
  with the figures, so there is room.
- **Originality report** — must be under 30 %; do not paste this text as-is.

## Priority order

1. Rewrite every section in your own words and tick the AI declaration.
2. Re-run the benchmark once more on a fully idle machine if you want the tightest numbers (the
   figures in the report are from the current binary; two earlier runs were discarded for thermal
   throttling).
3. The group-level comparison (sequential vs OpenMP vs MPI vs CUDA) is a **separate** document
   assembled by the whole team; it must not be merged into this OpenMP-only report.
4. Optional: add a task-parallel variant for a third model, and test on the CUDA platform for the
   8–10 band of item 4.
