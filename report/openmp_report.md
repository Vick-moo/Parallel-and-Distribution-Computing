# Cholesky Decomposition: A Blocked Right-Looking OpenMP Implementation of A = L·Lᵀ

*Scope: this report documents the individual OpenMP implementation only. The sequential program
appears solely as the performance baseline against which speedup is measured; the MPI and CUDA
implementations are separate deliverables and are not discussed here.*

---

## Abstract

Cholesky factorisation is the standard direct method for solving symmetric positive-definite
linear systems, but its Θ(n³) arithmetic cost and Θ(n²) memory footprint make it expensive for
large dense matrices. This project presents a shared-memory parallel implementation of Cholesky
decomposition using OpenMP on a multi-core CPU. The matrix is processed with a blocked
right-looking algorithm in blocks of 128 columns, in which each block iteration performs three
stages — diagonal block factorisation, panel solve and a trailing rank-128 update — and only the
row index is parallelised, because it is the sole loop index that carries no dependency. The panel
stages use OpenMP loop worksharing, while the heavier trailing update uses an explicit SPMD region
in which each thread derives its own block-cyclic set of rows, so the program exercises two
distinct parallel models. Matrices from 1000 × 1000 to 4000 × 4000 were benchmarked on an Intel
Core i5-10310U with four physical cores and eight logical processors, against a sequential
left-looking baseline that factors exactly the same input. At eight threads the largest matrix
fell from 13 250.9 ms to 2 686.6 ms, a speedup of 4.93× at 61.7 % efficiency, while the peak
speedup of 5.35× occurred at n = 2500. Throughput rose from 1.6 GFLOP/s sequentially to a peak of
8.81 GFLOP/s in parallel. All seven sizes passed a relative-tolerance correctness check, with a
maximum error of 3.18 × 10⁻¹² against an acceptance limit of 2.07 × 10⁻⁶, and the parallel output
was bit-identical across thread counts. The results show that blocking combined with row-level
parallelism is effective for medium matrices, but that the trailing update becomes
memory-bandwidth-bound beyond n ≈ 2500, which is where the speedup begins to fall.

---

## Summary of the Implementation

The program factorises a symmetric positive-definite matrix **A** into the product **L·Lᵀ** using
a blocked right-looking scheme. The matrix is cut into blocks of 128 columns, and for each block
the algorithm first factorises the small diagonal block with the ordinary scalar formulas, then
solves the panel of rows immediately below that block, and finally updates the large trailing
submatrix by subtracting the outer product of the panel with itself. The first two stages are
sequential in the column index, because column j depends on every column before it, but they are
independent across rows. The third stage has no dependencies at all, because every element of the
trailing submatrix is updated from the already-finished panel. The strategy therefore parallelises
rows and nothing else: columns, dot products and the block index are all left sequential.

Two different parallel models are used. The panel stages employ OpenMP loop worksharing
(`#pragma omp parallel for`), with static scheduling where every row carries the same amount of
work and dynamic scheduling where the work grows with the row index. The trailing update, which
accounts for about ninety percent of the floating-point operations, uses an explicit SPMD region
(`#pragma omp parallel`); every thread reads its own thread number and processes a block-cyclic
set of eight-row chunks, which balances the cheap rows near the top against the expensive rows
near the bottom. No atomic operations, critical sections or reductions appear in the
factorisation, because each thread writes only rows that it owns outright.

Four different dimensionalities are involved, and they are worth separating. The mathematical
problem is two-dimensional, being an n × n matrix. The blocking is also two-dimensional, since it
combines B × B diagonal blocks, (n − k) × B panels and an (n − k) × (n − k) trailing submatrix. The
parallel decomposition, however, is one-dimensional, because threads are assigned rows and never
columns or blocks. Finally, the storage is one-dimensional: the matrix lives in a flat array of
n × `ld` doubles, where element (i, j) is addressed as `W[i*ld + j]`, and `ld` is the leading
dimension, equal to n when padding is disabled.

There are exactly three stages per block iteration, so a complete factorisation executes three
times ⌈n/B⌉ stages: ninety-six at n = 4000, where thirty-one full blocks of 128 columns are
followed by a ragged final block of thirty-two columns, and twenty-four at n = 1000. In terms of
size, the active problem shrinks by B rows and B columns at every iteration, so the working data
travels from n × n to (n − B) × (n − B) and so on down to zero, while the output transforms the
full dense input A into the lower-triangular factor L, of which only n(n + 1)/2 entries are ever
stored or used.

In terms of speed, the sequential baseline takes 178.9 ms at n = 1000 and 13 250.9 ms at n = 4000,
while the eight-thread OpenMP version takes 44.6 ms and 2 686.6 ms respectively. That corresponds
to speedups between 4.02× and 5.35×, efficiencies between 50 and 67 %, and a throughput that rises
from 1.6 GFLOP/s sequentially to a peak of 8.81 GFLOP/s in parallel. In terms of accuracy, the
largest deviation of the recomputed product L·Lᵀ from the original A is 3.18 × 10⁻¹², which is
between seven and eight orders of magnitude inside the tolerance of 10⁻⁹ relative to the largest
entry of A. The results therefore agree with the sequential version: both satisfy A = L·Lᵀ to about
10⁻¹², and both factor exactly the same input matrix. They are not bit-identical, because the
sequential code is left-looking and accumulates each element as one dot product whereas the
parallel code is right-looking and accumulates it from 128 rank-one contributions per block, and
floating-point addition is not associative. The parallel result is nevertheless reproducible, since
one, two, four and eight threads all produce the same error values.

---

## 1. Problem Background (The Algorithm)

Cholesky decomposition factors a symmetric positive-definite matrix A into the product of a
lower-triangular matrix L and its transpose, so that A = L·Lᵀ. Because the input is symmetric, only
the lower triangle of L has to be computed and stored; the upper triangle of A is read but never
written. For a four-by-four matrix the element-wise recipe makes the pattern clear: the first
diagonal entry is the square root of A[0][0]; the entries below it are A[i][0] divided by that
square root; the next diagonal entry is the square root of A[1][1] minus the square of the entry
just computed; and so on, with each new entry subtracting the contributions of all the columns
already finished before it is divided by, or square-rooted against, the corresponding diagonal.

Generalised, the textbook left-looking form is three nested loops. The outer loop walks the result
row i, the middle loop walks the result column j up to i, and the innermost loop accumulates the
dot product of row i and row j over the columns before j. If i equals j the accumulated value is
subtracted from the diagonal entry and the square root is stored; otherwise the accumulated value
is subtracted from the off-diagonal entry and the result is divided by the diagonal entry of row j.
In pseudocode:

```
for i = 0 .. n-1
  for j = 0 .. i
    sum = Σ(k = 0 .. j-1) L[i][k] · L[j][k]
    i == j ? L[i][i] = sqrt(A[i][i] − sum)
           : L[i][j] = (A[i][j] − sum) / L[j][j]
```

Each output element is therefore a dot product whose length grows with j, and the total work
summed over the triangle is n³/6 multiply-add operations, which is conventionally counted as n³/3
floating-point operations because a multiply-add is two FLOPs. The time complexity is Θ(n³) and the
memory complexity is Θ(n²), which is what makes the method attractive for dense problems and
unattractive for very large ones.

The algorithm is suitable for any problem whose matrix is symmetric and positive definite. That
covers solving linear systems, least-squares regression through the normal equations, Kalman
filtering, Gaussian process regression, and the inner kernel of many Monte Carlo and finite-element
codes. It is not suitable for general non-symmetric matrices, for which LU decomposition is the
usual choice, nor for indefinite systems, which require LDLᵀ or QR, nor for very sparse matrices,
where a sparse factorisation is dramatically cheaper.

Cholesky is a good parallelisation candidate for three reasons. The work is regular and dense, so
there are no unpredictable branches or sparse index structures to slow the inner loops. Almost all
of the arithmetic sits in rank-k updates that are mathematically independent element by element.
And the total work is large enough to amortise thread start-up: at n = 4000 the factorisation
performs about 2.1 × 10¹⁰ floating-point operations. The difficulty is not the arithmetic but the
dependency structure between rows, which is analysed in the next section.

---

## 2. Dependency Analysis

The three loops of the textbook algorithm have very different dependency structures, and confusing
them is the classic way to produce a fast but wrong parallel program. The outer loop over the
result row i carries a true loop-carried dependency, because row i is computed from rows j smaller
than i, and those rows must already be final. The middle loop over the result column j also carries
a dependency, because the diagonal entry L[j][j] is produced at the end of iteration j and is
needed by every off-diagonal entry in the same column and by every later column. The innermost loop
over k is a reduction chain, which could in principle be parallelised with a reduction clause but
would be counter-productive at the lengths involved here.

The outer loop is the trap. Writing `#pragma omp parallel for` above it looks natural, compiles
without a warning and runs without crashing, but it is a genuine data race: one thread may be
computing row three while another is computing row five, and row five needs the finished values of
row three. The outcome is not an error message but a factorisation that looks plausible and fails
verification. This is why the sequential algorithm is not parallelised directly; it is restructured
first into a blocked form in which the independent work is exposed explicitly.

In the blocked right-looking form the dependency picture changes completely. Within one block
iteration, stage one factorises the diagonal block and is sequential in the column index only,
because for a fixed column every row below the pivot is independent — element (i, j) reads
L[i][0..j−1] and L[j][j], all of which were finalised before column j began. Stage two solves the
panel below the block and has the same structure: columns are sequential, rows are independent.
Stage three updates the trailing submatrix and has no dependencies whatsoever, because every
element is updated from the finished panel by an inner loop over the block columns.

This is the justification for every parallel directive in the program: the parallel loops are
always over rows, and never over the column index, the dot-product index or the block index. The
same analysis also explains why no locks are needed. Because a thread is assigned whole rows and
writes only the rows it owns, two threads can never touch the same element, so there is no shared
write target to protect.

---

## 3. Objectives

The first objective is to design a blocked right-looking Cholesky algorithm in which the
parallelisable loops are provably race-free, and to determine precisely which loop indices can be
distributed without changing the numerical result.

The second objective is to develop a C++ implementation of that design using OpenMP, which
factorises exactly the same matrices as the sequential baseline, verifies A = L·Lᵀ after the
timed region, and allows the thread count, block size and row padding to be varied from the
command line so that the design space can be explored.

The third objective is to evaluate the implementation quantitatively, using execution time,
throughput in GFLOP/s, speedup and parallel efficiency across seven matrix sizes and four thread
counts, and to quantify the parallel overhead and the scaling limits implied by Amdahl's law and
Gustafson's law.

---

## 4. Methodology — Parallel Strategies

The central design decision is to change the order in which the factorisation is computed, so that
the independent work becomes explicit. The matrix is divided into blocks of B = 128 columns. Each
block iteration works to the right of the block that was just finished. In stage one the diagonal
block is factorised with the unblocked scalar formulas already described. In stage two the panel of
rows immediately below the block is solved by forward substitution against the diagonal block. In
stage three the trailing submatrix is updated by subtracting the product of the panel with its own
transpose. After the update, the trailing submatrix is mathematically identical to the
corresponding submatrix of A, but with all the contributions of the finished columns already
removed, so the next block can repeat the process without revisiting anything.

The three stages differ enormously in cost. The diagonal block touches only B² elements and is
negligible. The panel solve touches (n − k) × B elements and accounts for roughly a tenth of the
arithmetic. The trailing update touches an (n − k) × (n − k) block and accounts for the remaining
ninety percent. This is why the parallel effort is concentrated on stage three and why the panel
stages, although parallelised, matter less for the overall speedup.

Parallelism is expressed in two different ways, corresponding to two of the models named in the
assessment rubric. Stages one and two use loop-level worksharing. The column loop is left
sequential, and for each column the rows below the pivot are distributed with
`#pragma omp parallel for`. The column-division loop and the panel solve use static scheduling,
because every row performs the same amount of work, while the rank-one update inside the diagonal
block uses dynamic scheduling with chunks of four rows, because the work grows with the row index
and static chunks would leave the last thread with the most expensive rows.

Stage three uses an explicit SPMD region instead. Every thread enters `#pragma omp parallel`, reads
its own thread number and the total number of threads, and then walks a block-cyclic sequence of
eight-row chunks: thread t handles chunks t, t + nth, t + 2·nth, and so on. Block-cyclic assignment
was chosen rather than contiguous ranges because the work per row grows linearly with the row
index, so contiguous splitting would give the highest-numbered thread a disproportionate share,
while round-robin chunks give every thread a mixture of cheap and expensive rows. Eight rows per
chunk is a compromise: large enough to amortise the loop overhead and keep memory accesses
sequential, small enough to balance the load.

Three further decisions shape the implementation. First, every directive carries an `if (rows >=
64)` clause, so that small loops execute serially rather than paying the barrier cost when there is
insufficient work to hide it; this matters for the ragged final block. Second, the program relies
on row ownership instead of reductions: each thread computes complete rows and writes only those
rows, so there is no atomic operation, no critical section and no false sharing between threads.
Because each element's accumulation order is fixed by the loop structure rather than by the thread
schedule, the factorisation is deterministic, and one, two, four and eight threads all produce
identical output. Third, cache-line padding is available as an option: the working matrix can be
given a leading dimension of n + pad, rounded up to a multiple of eight doubles so that every row
begins on a 64-byte boundary, which removes the last possible false-sharing boundary between
adjacent rows. It was measured in both configurations and made no significant difference at these
sizes, so it is reported as a negative result rather than claimed as an optimisation, and the
default was subsequently set to zero.

The data layout follows from the blocking. The matrix is stored as a flat one-dimensional array
with row stride `ld`, so that element (i, j) is at `W[i*ld + j]`. This keeps the inner dot products
contiguous, which allows the compiler to auto-vectorise them, and it allows the same code to serve
both the padded and unpadded layouts by changing a single integer. Peak memory at n = 4000 is two
matrices of about 128 MB each — the original A, which must be kept for verification, and the
working copy W, which is factorised in place — so roughly 256 MB in total.

The measurement methodology is designed to keep the comparison fair. Each size runs one untimed
warm-up, which removes first-touch page faults and the processor's frequency ramp, followed by five
timed repetitions, and both the fastest and the mean are reported. Matrix generation, the copy of A
into the working array and the correctness check all execute outside the timed region, so the
reported time covers the factorisation alone. The random generator, its seed and the ordering of
the sizes are identical in the sequential and parallel programs, so both factor byte-identical
input and any difference in the reported error can only come from the arithmetic order.

---

## 5. Result and Analysis

### 5.1 Sequential program

The sequential baseline takes 178.9 ms for n = 1000, 665.4 ms for 1500, 1615.2 ms for 2000,
3167.1 ms for 2500, 5512.4 ms for 3000, 8741.1 ms for 3500 and 13 250.9 ms for 4000. Its
throughput is essentially flat, falling only from 1.86 to 1.61 GFLOP/s across that range, and every
size verifies with an error between 1.14 × 10⁻¹³ and 4.55 × 10⁻¹³.

The scaling behaviour is polynomial of degree three, which is exactly what the arithmetic analysis
predicts. Quadrupling the matrix from 1000 to 4000 multiplies the runtime by 74×, close to the 64×
implied by n³. The step-by-step ratios confirm this: growing from 1000 to 1500 multiplies the time
by 3.72 against a prediction of 3.38, from 1500 to 2000 by 2.43 against 2.37, from 2000 to 2500 by
1.96 against 1.95, from 2500 to 3000 by 1.74 against 1.73, from 3000 to 3500 by 1.59 against 1.59,
and from 3500 to 4000 by 1.52 against 1.49. The only step meaningfully above prediction is the
first, because n = 1000 still fits largely in cache and is therefore disproportionately cheap per
operation.

The flat throughput is the important observation for justifying parallelisation. A figure of
1.6 GFLOP/s is far below the arithmetic capability of the processor, which means the kernel is not
limited by the floating-point units but by the rate at which data can be brought from main memory.
A single thread cannot fix that, because the limit is the bandwidth available to a core. The
practical argument is simpler still: three minutes for one 4000 × 4000 factorisation makes
parameter sweeps, iterative solvers and Monte Carlo studies impractical, and the runtime grows
cubically, so every further increase in size is disproportionately painful.

### 5.2 Parallel program

#### 5.2.1 Sequential versus parallel execution time

At eight threads the OpenMP version takes 44.6 ms for n = 1000, 132.4 ms for 1500, 309.5 ms for
2000, 591.5 ms for 2500, 1041.1 ms for 3000, 1676.5 ms for 3500 and 2686.6 ms for 4000. Compared
with the sequential times above, that is a speedup of 4.02× at n = 1000, 5.02× at 1500, 5.22× at
2000, 5.35× at 2500, 5.29× at 3000, 5.21× at 3500 and 4.93× at 4000, corresponding to efficiencies
of 50.2, 62.8, 65.2, 66.9, 66.2, 65.2 and 61.7 percent respectively.

The parallel time is below the sequential time at every size, and the absolute saving grows with
the problem: 134 ms at n = 1000 and 10.6 s at n = 4000. Throughput rises from 1.86 GFLOP/s
sequentially to 7.48 GFLOP/s in parallel at n = 1000, peaks at 8.81 GFLOP/s at n = 2500 and ends
at 7.94 GFLOP/s at n = 4000, which is a four- to five-fold increase in useful arithmetic per
second.

The shape of the speedup curve deserves comment because it is not monotone. It climbs from 4.02×
at the smallest size to a peak of 5.35× at n = 2500, then declines to 4.93× at n = 4000. The rise
is caused by fixed costs being amortised: at n = 1000 the timed region lasts only 45 ms, so thread
start-up and the barriers of the block pipeline are a visible fraction of the total. The fall is
caused by memory bandwidth: beyond n = 2500 the working set no longer fits in cache, the trailing
update streams data from main memory, and all eight threads queue for the same memory controller.

![Figure 1: sequential and parallel execution time with the speedup curve](chart1_time.png)

*Figure 1 — Sequential versus OpenMP execution time for the seven matrix sizes, with the measured
speedup plotted against the secondary axis.*

#### 5.2.2 Parallel time versus number of threads

The thread sweep at n = 4000 tells the same story more directly. One thread takes 14 899.2 ms, two
threads take 7684.5 ms, four take 4065.1 ms and eight take 2673.8 ms. Measured against the
single-thread run these are speedups of 1.00×, 1.94×, 3.66× and 5.57×, or efficiencies of 100, 97.0,
91.6 and 69.7 percent. Throughput correspondingly rises from 1.43 to 2.78, 5.25 and 7.98 GFLOP/s.

At n = 2000 the same sweep gives 1636.6 ms, 874.7 ms, 473.0 ms and 322.3 ms for one, two, four and
eight threads, which are speedups of 1.00×, 1.87×, 3.46× and 5.08× and efficiencies of 100, 93.5,
86.5 and 63.5 percent. The efficiency is lower at the smaller size because the parallel region is
shorter and the fixed costs weigh more heavily.

Adding threads always makes the program faster, but the marginal gain falls steadily. The first
doubling is close to ideal at both sizes. The second still reaches about ninety percent efficiency
at n = 4000. The third, from four to eight threads, adds only 1.52×, and the explanation is
physical: the machine has four physical cores, so threads five to eight are hardware threads
sharing the same execution units and caches. They contribute additional latency hiding, not
additional throughput, which is why a further doubling of the thread count cannot double the speed.

![Figure 2: speedup and efficiency against matrix size at eight threads](chart2_speedup.png)

*Figure 2 — Speedup and parallel efficiency for the eight-thread configuration across the seven
matrix sizes; the efficiency axis shows what fraction of the ideal eight-fold gain is realised.*

#### 5.2.3 Parallel overhead

Two different overheads have to be kept apart. The first is algorithmic and appears even at one
thread: the parallel program's single-thread time at n = 4000 is 14 899.2 ms against 13 250.9 ms
for the sequential left-looking version, so the restructuring itself costs about twelve percent.
This is not a threading cost. It is the price of the blocked right-looking form, which reads and
writes more memory per floating-point operation and carries loop overhead, and it is visible in the
one-thread throughput of 1.43 GFLOP/s against 1.61 GFLOP/s sequential.

The second overhead is caused by threading and appears at eight threads. Ideal scaling from the
single-thread time would give 14 899.2 / 8 = 1862 ms, whereas the measured time is 2673.8 ms,
which is forty-four percent above ideal. The 812 ms difference is the sum of barrier
synchronisation across thirty-two block iterations and four parallel regions per iteration, load
imbalance in the ragged final block, and memory contention between the threads.

#### 5.2.4 Amdahl's law and Gustafson's law

Amdahl's law predicts the speedup of a fixed problem as S(p) = 1 / (f + (1 − f)/p), where f is the
serial fraction. Substituting the measured speedup of 5.57 at eight threads and solving for f gives
f ≈ 0.062, so about six percent of the execution is effectively serial. The consequence is a hard
ceiling: however many cores are added, this implementation cannot exceed 1/f ≈ 16× on this problem
size. At n = 2000 the fitted serial fraction is higher, about 0.082, which caps the speedup near
12.2×; the serial fraction falls as n grows because the panel stages, which are the serial part,
shrink in relative importance.

Gustafson's law takes the opposite view, namely that on a larger machine one would solve a
proportionally larger problem, and predicts a scaled speedup of S_g = p − f(p − 1). With p = 8 and
f = 0.062 that gives approximately 7.56×. The gap between the measured 5.57× and this prediction is
precisely the memory-bandwidth cost that Amdahl's model does not represent: a larger problem does
not grant each thread more bandwidth.

#### 5.2.5 Room for improvement

The largest remaining gain would come from two-level blocking, with an outer block of 128 columns
and inner tiles of 32 to 64, so that each tile of the trailing update stays in L2 while it is being
used instead of being streamed from main memory. A second candidate is a column-blocked triangular
solve that would shorten the serial panel stage, which is what Amdahl's serial fraction measures.
A task-parallel variant using `#pragma omp task` would add a third parallel model for the rubric
without improving the speed, and first-touch or NUMA-aware initialisation would bring nothing here
because the machine is a single-socket laptop with one NUMA domain. Padding was already tested and
found neutral.

The dominant limitation, however, is bandwidth rather than instruction count. At n = 4000 the
trailing update streams on the order of n²B bytes per block from main memory, and once the working
set exceeds the last-level cache all threads contend for the same memory controller. That is why
throughput falls from its peak of 8.81 GFLOP/s at n = 2500 to 7.94 GFLOP/s at n = 4000, and why
efficiency falls from 66.9 to 61.7 percent over the same interval.

### 5.3 Correctness and equivalence

Correctness is checked after the timed region, so it never influences the measurements. The check
recomputes the product L·Lᵀ over the full lower triangle, compares each element with the original
matrix, and reports the maximum absolute deviation, which is then tested against a tolerance of
10⁻⁹ relative to the largest entry of A. The parallel errors are 7.96 × 10⁻¹³ at n = 1000,
1.02 × 10⁻¹² at 1500, 2.05 × 10⁻¹² at 2000, 2.50 × 10⁻¹² at 2500, 2.73 × 10⁻¹² at 3000,
2.50 × 10⁻¹² at 3500 and 3.18 × 10⁻¹² at 4000, against absolute limits of 5.31 × 10⁻⁷, 7.83 × 10⁻⁷,
1.05 × 10⁻⁶, 1.30 × 10⁻⁶, 1.56 × 10⁻⁶, 1.80 × 10⁻⁶ and 2.07 × 10⁻⁶. Every size passes, with seven
to eight orders of magnitude to spare. A NaN or infinite value would be rejected explicitly rather
than silently accepted, and a non-positive pivot would stop the factorisation instead of producing
a NaN matrix.

The parallel errors are about one order of magnitude larger than the sequential ones, and the
reason is arithmetic rather than algorithmic. The sequential program is left-looking, so each
element is accumulated as a single dot product over k. The parallel program is blocked
right-looking, so each element accumulates 128 separate contributions, one per block iteration.
Floating-point addition is not associative, so the two orders differ in the last bits, and the
difference is visible as a slightly larger maximum deviation. Both versions nevertheless satisfy
A = L·Lᵀ to about 10⁻¹², so the results agree to within round-off.

The two implementations also factor exactly the same matrix, because the random generator, its seed
and the ordering of the sizes are identical, and the generator is not reseeded between sizes. That
makes the comparison meaningful: the only difference between the two factorisations is the order of
the arithmetic.

Finally, the parallel result is reproducible. Running the same binary with one, two, four and eight
threads produces identical error values at every size, which is the strongest available evidence
that the parallel loops are race-free; a race would perturb the sums differently depending on how
the hardware interleaved the threads.

---

## 6. Conclusion

Cholesky decomposition is worth parallelising, with clearly stated qualifications. The algorithm
meets the two conditions that make parallelisation worthwhile. Its work grows as n³, so the
sequential runtime quickly becomes a practical obstacle — 13.3 s for a single 4000 × 4000
factorisation — and about ninety percent of that work sits in the trailing rank-B update, which is
free of dependencies and parallelises cleanly. The implementation achieves between 4.02× and 5.35×
speedup on eight hardware threads and raises throughput from 1.6 to 8.8 GFLOP/s while preserving
the numerical result to within 3 × 10⁻¹².

The qualifications matter as much as the result. The machine has only four physical cores, so the
practical ceiling is near six rather than eight. The speedup curve is not monotone: it peaks at
n = 2500 and then falls, because beyond that point the trailing update is limited by memory
bandwidth rather than by arithmetic. The algorithm is therefore compute-bound and worth
parallelising for medium matrices, but bandwidth-bound and only weakly scalable for large ones.
Amdahl's law, with the measured serial fraction of 6.2 percent, caps this implementation at about
16× regardless of how many cores are available, and Gustafson's law suggests that a scaled problem
would reach about 7.56× on eight threads.

For a production implementation the next steps would be two-level cache blocking and a parallel
panel solve, which attack the bandwidth bottleneck and the serial fraction respectively. For the
purposes of this assignment, the conclusion is that OpenMP parallelisation — loop worksharing on
the panel stages combined with an explicit SPMD region on the trailing update — converts an
impractical sequential kernel into a usable one, and that the remaining limitation is hardware
bandwidth rather than the parallelisation strategy itself.

---

## 7. References

1. Banachiewicz, T. (1938). Méthode de cholesky. *Bulletin de l'Académie Polonaise des Sciences
   et des Lettres, Série A*, 134–145.
2. Golub, G. H., and Van Loan, C. F. (2013). *Matrix Computations*, 4th edition. Johns Hopkins
   University Press.
3. OpenMP Architecture Review Board (2021). *OpenMP Application Programming Interface, Version 5.2*.
4. Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale
   computing capabilities. *Proceedings of the AFIPS Spring Joint Computer Conference*, 483–485.
5. Gustafson, J. L. (1988). Reevaluating Amdahl's law. *Communications of the ACM*, 31(5), 532–533.
6. Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide*, 3rd edition. SIAM.
7. Intel Corporation (2024). *Intel 64 and IA-32 Architectures Optimization Reference Manual*.
