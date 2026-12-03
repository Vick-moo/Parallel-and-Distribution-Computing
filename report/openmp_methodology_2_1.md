2.1 OpenMP Strategy

Like the other technologies, the OpenMP implementation applies the same serial base algorithm to
the same deterministic data and reuses the same validation procedure, so that any difference in
execution time can only come from the parallelisation itself. The serial three-loop formulation
cannot, however, simply be annotated with a parallel directive. Every column of L depends on the
columns before it, so the outer loop carries a true dependency and must remain sequential. The
implementation therefore restructures the factorisation into a blocked right-looking form first,
and only then introduces parallelism at the points where the dependency analysis proves that the
iterations are independent. Two OpenMP models are used together: loop-level worksharing for the
diagonal block and the panel solve, and an explicit SPMD region for the trailing sub-matrix update.

2.1.1 Blocked Right-Looking Formulation

The matrix is divided into blocks of B = 128 columns. Each block iteration performs three
successive stages on the diagonal block, the panel directly below it, and the lower-right
sub-matrix:

potrf: the B × B diagonal block is factorised with the unblocked scalar formulas. Column j depends
on columns < j and remains serial, while the rows below the pivot are independent.

trsm: the panel below the factorised block is solved against it. The columns are again sequential
and the rows are again independent.

syrk: the trailing sub-matrix is updated by A22 −= L21·L21ᵀ. This stage has no loop-carried
dependency at all, because every element is produced from the finished panel.

For n = 4000 this yields 31 full panels of 128 columns and one final panel of 32 columns; the
ragged panel is handled by clamping the block width rather than by padding the matrix to a multiple
of B. The trailing update is by far the largest stage: it touches an (n − k) × (n − k) block for
every k, whereas the diagonal block touches B² elements and the panel touches (n − k) × B. This
asymmetry is what determines where the parallel effort is concentrated, and it is the reason the
panel stages are parallelised but not optimised further.

The block size was selected experimentally. B = 512 collapsed the algorithm into a single diagonal
block for the smaller matrices and lost the benefit of blocking entirely, while B = 64 reduced the
arithmetic density of the trailing update. B = 128 is the compromise: the diagonal block and the
panel remain short enough to keep the serial fraction small, and the trailing update is large
enough to amortise the barrier at the end of each stage.

2.1.2 Loop-Level Parallelism: potrf and trsm

The diagonal block and the panel solve use #pragma omp parallel for over the row index only. For a
fixed column j, row i reads L[i][0..j−1] and L[j][j], both of which were finalised before column j
began, and writes only L[i][j]. The read and write sets of any two rows are therefore disjoint, all
three Bernstein conditions hold, and the loop can be parallelised without synchronisation. The
column loop itself is never parallelised, because column j is a consumer of every column before it
and therefore carries a true dependency.

Scheduling differs between the two loops inside potrf. The column division performs identical work
per row and uses static scheduling. The rank-one update performs progressively more work as i
grows, so it uses dynamic scheduling with a chunk of four rows to prevent the last thread from
being left with the most expensive rows. trsm uses static scheduling for the same reason as the
column division. Every directive carries an if clause (rows >= 64) so that small loops, in
particular the final ragged panel, execute serially rather than paying a barrier for work that
cannot hide it.

2.1.3 SPMD Parallelism: syrk

The trailing update is expressed as an explicit SPMD region rather than as a worksharing loop.
Each thread obtains its identifier and the team size with omp_get_thread_num and
omp_get_num_threads, and then walks a block-cyclic sequence of rows in chunks of eight: thread t
processes chunks t, t + p, t + 2p, and so on. Block-cyclic assignment is used because the work per
row grows linearly with the row index. A contiguous split would give the highest-numbered thread a
disproportionate share, whereas round-robin chunks give every thread a similar mixture of cheap
and expensive rows while keeping each chunk of eight rows contiguous in memory.

Because each thread writes only the rows it owns, no atomic operation, critical section or
reduction is required anywhere in the factorisation. The accumulation order of every element is
fixed by the loop structure rather than by the thread schedule, so the result is deterministic:
the value of L does not depend on the number of threads executing the region.

2.1.4 Data Layout and Cache Behaviour

The matrix is stored as a single flat array with leading dimension ld, and element (i, j) is
addressed as W[i*ld + j]. Rows are contiguous, so the dot products in the trailing update vectorise
and prefetch well, and the same indexing serves every stage of the algorithm.

The implementation optionally supports cache-line padding, in which ld is rounded up to a multiple
of eight doubles so that every row begins on a 64-byte boundary and no two rows share a cache line.
The option exists because the corresponding CUDA variants depend on padding to avoid a cache-set
conflict, and it was therefore implemented here for the sake of a like-for-like comparison. For the
OpenMP version it is disabled by default: rows are written only by the thread that owns them, so
the false-sharing boundary is already avoided by the row-based decomposition, and the padding
changes the memory footprint without addressing the limiting factor. Section 3 reports the measured
effect of the option.
