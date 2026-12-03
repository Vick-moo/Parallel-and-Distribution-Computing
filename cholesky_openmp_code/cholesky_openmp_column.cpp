// =============================================================================
//  cholesky_openmp_column.cpp
//
//  AMCS2103 Parallel and Distributed Computing
//  Computational Problem : Cholesky Decomposition   A = L * L^T
//  Implementation        : PARALLEL (OpenMP, COLUMN-ORIENTED right-looking)
//
//  Build (command line, MSVC) :
//      cl /O2 /DNDEBUG /EHsc /std:c++20 /openmp cholesky_openmp_column.cpp
//
//  Build (Visual Studio) : own project, "OpenMP Support" = Yes (/openmp).
//
//  Run:
//      cholesky_openmp_column.exe              <-- 7 sizes, 5 reps, all cores
//      cholesky_openmp_column.exe 10 4         <-- 10 reps, 4 threads
//
//  -----------------------------------------------------------------------------
//  STRATEGY 1 OF 2: ONE COLUMN AT A TIME
//  -----------------------------------------------------------------------------
//  This is the straightforward parallelisation of the right-looking scheme. For
//  each column k in turn the program does exactly two jobs:
//
//    1. divide the column below the pivot   L[i][k] = W[i][k] / L[k][k]
//    2. update the trailing sub-matrix      W[i][m] -= L[i][k] * L[m][k]
//
//  Job 1: for a fixed k, every row i > k writes only W[i][k] and reads only the
//  pivot, so the rows are independent and the loop is a #pragma omp parallel for.
//  Job 2: every element (i,m) with k < m <= i is written by exactly one thread,
//  and the values it reads from column k were finalised by job 1, so this loop is
//  independent as well.
//
//  The column loop itself stays sequential: column k is a consumer of every
//  column before it, so it carries a true (flow) dependency.
//
//  -----------------------------------------------------------------------------
//  TWO OPENMP MODELS
//  -----------------------------------------------------------------------------
//  Job 1 uses loop-level worksharing (#pragma omp parallel for).  Job 2 uses a
//  second model: an explicit SPMD region in which every thread enters the same
//  block and takes a block-cyclic set of rows using omp_get_thread_num() and
//  omp_get_num_threads().  The arithmetic is unchanged; only the assignment of
//  rows to threads differs.
//
//  The cost of this strategy is synchronisation. Each of the n columns pays two
//  barriers, giving 2n parallel regions (8000 at n = 4000), and the amount of work
//  in job 2 falls as (n - k)^2. The last columns therefore do almost nothing but
//  still pay a full barrier, and the pivot is computed by a single thread. The
//  blocked implementation (cholesky_openmp.cpp) exists to remove exactly this
//  cost: it pays three barriers per panel instead of two per column.
//
//  Everything around the kernel is identical to the blocked implementation:
//  the same xorshift64* generator and seed, the same positive-definite matrix
//  construction, the same warm-up and repetition protocol, the same A = L*L^T
//  verification with a relative tolerance, and the same results table. Both
//  programs therefore factor byte-identical input and can be compared directly.
//
//  Complexity: (n^3 - n)/6 multiply-adds, Theta(n^3) time, Theta(n*ld) space.
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cerrno>
#include <vector>
#include <chrono>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

// =============================================================================
//  [1] Timer
// =============================================================================
// steady_clock is monotonic: it only moves forward and never jumps backwards
// when the operating system re-syncs its time.
// =============================================================================
static double now_sec()
{
    using namespace chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// =============================================================================
//  [2] Reproducible pseudo-random number generator (xorshift64*)
// =============================================================================
// This block is copied verbatim from cholesky_sequential.cpp, including the
// fact that the generator is NOT re-seeded between matrix sizes. The two
// programs therefore factor byte-for-byte the same matrix for every n, which is
// what makes the speedup numbers in the report meaningful.
// =============================================================================
static uint64_t g_state = 12345ULL;     // must match the sequential version

static inline uint64_t rng_u64()
{
    uint64_t x = g_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_state = x;
    return x * 2685821657736338717ULL;
}

static inline double rng_unit()
{
    return (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
}

// =============================================================================
//  [3] Generate a guaranteed positive-definite matrix
// =============================================================================
// Identical to the sequential version: mirrored random entries in [-1, 1), and
// each diagonal entry set to (sum of |off-diagonals| in that row) + 1. By the
// Gershgorin circle theorem every eigenvalue is then >= 1 > 0, so the matrix is
// positive definite and Cholesky cannot fail.
// =============================================================================
static void make_positive_definite(int n, vector<double>& A)
{
    A.assign((size_t)n * (size_t)n, 0.0);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            double v = rng_unit() * 2.0 - 1.0;   // range [-1, 1)
            A[(size_t)i * n + j] = v;
            A[(size_t)j * n + i] = v;            // mirror into the upper half
        }
    }

    for (int i = 0; i < n; i++) {
        double rowsum = 0.0;
        for (int j = 0; j < n; j++) {
            if (j != i) rowsum += fabs(A[(size_t)i * n + j]);
        }
        A[(size_t)i * n + i] = rowsum + 1.0;     // the "+1" guarantees SPD
    }
}

// =============================================================================
//  [3b] Padded leading dimension
// =============================================================================
// pad = 0 returns the unpadded layout.  For pad > 0 the leading dimension is
// n + pad rounded up to a multiple of 8 doubles (one 64-byte cache line), so
// every row starts at the same offset inside a cache line and neighbouring
// rows are separated by a whole number of lines.
// =============================================================================
static int padded_ld(int n, int pad)
{
    if (pad <= 0) return n;

    int ld = n + pad;
    const int line = 8;                         // 8 doubles = 64 bytes
    if (ld % line != 0) ld += line - (ld % line);
    return ld;
}

// Copy the dense n x n matrix A into the leading dimension ld of W.
// The padding columns are left untouched; the factorisation never reads them.
static void copy_A_to_W(int n, int ld, const vector<double>& A, vector<double>& W)
{
    for (int i = 0; i < n; i++) {
        copy(A.data() + (size_t)i * n,
             A.data() + (size_t)(i + 1) * n,
             W.data() + (size_t)i * ld);
    }
}

// =============================================================================
//  [4] Column-oriented right-looking factorisation
// =============================================================================
// For each column k: take the pivot, divide the column below it, then update the
// trailing sub-matrix with the outer product of that column. A = L * L^T.
// The leading dimension ld lets the same code serve the padded and unpadded
// layouts; the column variant never reads the padding.
// =============================================================================
static bool cholesky_column(int n, double* W, int ld)
{
    for (int k = 0; k < n; k++) {

        double*       kr  = W + (size_t)k * ld;
        const double  d   = kr[k];

        // A non-positive pivot means the matrix is not positive definite.
        // !(d > 0.0) rather than (d <= 0.0) so that NaN is also rejected.
        if (!(d > 0.0)) return false;

        const double piv = sqrt(d);
        kr[k] = piv;

        const int rows = n - k - 1;
        if (rows <= 0) continue;

        // L[i][k] = W[i][k] / L[k][k]
        #pragma omp parallel for schedule(static) if (rows >= 64)
        for (int i = k + 1; i < n; i++) {
            W[(size_t)i * ld + k] /= piv;
        }

        // W[i][m] -= L[i][k] * L[m][k], lower triangle of the trailing block.
        // SECOND MODEL: explicit SPMD region with block-cyclic rows. The work
        // per row grows with i, so interleaving chunks of 8 rows balances the
        // load while keeping each chunk contiguous in memory.
        #pragma omp parallel if (rows >= 64)
        {
            int tid = 0;
            int nth = 1;
#ifdef _OPENMP
            tid = omp_get_thread_num();
            nth = omp_get_num_threads();
#endif
            const int chunk = 8;

            for (int base = k + 1 + tid * chunk; base < n; base += nth * chunk) {

                const int hi = (base + chunk < n) ? base + chunk : n;

                for (int i = base; i < hi; i++) {

                    double*      ir  = W + (size_t)i * ld;
                    const double lik = ir[k];       // read before any write to row i

                    for (int m = k + 1; m <= i; m++) {
                        ir[m] -= lik * W[(size_t)m * ld + k];
                    }
                }
            }
        }
    }

    return true;
}
// =============================================================================
//  [5] Correctness check: max |A - L*L^T|
// =============================================================================
// Same check and same tolerance as the sequential version. It reads L straight
// out of the lower triangle of W, so no extra n x n matrix is needed.
//
// The pass/fail decision is relative:  max|A - LL^T| / max|A|  <=  REL_TOL
// =============================================================================
static const double REL_TOL = 1e-9;

static double verify_factor(int n, const vector<double>& A, const double* W, int ld)
{
    double max_abs = 0.0;

    for (int i = 0; i < n; i++) {

        const double* ir = W + (size_t)i * ld;

        for (int j = 0; j <= i; j++) {          // L is lower triangular
            const double* jr = W + (size_t)j * ld;

            double s = 0.0;
            for (int k = 0; k <= j; k++) {      // this is (L * L^T)[i][j]
                s += ir[k] * jr[k];
            }

            double e = fabs(s - A[(size_t)i * n + j]);

            // A NaN or Inf would compare false against max_abs and leave it at
            // 0.0, which would make a broken result print PASS. Reject it.
            if (!isfinite(e)) return INFINITY;
            if (e > max_abs) max_abs = e;
        }
    }

    return max_abs;
}

// =============================================================================
//  [6] Result of one experiment
// =============================================================================
struct Result {
    int    n;
    double best_ms;      // fastest of the repetitions
    double avg_ms;       // average over all repetitions
    double a_max;        // max |A[i][j]|, scales the relative tolerance
    double current_err;  // max |A - L*L^T| for this matrix size
    bool   ok;           // false if the matrix was not positive definite
};

// =============================================================================
//  [7] Run one matrix size
// =============================================================================
static Result run_one(int n, int reps, int block, int ld)
{
    (void)block;                            // column variant has no block size
    Result r{};
    r.n  = n;
    r.ok = true;

    vector<double> A, W;

    make_positive_definite(n, A);
    W.assign((size_t)n * (size_t)ld, 0.0);

    // Largest entry of A, used to turn REL_TOL into an absolute limit.
    for (size_t i = 0; i < A.size(); i++) {
        double v = fabs(A[i]);
        if (v > r.a_max) r.a_max = v;
    }

    // Warm-up: one untimed run, so page faults, the CPU frequency ramp and
    // cold caches are not charged to the measured repetitions.
    copy_A_to_W(n, ld, A, W);
    if (!cholesky_column(n, W.data(), ld)) {
        r.ok = false;
        return r;
    }

    double t_best = 0.0;
    double t_sum  = 0.0;

    for (int rep = 0; rep < reps; rep++) {

        // W must start as a copy of A because the factorisation is in place.
        // The copy is outside the timed region, like the fill() in the
        // sequential version.
        copy_A_to_W(n, ld, A, W);

        double t0 = now_sec();

        bool ok = cholesky_column(n, W.data(), ld);

        double dt = now_sec() - t0;

        if (!ok) {
            r.ok = false;
            return r;
        }

        t_sum += dt;
        if (rep == 0 || dt < t_best) t_best = dt;
    }

    // Correctness check, outside the timed region.
    r.current_err = verify_factor(n, A, W.data(), ld);

    r.best_ms = t_best * 1000.0;
    r.avg_ms  = (t_sum / (double)reps) * 1000.0;

    return r;
}

// =============================================================================
//  [8] Print the results table (same layout as the sequential version)
// =============================================================================
static void print_table(const vector<Result>& r, int base_n)
{
    const char* sep =
        "+----------------------+--------------+---------------+---------------+----------------+-----------------+----------+";

    printf("\n%s\n", sep);
    printf("| %-20s | %-12s | %-13s | %-13s | %-14s | %-15s | %-8s |\n",
           "Reason for Selection", "Matrix Size", "Best Tp (ms)", "Average Tp (ms)",
           "Current Error", "Max Acceptable", "Status");
    printf("%s\n", sep);

    for (size_t i = 0; i < r.size(); i++) {

        char sizebuf[32];
        char reason[64];

        snprintf(sizebuf, sizeof(sizebuf), "%d x %d", r[i].n, r[i].n);

        double ratio = (double)r[i].n / (double)base_n;
        if (i == 0) snprintf(reason, sizeof(reason), "Baseline");
        else        snprintf(reason, sizeof(reason), "%gx scale up", ratio);

        if (!r[i].ok) {
            printf("| %-20s | %-12s | %13s | %13s | %14s | %15s | %-8s |\n",
                   reason, sizebuf, "FAILED", "FAILED", "-", "-", "FAIL");
            continue;
        }

        double acceptable = REL_TOL * r[i].a_max;
        const char* status = (r[i].current_err <= acceptable) ? "PASS" : "FAIL";

        printf("| %-20s | %-12s | %13.3f | %13.3f | %14.3e | %15.3e | %-8s |\n",
               reason, sizebuf, r[i].best_ms, r[i].avg_ms,
               r[i].current_err, acceptable, status);
    }

    printf("%s\n", sep);
}

// =============================================================================
//  [9] Parse the optional arguments: [repetitions] [threads] [block size]
// =============================================================================
// strtol with a range check, so "abc", "5abc" and overflow are rejected instead
// of silently becoming 0 or the default.
// =============================================================================
static bool parse_int(const char* s, int lo, int hi, int& out)
{
    errno = 0;
    char* end = nullptr;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE || v < lo || v > hi) return false;
    out = (int)v;
    return true;
}

// =============================================================================
//  main
// =============================================================================
int main(int argc, char** argv)
{
    const int sizes[] = { 1000, 1500, 2000, 2500, 3000, 3500, 4000 };
    const int nSizes  = (int)(sizeof(sizes) / sizeof(sizes[0]));

    int reps  = 5;
    int block = 128;
    int pad   = 0;                              // extra doubles per row (0 = none)
    int threads = 0;                            // 0 = use the OpenMP default

    if (argc > 1 && !parse_int(argv[1], 1, 1000, reps)) {
        printf("usage: %s [repetitions 1..1000] [threads 1..256] [block 16..1024] [pad 0..256]\n", argv[0]);
        return 1;
    }
    if (argc > 2 && !parse_int(argv[2], 1, 256, threads)) {
        printf("usage: %s [repetitions 1..1000] [threads 1..256] [block 16..1024] [pad 0..256]\n", argv[0]);
        return 1;
    }
    if (argc > 3 && !parse_int(argv[3], 16, 1024, block)) {
        printf("usage: %s [repetitions 1..1000] [threads 1..256] [block 16..1024] [pad 0..256]\n", argv[0]);
        return 1;
    }
    if (argc > 4 && !parse_int(argv[4], 0, 256, pad)) {
        printf("usage: %s [repetitions 1..1000] [threads 1..256] [block 16..1024] [pad 0..256]\n", argv[0]);
        return 1;
    }

#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
    const int nthreads = omp_get_max_threads();
#else
    // Compiled without /openmp (or without -fopenmp): every pragma is ignored,
    // so the program still runs and still verifies, but it is single-threaded.
    // Say so loudly rather than letting these timings reach a report.
    const int nthreads = 1;
    printf("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    printf("!!  COMPILED WITHOUT OpenMP - THIS RUN IS SINGLE-THREADED !!\n");
    printf("!!  MSVC: /openmp     g++: -fopenmp                        !!\n");
    printf("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
#endif

#ifdef NDEBUG
    printf("Build configuration : Release (/O2)   OK\n");
#else
    printf("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    printf("!!  DEBUG BUILD DETECTED - ALL TIMINGS ARE INVALID        !!\n");
    printf("!!  Switch to Release | x64 and rebuild before recording  !!\n");
    printf("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
#endif

    printf("Parallel Cholesky (OpenMP, column-oriented right-looking)\n");
    printf("Matrix sizes: %d   Repetitions per size: %d\n", nSizes, reps);
    printf("Threads: %d   Block size: %d   Padding: %d\n\n", nthreads, block, pad);

    vector<Result> results(nSizes);

    for (int s = 0; s < nSizes; s++) {
        const int ld = padded_ld(sizes[s], pad);
        printf("[%d/%d] n = %-5d ld = %-5d ... ", s + 1, nSizes, sizes[s], ld);
        fflush(stdout);

        results[s] = run_one(sizes[s], reps, block, ld);

        if (!results[s].ok) {
            printf("FAILED (matrix is not positive definite)\n");
        }
        else {
            // n^3/3 FLOPs for the whole factorisation.
            const double gflops =
                ((double)sizes[s] * sizes[s] * sizes[s] / 3.0) /
                (results[s].best_ms * 1.0e6);

            printf("best %9.3f ms   avg %9.3f ms   %6.2f GFLOP/s   max|A-LLt| = %.3e\n",
                   results[s].best_ms, results[s].avg_ms, gflops,
                   results[s].current_err);
        }
    }

    print_table(results, sizes[0]);

    printf("\nVerification: full lower triangle, max|A - L*L^T| compared with\n");
    printf("              REL_TOL * max|A|   (REL_TOL = %.0e).\n", REL_TOL);
    printf("Threads used: %d   Block size: %d   Padding: %d\n", nthreads, block, pad);

    return 0;
}
