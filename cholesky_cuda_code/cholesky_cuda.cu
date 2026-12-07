// =============================================================================
//  cholesky_cuda.cu
//
//  AMCS2103 Parallel and Distributed Computing
//  Computational Problem : Cholesky Decomposition   A = L * L^T
//
//  Two CUDA implementations in ONE file, run in ONE execution:
//
//    V1  naive     : one column at a time, three kernels per column
//                    (k_diag, k_scale, k_update), global memory only
//
//    V2  blocked   : panels of B columns, three block operations per panel
//                    (potrf, trsm, syrk), global memory only
//
//  All versions support a padded leading dimension (ld = n + pad) to break
//  the power-of-two row stride that causes L2 cache set conflicts.
//  pad = 0 keeps the unpadded layout.
//
//  Build (command line, tested with CUDA 13.5 + MSVC):
//      nvcc -O3 -arch=sm_89 -std=c++17 -o cholesky_cuda.exe cholesky_cuda.cu
//
//  Run:
//      cholesky_cuda.exe                 <-- 7 sizes, 5 reps, pad = 8
//      cholesky_cuda.exe 10              <-- 10 reps
//      cholesky_cuda.exe 10 4000         <-- only n = 4000
//      cholesky_cuda.exe 10 4000 0       <-- only n = 4000, no padding
//      cholesky_cuda.exe 5 0 8           <-- all sizes, pad = 8
//
//  The program prints one result table per version at the end:
//      V1 table, V2 table, and a speedup summary.
//
//  Matrix generation, SPD guarantee and RNG are shared with the sequential
//  program, so all versions factor exactly the same matrix for every n and
//  the speedup numbers are meaningful.
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>

#include <cuda_runtime.h>

using namespace std;

// =============================================================================
//  [1] Timer
// =============================================================================
static double now_sec()
{
    using namespace chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// =============================================================================
//  [2] Reproducible RNG (xorshift64*), identical to the sequential version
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
//  [3] Padded leading dimension
// =============================================================================
// pad = 0  : ld = n (unpadded)
// pad > 0  : ld = n + pad rounded up to a multiple of 8 doubles (64 bytes),
//            so consecutive rows start on different cache sets.
// =============================================================================
static int padded_ld(int n, int pad)
{
    if (pad <= 0) return n;

    int ld = n + pad;

    // align to 8 doubles (64 bytes) ...
    const int line = 8;
    if (ld % line != 0) ld += line - (ld % line);

    // ... but avoid 16 doubles (128 bytes): an ld that is a multiple of 16
    // makes every row start on the same 128-byte cache line boundary, which
    // re-introduces the set conflict we are trying to remove.
    if (ld % (2 * line) == 0) ld += line;

    return ld;
}

// =============================================================================
//  [4] Guaranteed positive-definite matrix (same as sequential)
// =============================================================================
static void make_positive_definite(int n, int ld, vector<double>& A)
{
    A.assign((size_t)n * (size_t)ld, 0.0);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            double v = rng_unit() * 2.0 - 1.0;
            A[(size_t)i * ld + j] = v;
            A[(size_t)j * ld + i] = v;
        }
    }

    for (int i = 0; i < n; i++) {
        double rowsum = 0.0;
        for (int j = 0; j < n; j++) {
            if (j != i) rowsum += fabs(A[(size_t)i * ld + j]);
        }
        A[(size_t)i * ld + i] = rowsum + 1.0;
    }
}

// =============================================================================
//  [5] Result of one experiment
// =============================================================================
struct Result {
    int    n;
    double best_ms;
    double avg_ms;
    bool   ok;
    double a_max;
    double current_err;
};

// =============================================================================
//  Correctness check: max |A - L*L^T| over the full lower triangle
// =============================================================================
static const double REL_TOL = 1e-9;

static double verify_factor(int n, int ld, const vector<double>& A, const vector<double>& L)
{
    double max_abs = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = 0.0;
            for (int k = 0; k <= j; k++) {
                s += L[(size_t)i * ld + k] * L[(size_t)j * ld + k];
            }
            double e = fabs(s - A[(size_t)i * ld + j]);
            if (!isfinite(e)) return INFINITY;
            if (e > max_abs) max_abs = e;
        }
    }
    return max_abs;
}

// =============================================================================
//  [6] CUDA error check
// =============================================================================
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            printf("CUDA error at %s:%d : %s\n", __FILE__, __LINE__,          \
                   cudaGetErrorString(err));                                  \
            return Result{0, 0, 0, false};                                    \
        }                                                                     \
    } while (0)

static const int BLOCK_B = 32;          // panel width for V2

// =============================================================================
//  V1 - NAIVE: one column at a time, three kernels per column
// =============================================================================

// (1) diagonal: exactly one thread
__global__ static void k_diag(double* L, int ld, int k)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        size_t idx = (size_t)k * ld + k;
        L[idx] = sqrt(L[idx]);
    }
}

// (2) scale the column below the diagonal: one thread per row i > k
__global__ static void k_scale(double* L, int n, int ld, int k)
{
    int i = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        L[(size_t)i * ld + k] /= L[(size_t)k * ld + k];
    }
}

// (3) rank-1 update of the trailing lower triangle: one thread per element
//     thread (j, i) handles j in (k, n), i in [j, n)
__global__ static void k_update(double* L, int n, int ld, int k)
{
    int j = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    int i = j     + blockIdx.y * blockDim.y + threadIdx.y;
    if (j < n && i < n) {
        L[(size_t)i * ld + j] -= L[(size_t)i * ld + k] * L[(size_t)j * ld + k];
    }
}

// Host launcher for V1
static void cholesky_v1_launch(int n, double* dL, int ld, int /*B unused*/)
{
    const int B1 = 256;
    dim3 b2(16, 16);

    for (int k = 0; k < n; k++) {
        k_diag<<<1, 1>>>(dL, ld, k);

        int rows = n - k - 1;
        if (rows > 0) {
            int g1 = (rows + B1 - 1) / B1;
            k_scale<<<g1, B1>>>(dL, n, ld, k);

            dim3 g2((rows + b2.x - 1) / b2.x,
                    (rows + b2.y - 1) / b2.y);
            k_update<<<g2, b2>>>(dL, n, ld, k);
        }
    }
}

// =============================================================================
//  V2 - BLOCKED: panels of B columns, potrf / trsm / syrk
// =============================================================================

// potrf: factor the kb x kb diagonal block.
// One thread per column; columns are processed in order with __syncthreads().
__global__ static void potrf_kernel(double* W, int ld, int k, int kb)
{
    int tid = threadIdx.x;          // 0 .. kb-1

    for (int j = 0; j < kb; j++) {

        if (tid == j) {
            double d = W[(size_t)(k + j) * ld + (k + j)];
            double piv = sqrt(d);
            W[(size_t)(k + j) * ld + (k + j)] = piv;

            // L[i][j] = W[i][j] / L[j][j], i > j
            for (int i = j + 1; i < kb; i++) {
                W[(size_t)(k + i) * ld + (k + j)] /= piv;
            }

            // rank-1 update inside the block
            for (int i = j + 1; i < kb; i++) {
                double lij = W[(size_t)(k + i) * ld + (k + j)];
                for (int m = j + 1; m <= i; m++) {
                    W[(size_t)(k + i) * ld + (k + m)] -=
                        lij * W[(size_t)(k + m) * ld + (k + j)];
                }
            }
        }
        __syncthreads();
    }
}

// trsm: solve the panel below the diagonal block.
// One thread per row; columns are processed in order inside each thread.
__global__ static void trsm_kernel(double* W, int n, int ld, int ke, int k, int kb)
{
    int i = ke + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j < kb; j++) {
        double s = W[(size_t)i * ld + (k + j)];
        for (int m = 0; m < j; m++) {
            s -= W[(size_t)i * ld + (k + m)] * W[(size_t)(k + j) * ld + (k + m)];
        }
        W[(size_t)i * ld + (k + j)] = s / W[(size_t)(k + j) * ld + (k + j)];
    }
}

// syrk: A22 -= L21 * L21^T, global memory only.
// One thread per element of the lower triangle.
__global__ static void syrk_kernel(double* W, int n, int ld, int ke, int k, int kb)
{
    int j = ke + blockIdx.x * blockDim.x + threadIdx.x;
    int i = j  + blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= n || i >= n) return;

    double s = 0.0;
    for (int t = 0; t < kb; t++) {
        s += W[(size_t)i * ld + (k + t)] * W[(size_t)j * ld + (k + t)];
    }
    W[(size_t)i * ld + j] -= s;
}

// Host launcher for V2
static void cholesky_v2_launch(int n, double* dL, int ld, int B)
{
    for (int k = 0; k < n; k += B) {
        int kb = min(B, n - k);
        int ke = k + kb;

        // (1) factor the diagonal block: one block, kb threads
        potrf_kernel<<<1, kb>>>(dL, ld, k, kb);

        // (2) triangular solve: one thread per row below the block
        int rows = n - ke;
        if (rows > 0) {
            int g = (rows + 255) / 256;
            trsm_kernel<<<g, 256>>>(dL, n, ld, ke, k, kb);

            // (3) rank-kb update of the trailing submatrix
            int W = n - ke;
            dim3 b2(16, 16);
            dim3 g2((W + b2.x - 1) / b2.x,
                    (W + b2.y - 1) / b2.y);
            syrk_kernel<<<g2, b2>>>(dL, n, ld, ke, k, kb);
        }
    }
}

// =============================================================================
//  [7] Run one matrix size with one launcher
// =============================================================================
typedef void (*Launcher)(int, double*, int, int);

static Result run_version(int n, int ld, const vector<double>& A, int reps,
                          int B, Launcher launch)
{
    Result r{};
    r.n  = n;
    r.ok = true;

    for (size_t i = 0; i < A.size(); i++) {
        double v = fabs(A[i]);
        if (v > r.a_max) r.a_max = v;
    }

    double* dA = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, (size_t)n * ld * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), (size_t)n * ld * sizeof(double),
                          cudaMemcpyHostToDevice));

    // warm-up
    CUDA_CHECK(cudaMemcpy(dA, A.data(), (size_t)n * ld * sizeof(double),
                          cudaMemcpyHostToDevice));
    launch(n, dA, ld, B);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        printf("warm-up failed: %s\n", cudaGetErrorString(e));
        cudaFree(dA);
        r.ok = false;
        return r;
    }

    double t_best = 0.0, t_sum = 0.0;

    for (int rep = 0; rep < reps; rep++) {
        CUDA_CHECK(cudaMemcpy(dA, A.data(), (size_t)n * ld * sizeof(double),
                              cudaMemcpyHostToDevice));

        double t0 = now_sec();
        launch(n, dA, ld, B);
        cudaError_t es = cudaDeviceSynchronize();
        double dt = now_sec() - t0;

        if (es != cudaSuccess) {
            printf("run failed: %s\n", cudaGetErrorString(es));
            cudaFree(dA);
            r.ok = false;
            return r;
        }

        t_sum += dt;
        if (rep == 0 || dt < t_best) t_best = dt;
    }

    vector<double> L((size_t)n * ld, 0.0);
    CUDA_CHECK(cudaMemcpy(L.data(), dA, (size_t)n * ld * sizeof(double),
                          cudaMemcpyDeviceToHost));
    cudaFree(dA);
    r.current_err = verify_factor(n, ld, A, L);

    r.best_ms = t_best * 1000.0;
    r.avg_ms  = (t_sum / (double)reps) * 1000.0;
    return r;
}

// =============================================================================
//  [8] Print one result table
// =============================================================================
static void print_table(const char* title, const vector<Result>& r, int base_n)
{
    const char* sep =
        "+----------------------+--------------+---------------+---------------+----------------+-----------------+----------+";

    printf("\n%s\n", title);
    printf("%s\n", sep);
    printf("| %-20s | %-12s | %-13s | %-13s | %-14s | %-15s | %-8s |\n",
           "Reason for Selection", "Matrix Size", "Best T (ms)", "Average T (ms)",
           "Current Error", "Max Acceptable", "Status");
    printf("%s\n", sep);

    for (size_t i = 0; i < r.size(); i++) {
        char sizebuf[32], reason[64];
        snprintf(sizebuf, sizeof(sizebuf), "%d x %d", r[i].n, r[i].n);

        double ratio = (double)r[i].n / (double)base_n;
        if (i == 0) snprintf(reason, sizeof(reason), "Baseline");
        else        snprintf(reason, sizeof(reason), "%gx scale up", ratio);

        if (!r[i].ok) {
            printf("| %-20s | %-12s | %13s | %13s | %14s | %15s | %-8s |\n",
                   reason, sizebuf, "FAILED", "FAILED", "-", "-", "FAILED");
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
//  [9] Speedup summary: V2 vs V1
// =============================================================================
static void print_speedup(const vector<Result>& r1,
                          const vector<Result>& r2)
{
    const char* sep =
        "+--------------+---------------+---------------+----------------+";

    printf("\nSpeedup summary (best times, relative to V1)\n");
    printf("%s\n", sep);
    printf("| %-12s | %-13s | %-13s | %-14s |\n",
           "Matrix Size", "V1 (ms)", "V2 (ms)", "V2/V1 speedup");
    printf("%s\n", sep);

    for (size_t i = 0; i < r1.size(); i++) {
        char sizebuf[32];
        snprintf(sizebuf, sizeof(sizebuf), "%d x %d", r1[i].n, r1[i].n);

        if (!r1[i].ok || !r2[i].ok) {
            printf("| %-12s | %13s | %13s | %14s |\n",
                   sizebuf, "FAILED", "FAILED", "-");
            continue;
        }

        double s21 = r1[i].best_ms / r2[i].best_ms;

        printf("| %-12s | %13.3f | %13.3f | %14.2f |\n",
               sizebuf, r1[i].best_ms, r2[i].best_ms, s21);
    }

    printf("%s\n", sep);
}

// =============================================================================
//  main
// =============================================================================
int main(int argc, char** argv)
{
    vector<int> sizes = { 1000, 1500, 2000, 2500, 3000, 3500, 4000 };

    int reps = 5;
    int pad  = 8;

    if (argc > 1) reps = atoi(argv[1]);
    if (argc > 2) {
        int only = atoi(argv[2]);
        if (only > 0) {
            sizes.clear();
            sizes.push_back(only);
        }
    }
    if (argc > 3) pad = atoi(argv[3]);

    if (reps < 1) {
        printf("usage: %s [repetitions] [single n or 0] [pad]\n", argv[0]);
        return 1;
    }

    const int nSizes = (int)sizes.size();

    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        printf("CUDA device: %s (cc %d.%d, %d SMs)\n",
               prop.name, prop.major, prop.minor,
               prop.multiProcessorCount);
        cudaSetDevice(dev);
    } else {
        printf("WARNING: no CUDA device found.\n");
    }

    printf("CUDA Cholesky: V1 naive / V2 blocked\n");
    printf("Matrix sizes: %d   Repetitions per size: %d   Panel B: %d   Pad: %d\n\n",
           nSizes, reps, BLOCK_B, pad);

    vector<Result> r1(nSizes), r2(nSizes);

    for (int s = 0; s < nSizes; s++) {
        int n  = sizes[s];
        int ld = padded_ld(n, pad);

        vector<double> A;
        make_positive_definite(n, ld, A);

        printf("[%d/%d] n = %-5d ld = %-5d\n", s + 1, nSizes, n, ld);

        printf("        V1 naive   ... "); fflush(stdout);
        r1[s] = run_version(n, ld, A, reps, BLOCK_B, cholesky_v1_launch);
        if (r1[s].ok)
            printf("best %9.3f ms   err %.3e\n", r1[s].best_ms, r1[s].current_err);
        else
            printf("FAILED\n");

        printf("        V2 blocked ... "); fflush(stdout);
        r2[s] = run_version(n, ld, A, reps, BLOCK_B, cholesky_v2_launch);
        if (r2[s].ok)
            printf("best %9.3f ms   err %.3e\n", r2[s].best_ms, r2[s].current_err);
        else
            printf("FAILED\n");
    }

    print_table("V1 - Naive (one column at a time)", r1, sizes[0]);
    print_table("V2 - Blocked (panels, global memory)", r2, sizes[0]);
    print_speedup(r1, r2);

    printf("\nVerification: full lower triangle, max|A - L*L^T| compared with\n");
    printf("              REL_TOL * max|A|   (REL_TOL = %.0e).\n", REL_TOL);

    return 0;
}
