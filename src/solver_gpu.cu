// solver_gpu.cu -- CUDA back-end. The physics is the SAME update_cell() used by the CPU solver
// (swe_core.h); here one GPU thread updates one cell.
#include "solver.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)
#define BX 32
#define BY 8   // 256 threads per block (k_maxspeed relies on this)
struct Inflow { int i0, i1, j0, j1; real rate; };
// ---------------------------------------------------------------- kernels
__global__ void k_update(const real *__restrict__ h, const real *__restrict__ hu, const real *__restrict__ hv,
                         const real *__restrict__ z, const real *__restrict__ rain,
                         real *__restrict__ h2, real *__restrict__ hu2, real *__restrict__ hv2,
                         float *hmax, float *arr, int nx, int nyl, real dt, real dx, real man, float tnew, Inflow in)
{
    int i = blockIdx.x * BX + threadIdx.x + 1;   // interior columns 1..nx
    int j = blockIdx.y * BY + threadIdx.y + 1;   // interior rows 1..nyl
    if (i > nx || j > nyl) return;
    const long W = nx + 2, k = (long)j * W + i;
    real S = rain[(long)(j - 1) * nx + (i - 1)];
    if (i - 1 >= in.i0 && i - 1 < in.i1 && j - 1 >= in.j0 && j - 1 < in.j1) S += in.rate;
    real a, b, c;
    update_cell(h, hu, hv, z, k, W, dt / dx, dt, S, man, a, b, c);
    h2[k] = a; hu2[k] = b; hv2[k] = c;
    if (a > hmax[k]) hmax[k] = (float)a;
    if (arr[k] < 0.f && a >= ARRIVAL_DEPTH) arr[k] = tnew;
}
// block-wise max reduction of the CFL wave speed; positive floats order like unsigned ints
__global__ void k_maxspeed(const real *h, const real *hu, const real *hv, int nx, int nyl, unsigned int *out)
{
    __shared__ float sm[BX * BY];
    int tid = threadIdx.y * BX + threadIdx.x;
    int i = blockIdx.x * BX + threadIdx.x + 1, j = blockIdx.y * BY + threadIdx.y + 1;
    float s = 0.f;
    if (i <= nx && j <= nyl) { long k = (long)j * (nx + 2) + i; s = (float)cell_speed(h[k], hu[k], hv[k]); }
    sm[tid] = s; __syncthreads();
    for (int o = (BX * BY) / 2; o > 0; o >>= 1) { if (tid < o) sm[tid] = fmaxf(sm[tid], sm[tid + o]); __syncthreads(); }
    if (tid == 0) atomicMax(out, __float_as_uint(sm[0]));
}
// ghost cells: wall (mirror) or dry ghost (keep = 0)
__global__ void k_bc(real *h, real *hu, real *hv, int nx, int nyl, int top, int bot, real fl, real keep)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    const long W = nx + 2;
    if (t >= 1 && t <= nyl) {                      // left / right columns
        long a = (long)t * W, b = a + nx + 1;
        h[a] = keep * h[a + 1]; hu[a] = keep * fl * hu[a + 1]; hv[a] = keep * hv[a + 1];
        h[b] = keep * h[b - 1]; hu[b] = keep * fl * hu[b - 1]; hv[b] = keep * hv[b - 1];
    }
    if (t < nx + 2) {                              // top / bottom rows
        if (top) { h[t] = keep * h[W + t]; hu[t] = keep * hu[W + t]; hv[t] = keep * fl * hv[W + t]; }
        if (bot) {
            long d = (long)(nyl + 1) * W + t, s = (long)nyl * W + t;
            h[d] = keep * h[s]; hu[d] = keep * hu[s]; hv[d] = keep * fl * hv[s];
        }
    }
}
// ---------------------------------------------------------------- solver class
class GpuSolver : public Solver {
    int nx = 0, nyl = 0, rank; long W = 0, N = 0; real dx = 1, man = 0.03; bool wall = false;
    real *z = 0, *h = 0, *hu = 0, *hv = 0, *h2 = 0, *hu2 = 0, *hv2 = 0, *rain = 0;
    float *hmax = 0, *arr = 0; unsigned int *dmax = 0;
    dim3 blk, grd;
public:
    explicit GpuSolver(int r) : rank(r) {}
    ~GpuSolver() {
        cudaFree(z); cudaFree(h); cudaFree(hu); cudaFree(hv); cudaFree(h2); cudaFree(hu2); cudaFree(hv2);
        cudaFree(rain); cudaFree(hmax); cudaFree(arr); cudaFree(dmax);
    }
    const char *name() override { return "GPU (CUDA)"; }
    void init(int nx_, int nyl_, real dx_, real manning, bool wall_, const real *z_ext) override {
        int ndev = 0; CK(cudaGetDeviceCount(&ndev));
        if (ndev == 0) { fprintf(stderr, "no CUDA device found\n"); exit(1); }
        CK(cudaSetDevice(rank % ndev));
        cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, rank % ndev));
        if (rank == 0) printf("GPU: %s (compute %d.%d, %.1f GB, %d SMs)\n", p.name, p.major, p.minor, p.totalGlobalMem / 1e9, p.multiProcessorCount);
        nx = nx_; nyl = nyl_; dx = dx_; man = manning; wall = wall_;
        W = nx + 2; N = W * (long)(nyl + 2);
        size_t B = N * sizeof(real);
        CK(cudaMalloc(&z, B)); CK(cudaMalloc(&h, B)); CK(cudaMalloc(&hu, B)); CK(cudaMalloc(&hv, B));
        CK(cudaMalloc(&h2, B)); CK(cudaMalloc(&hu2, B)); CK(cudaMalloc(&hv2, B));
        CK(cudaMalloc(&rain, (size_t)nx * nyl * sizeof(real)));
        CK(cudaMalloc(&hmax, N * sizeof(float))); CK(cudaMalloc(&arr, N * sizeof(float)));
        CK(cudaMalloc(&dmax, sizeof(unsigned int)));
        CK(cudaMemcpy(z, z_ext, B, cudaMemcpyHostToDevice));
        CK(cudaMemset(h, 0, B)); CK(cudaMemset(hu, 0, B)); CK(cudaMemset(hv, 0, B));
        CK(cudaMemset(h2, 0, B)); CK(cudaMemset(hu2, 0, B)); CK(cudaMemset(hv2, 0, B));
        CK(cudaMemset(rain, 0, (size_t)nx * nyl * sizeof(real)));
        CK(cudaMemset(hmax, 0, N * sizeof(float)));
        std::vector<float> m1(N, -1.f); CK(cudaMemcpy(arr, m1.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        blk = dim3(BX, BY); grd = dim3((nx + BX - 1) / BX, (nyl + BY - 1) / BY);
    }
    // copy a nx x nyl interior block host<->device (device rows are W elements apart)
    template <class T> void to_dev(T *d, const T *hst) {
        CK(cudaMemcpy2D(d + W + 1, W * sizeof(T), hst, nx * sizeof(T), nx * sizeof(T), nyl, cudaMemcpyHostToDevice));
    }
    template <class T> void from_dev(T *hst, const T *d) {
        CK(cudaMemcpy2D(hst, nx * sizeof(T), d + W + 1, W * sizeof(T), nx * sizeof(T), nyl, cudaMemcpyDeviceToHost));
    }
    void set_state(const real *a, const real *b, const real *c) override { to_dev(h, a); to_dev(hu, b); to_dev(hv, c); }
    void set_rain(const real *r) override {
        CK(cudaMemcpy(rain, r, (size_t)nx * nyl * sizeof(real), cudaMemcpyHostToDevice));
    }
    real max_speed() override {
        CK(cudaMemset(dmax, 0, sizeof(unsigned int)));
        k_maxspeed<<<grd, blk>>>(h, hu, hv, nx, nyl, dmax);
        CK(cudaGetLastError());
        unsigned int u; CK(cudaMemcpy(&u, dmax, sizeof(u), cudaMemcpyDeviceToHost));   // also synchronises
        float f; memcpy(&f, &u, sizeof f); return (real)f;
    }
    void get_rows(real *top, real *bot) override {
        size_t B = nx * sizeof(real); long a = W + 1, b = (long)nyl * W + 1;
        CK(cudaMemcpy(top, h + a, B, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(top + nx, hu + a, B, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(top + 2 * nx, hv + a, B, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(bot, h + b, B, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bot + nx, hu + b, B, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(bot + 2 * nx, hv + b, B, cudaMemcpyDeviceToHost));
    }
    void set_rows(const real *top, const real *bot, bool has_top, bool has_bot) override {
        size_t B = nx * sizeof(real); long a = 1, b = (long)(nyl + 1) * W + 1;
        if (has_top) { CK(cudaMemcpy(h + a, top, B, cudaMemcpyHostToDevice)); CK(cudaMemcpy(hu + a, top + nx, B, cudaMemcpyHostToDevice)); CK(cudaMemcpy(hv + a, top + 2 * nx, B, cudaMemcpyHostToDevice)); }
        if (has_bot) { CK(cudaMemcpy(h + b, bot, B, cudaMemcpyHostToDevice)); CK(cudaMemcpy(hu + b, bot + nx, B, cudaMemcpyHostToDevice)); CK(cudaMemcpy(hv + b, bot + 2 * nx, B, cudaMemcpyHostToDevice)); }
    }
    void apply_bc(bool top, bool bot) override {
        int n = std::max(nx + 2, nyl + 2);
        k_bc<<<(n + 255) / 256, 256>>>(h, hu, hv, nx, nyl, top, bot, wall ? (real)-1 : (real)1, wall ? (real)1 : (real)0);
        CK(cudaGetLastError());
    }
    void step(real dt, double t, real inflow, int i0, int i1, int j0, int j1) override {
        Inflow in = {i0, i1, j0, j1, inflow};
        k_update<<<grd, blk>>>(h, hu, hv, z, rain, h2, hu2, hv2, hmax, arr, nx, nyl, dt, dx, man, (float)(t + dt), in);
        CK(cudaGetLastError());
        std::swap(h, h2); std::swap(hu, hu2); std::swap(hv, hv2);
    }
    void sync() override { CK(cudaDeviceSynchronize()); }
    void get_state(real *a, real *b, real *c) override { from_dev(a, h); from_dev(b, hu); from_dev(c, hv); }
    void get_maps(float *m, float *a) override { from_dev(m, hmax); from_dev(a, arr); }
};
Solver *make_gpu_solver(int rank) { return new GpuSolver(rank); }
