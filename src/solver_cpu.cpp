// solver_cpu.cpp -- OpenMP back-end. Uses exactly the same update_cell() as the GPU.
#include "solver.h"
#include <vector>
#include <algorithm>
#include <cstring>
#include <omp.h>
class CpuSolver : public Solver {
    int nx = 0, nyl = 0; long W = 0, N = 0; real dx = 1, man = 0.03; bool wall = false;
    std::vector<real> z, h, hu, hv, h2, hu2, hv2, rain;
    std::vector<float> hmax, arr;
public:
    const char *name() override { return "CPU (OpenMP)"; }
    void init(int nx_, int nyl_, real dx_, real manning, bool wall_, const real *z_ext) override {
        nx = nx_; nyl = nyl_; dx = dx_; man = manning; wall = wall_;
        W = nx + 2; N = W * (long)(nyl + 2);
        z.assign(z_ext, z_ext + N);
        h.assign(N, 0); hu.assign(N, 0); hv.assign(N, 0);
        h2.assign(N, 0); hu2.assign(N, 0); hv2.assign(N, 0);
        rain.assign((size_t)nx * nyl, 0);
        hmax.assign(N, 0.f); arr.assign(N, -1.f);
    }
    void set_state(const real *a, const real *b, const real *c) override {
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < nyl; ++j)
            for (int i = 0; i < nx; ++i) {
                long k = (long)(j + 1) * W + (i + 1), s = (long)j * nx + i;
                h[k] = a[s]; hu[k] = b[s]; hv[k] = c[s];
            }
    }
    void set_rain(const real *r) override { std::memcpy(rain.data(), r, sizeof(real) * (size_t)nx * nyl); }
    real max_speed() override {
        real m = 0;
        #pragma omp parallel for reduction(max : m) schedule(static)
        for (int j = 1; j <= nyl; ++j)
            for (int i = 1; i <= nx; ++i) {
                long k = (long)j * W + i;
                m = fmx(m, cell_speed(h[k], hu[k], hv[k]));
            }
        return m;
    }
    void get_rows(real *top, real *bot) override {
        for (int i = 0; i < nx; ++i) {
            long a = W + 1 + i, b = (long)nyl * W + 1 + i;
            top[i] = h[a]; top[nx + i] = hu[a]; top[2 * nx + i] = hv[a];
            bot[i] = h[b]; bot[nx + i] = hu[b]; bot[2 * nx + i] = hv[b];
        }
    }
    void set_rows(const real *top, const real *bot, bool has_top, bool has_bot) override {
        for (int i = 0; i < nx; ++i) {
            long a = 1 + i, b = (long)(nyl + 1) * W + 1 + i;
            if (has_top) { h[a] = top[i]; hu[a] = top[nx + i]; hv[a] = top[2 * nx + i]; }
            if (has_bot) { h[b] = bot[i]; hu[b] = bot[nx + i]; hv[b] = bot[2 * nx + i]; }
        }
    }
    // Ghost cells on the physical boundary.
    //  wall    : mirror state, flip the normal momentum (closed domain, used for tests)
    //  outflow : "dry" ghost cell (h = 0). Water can leave but never enter, and
    //            nothing piles up artificially at the exit.
    void apply_bc(bool top, bool bot) override {
        const real fl = wall ? (real)-1 : (real)1, keep = wall ? (real)1 : (real)0; // keep=0 -> dry ghost
        #pragma omp parallel for schedule(static)
        for (int j = 1; j <= nyl; ++j) {
            long a = (long)j * W, b = a + nx + 1;
            h[a] = keep * h[a + 1]; hu[a] = keep * fl * hu[a + 1]; hv[a] = keep * hv[a + 1];
            h[b] = keep * h[b - 1]; hu[b] = keep * fl * hu[b - 1]; hv[b] = keep * hv[b - 1];
        }
        for (int i = 0; i < W; ++i) {
            if (top) { h[i] = keep * h[W + i]; hu[i] = keep * hu[W + i]; hv[i] = keep * fl * hv[W + i]; }
            if (bot) {
                long d = (long)(nyl + 1) * W + i, s = (long)nyl * W + i;
                h[d] = keep * h[s]; hu[d] = keep * hu[s]; hv[d] = keep * fl * hv[s];
            }
        }
    }
    void step(real dt, double t, real inflow, int i0, int i1, int j0, int j1) override {
        const real dt_dx = dt / dx;
        const float tnew = (float)(t + dt);
        #pragma omp parallel for schedule(static)
        for (int j = 1; j <= nyl; ++j)
            for (int i = 1; i <= nx; ++i) {
                long k = (long)j * W + i;
                real S = rain[(long)(j - 1) * nx + (i - 1)];
                if (i - 1 >= i0 && i - 1 < i1 && j - 1 >= j0 && j - 1 < j1) S += inflow;
                real a, b, c;
                update_cell(h.data(), hu.data(), hv.data(), z.data(), k, W, dt_dx, dt, S, man, a, b, c);
                h2[k] = a; hu2[k] = b; hv2[k] = c;
                if (a > hmax[k]) hmax[k] = (float)a;
                if (arr[k] < 0.f && a >= ARRIVAL_DEPTH) arr[k] = tnew;
            }
        h.swap(h2); hu.swap(hu2); hv.swap(hv2);
    }
    void sync() override {}
    void get_state(real *a, real *b, real *c) override {
        for (int j = 0; j < nyl; ++j)
            for (int i = 0; i < nx; ++i) {
                long k = (long)(j + 1) * W + (i + 1), s = (long)j * nx + i;
                a[s] = h[k]; b[s] = hu[k]; c[s] = hv[k];
            }
    }
    void get_maps(float *m, float *a) override {
        for (int j = 0; j < nyl; ++j)
            for (int i = 0; i < nx; ++i) {
                long k = (long)(j + 1) * W + (i + 1), s = (long)j * nx + i;
                m[s] = hmax[k]; a[s] = arr[k];
            }
    }
};
Solver *make_cpu_solver() { return new CpuSolver(); }
