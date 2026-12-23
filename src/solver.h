// solver.h -- common interface of the two compute back-ends (CPU/OpenMP and GPU/CUDA).
// All arrays have (nx+2) x (nyl+2) cells: the interior plus one ghost layer.
// Index of cell (i,j) = j*(nx+2)+i, interior i=1..nx, j=1..nyl.
#pragma once
#include "swe_core.h"
#define ARRIVAL_DEPTH ((real)0.10)   // "flood has arrived" when depth >= 10 cm
struct Solver {
    virtual ~Solver() {}
    virtual const char* name() = 0;
    // z_ext: bed elevation incl. ghost cells, size (nx+2)*(nyl+2)
    virtual void init(int nx, int nyl, real dx, real manning, bool wall, const real *z_ext) = 0;
    // initial interior state, arrays of nx*nyl (row-major)
    virtual void set_state(const real *h, const real *hu, const real *hv) = 0;
    // rain rate [m/s] for every interior cell, nx*nyl
    virtual void set_rain(const real *rain) = 0;
    // max over interior cells of (max(|u|,|v|)+sqrt(g h)) -> CFL time step
    virtual real max_speed() = 0;
    // pack first / last interior row as [h | hu | hv] (3*nx values each)
    virtual void get_rows(real *top, real *bot) = 0;
    // unpack neighbour rows into the ghost rows (only where a neighbour exists)
    virtual void set_rows(const real *top, const real *bot, bool has_top, bool has_bot) = 0;
    // fill ghost cells on the physical domain boundary (left/right always)
    virtual void apply_bc(bool phys_top, bool phys_bot) = 0;
    // advance one explicit time step. Inflow region: local interior cells
    // [i0,i1) x [j0,j1) (0-based), receiving `inflow` metres of depth per second.
    virtual void step(real dt, double t, real inflow, int i0, int i1, int j0, int j1) = 0;
    virtual void sync() = 0;
    virtual void get_state(real *h, real *hu, real *hv) = 0;      // interior, nx*nyl
    virtual void get_maps(float *hmax, float *arrival) = 0;       // interior, nx*nyl (arrival in s, -1 = dry)
};
Solver *make_cpu_solver();
#ifdef USE_CUDA
Solver *make_gpu_solver(int rank);
#endif
