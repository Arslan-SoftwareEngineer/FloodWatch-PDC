// main.cpp -- FloodWatch driver: MPI domain decomposition + time loop + I/O.
//   MPI    : 1-D strip decomposition (rows), halo exchange, global dt (Allreduce MAX of wave speed),
//            Gatherv of results, Allreduce for village risk.
//   OpenMP : rainfall interpolation, risk evaluation, diagnostics (+ CPU solver).
//   CUDA   : the stencil kernel (solver_gpu.cu).
#include <mpi.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include "solver.h"
#include "util.h"
#define MPI_REAL_T (sizeof(real) == 4 ? MPI_FLOAT : MPI_DOUBLE)
static const char *risk_label(double d) {
    if (d < 0) return "OUTSIDE";
    if (d < 0.10) return "NONE";
    if (d < 0.50) return "LOW";
    if (d < 1.50) return "MEDIUM";
    return "HIGH";
}
int main(int argc, char **argv)
{
    int prov; MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &prov);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, P; MPI_Comm_rank(comm, &rank); MPI_Comm_size(comm, &P);
    auto die = [&](const std::string &m) { if (rank == 0) fprintf(stderr, "ERROR: %s\n", m.c_str()); MPI_Abort(comm, 1); };
    if (argc < 2) die("usage: floodwatch <config.cfg> [key=value ...]");
    Config cfg;
    if (!cfg.load(argv[1])) die(std::string("cannot read config ") + argv[1]);
    for (int a = 2; a < argc; ++a) {                       // command-line overrides: key=value
        std::string s = argv[a]; size_t e = s.find('=');
        if (e != std::string::npos) cfg.set(s.substr(0, e), s.substr(e + 1));
    }
    // ------------------------------------------------------------ parameters
    const std::string demPath = cfg.str("dem"), outDir = cfg.str("out", "results/run");
    const double sim_hours = cfg.num("sim_hours", 6), cfl = cfg.num("cfl", 0.40), dt_max = cfg.num("dt_max", 5.0);
    const double manning = cfg.num("manning", 0.035), idw_p = cfg.num("idw_power", 2.0), budget = cfg.num("budget_s", 300);
    const double rain_int = cfg.num("rain_interval_min", 60) * 60.0, snap_int = cfg.num("snap_minutes", 60) * 60.0;
    const bool wall = cfg.str("bc", "outflow") == "wall";
#ifdef USE_CUDA
    const bool want_gpu = cfg.integer("use_gpu", 1) != 0;
#else
    const bool want_gpu = cfg.integer("use_gpu", 0) != 0;
#endif
    // ------------------------------------------------------------ decomposition (strips of rows)
    GridHeader gh;
    if (!read_grid_header(demPath, gh)) die("cannot read DEM " + demPath);
    const int nx = gh.nx, ny = gh.ny; const double dx = gh.dx;
    if (ny < P) die("more MPI ranks than grid rows");
    std::vector<int> rows(P), row0(P);
    for (int r = 0, base = ny / P, rem = ny % P; r < P; ++r) { rows[r] = base + (r < rem); row0[r] = r * base + std::min(r, rem); }
    const int nyl = rows[rank], j0 = row0[rank];
    const int up = rank > 0 ? rank - 1 : MPI_PROC_NULL, down = rank < P - 1 ? rank + 1 : MPI_PROC_NULL;
    const long W = nx + 2;
    if (rank == 0) {
        char cmd[600]; snprintf(cmd, sizeof cmd, "mkdir -p '%s'", outDir.c_str()); if (system(cmd)) {}
        printf("=== FloodWatch === grid %d x %d (dx=%.1f m) ranks=%d OpenMP threads/rank=%d\n",
               nx, ny, dx, P, omp_get_max_threads());
    }
    MPI_Barrier(comm);
    // ------------------------------------------------------------ terrain (each rank reads only its rows)
    std::vector<float> dem((size_t)nx * nyl);
    if (!read_grid_rows(demPath, gh, j0, nyl, dem.data())) die("DEM read failed");
    float zmin_l = 1e30f, zmin;
    for (float v : dem) zmin_l = std::min(zmin_l, v);
    MPI_Allreduce(&zmin_l, &zmin, 1, MPI_FLOAT, MPI_MIN, comm);     // elevations relative to the lowest point
    std::vector<real> z((size_t)W * (nyl + 2), 0);
    for (int j = 0; j < nyl; ++j)
        for (int i = 0; i < nx; ++i) z[(size_t)(j + 1) * W + i + 1] = (real)(dem[(size_t)j * nx + i] - zmin);
    MPI_Sendrecv(&z[W + 1], nx, MPI_REAL_T, up, 20, &z[(size_t)(nyl + 1) * W + 1], nx, MPI_REAL_T, down, 20, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&z[(size_t)nyl * W + 1], nx, MPI_REAL_T, down, 21, &z[1], nx, MPI_REAL_T, up, 21, comm, MPI_STATUS_IGNORE);
    for (int j = 0; j < nyl + 2; ++j) { z[j * W] = z[j * W + 1]; z[j * W + nx + 1] = z[j * W + nx]; }
    if (up == MPI_PROC_NULL)   for (int i = 0; i < W; ++i) z[i] = z[W + i];
    if (down == MPI_PROC_NULL) for (int i = 0; i < W; ++i) z[(size_t)(nyl + 1) * W + i] = z[(size_t)nyl * W + i];
    // ------------------------------------------------------------ initial condition
    std::vector<real> h((size_t)nx * nyl, 0), hu((size_t)nx * nyl, 0), hv((size_t)nx * nyl, 0);
    const std::string init = cfg.str("init", "dry");
    if (init == "lake") {
        real lvl = (real)cfg.num("init_level", 0);
        for (int j = 0; j < nyl; ++j) for (int i = 0; i < nx; ++i)
            h[(size_t)j * nx + i] = fmx((real)0, lvl - z[(size_t)(j + 1) * W + i + 1]);
    } else if (init == "dambreak") {
        real hl = (real)cfg.num("dam_hl", 2.0), hr = (real)cfg.num("dam_hr", 0.5);
        for (int j = 0; j < nyl; ++j) for (int i = 0; i < nx; ++i) h[(size_t)j * nx + i] = (i < nx / 2) ? hl : hr;
    }
    // ------------------------------------------------------------ solver back-end
    Solver *S = nullptr;
#ifdef USE_CUDA
    if (want_gpu) S = make_gpu_solver(rank);
#endif
    if (!S) { if (want_gpu && rank == 0) fprintf(stderr, "note: no CUDA in this build -> using CPU\n"); S = make_cpu_solver(); }
    S->init(nx, nyl, (real)dx, (real)manning, wall, z.data());
    S->set_state(h.data(), hu.data(), hv.data());
    if (rank == 0) printf("backend: %s | precision: %s | BC: %s | init: %s\n", S->name(), sizeof(real) == 4 ? "float32" : "float64", wall ? "wall" : "outflow", init.c_str());
    // ------------------------------------------------------------ forcing data
    std::vector<Station> stations; Series hydro; std::vector<Village> villages;
    bool have_rain  = cfg.str("rain") != "" && read_stations(cfg.str("rain"), stations);
    bool have_hydro = cfg.str("hydrograph") != "" && read_series(cfg.str("hydrograph"), hydro);
    if (cfg.str("rain") != "" && !have_rain) die("cannot read rain file");
    if (cfg.str("hydrograph") != "" && !have_hydro) die("cannot read hydrograph file");
    const int gi0 = cfg.integer("inflow_i0", 0), gi1 = cfg.integer("inflow_i1", 0);
    const int gj0 = cfg.integer("inflow_j0", 0), gj1 = cfg.integer("inflow_j1", 0);
    const long n_in = (long)std::max(0, gi1 - gi0) * std::max(0, gj1 - gj0);
    int lj0 = std::max(gj0 - j0, 0), lj1 = std::min(gj1 - j0, nyl);
    if (lj1 <= lj0) lj0 = lj1 = 0;
    if (rank == 0) printf("rain stations: %zu | hydrograph points: %zu | inflow cells: %ld\n", stations.size(), hydro.t.size(), n_in);
    // ------------------------------------------------------------ helpers: halo exchange, snapshots
    std::vector<real> sT(3 * nx), sB(3 * nx), rT(3 * nx), rB(3 * nx);
    auto exchange = [&]() {
        S->get_rows(sT.data(), sB.data());
        MPI_Sendrecv(sT.data(), 3 * nx, MPI_REAL_T, up,   10, rB.data(), 3 * nx, MPI_REAL_T, down, 10, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(sB.data(), 3 * nx, MPI_REAL_T, down, 11, rT.data(), 3 * nx, MPI_REAL_T, up,   11, comm, MPI_STATUS_IGNORE);
        S->set_rows(rT.data(), rB.data(), up != MPI_PROC_NULL, down != MPI_PROC_NULL);
    };
    std::vector<int> cnt(P), dsp(P);
    for (int r = 0; r < P; ++r) { cnt[r] = rows[r] * nx; dsp[r] = row0[r] * nx; }
    std::vector<float> full;                                  // only allocated on rank 0
    if (rank == 0) full.resize((size_t)nx * ny);
    auto gather_write = [&](const float *local, const std::string &file) {
        MPI_Gatherv(local, nx * nyl, MPI_FLOAT, full.data(), cnt.data(), dsp.data(), MPI_FLOAT, 0, comm);
        if (rank == 0 && !write_grid(outDir + "/" + file, nx, ny, (float)dx, full.data())) fprintf(stderr, "cannot write %s\n", file.c_str());
    };
    double vol_src = 0, rain_m3s = 0, t_dt = 0, t_halo = 0, t_step = 0, t_io = 0;
    const double wall0 = MPI_Wtime();
    long steps = 0; double t = 0, last_snap = -1;
    auto snapshot = [&](int id, double tt) {
        double tm = MPI_Wtime();
        S->get_state(h.data(), hu.data(), hv.data());
        double vol = 0, dmax = 0, umax = 0;
        #pragma omp parallel for reduction(+ : vol) reduction(max : dmax, umax) schedule(static)
        for (long k = 0; k < (long)nx * nyl; ++k) {
            vol += h[k]; dmax = std::max(dmax, (double)h[k]);
            if (h[k] > 0.05) umax = std::max(umax, (double)sqrt((double)hu[k] * hu[k] + (double)hv[k] * hv[k]) / h[k]);
        }
        vol *= dx * dx;
        double g_vol, g_dmax, g_umax;
        MPI_Allreduce(&vol, &g_vol, 1, MPI_DOUBLE, MPI_SUM, comm);
        MPI_Allreduce(&dmax, &g_dmax, 1, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(&umax, &g_umax, 1, MPI_DOUBLE, MPI_MAX, comm);
        std::vector<float> hf((size_t)nx * nyl);
        for (size_t k = 0; k < hf.size(); ++k) hf[k] = (float)h[k];
        char fn[64]; snprintf(fn, sizeof fn, "depth_%03d.bin", id);
        gather_write(hf.data(), fn);
        if (rank == 0)
            printf("[t=%6.2f h | step %7ld] max depth %6.3f m | max speed %5.2f m/s | water %.4e m3 | sources %.4e m3 | wall %.1f s\n",
                   tt / 3600.0, steps, g_dmax, g_umax, g_vol, vol_src, MPI_Wtime() - wall0);
        last_snap = tt; t_io += MPI_Wtime() - tm;
    };
    // ------------------------------------------------------------ main time loop
    const double T_end = sim_hours * 3600.0;
    double next_rain = 0, next_snap = snap_int; int snap_id = 0;
    std::vector<real> rain((size_t)nx * nyl, 0);
    S->set_rain(rain.data());
    snapshot(snap_id++, 0.0);
    while (t < T_end - 1e-6) {
        double tm = MPI_Wtime();
        if (t + 1e-6 >= next_rain) {                           // new rainfall interval: OpenMP IDW
            int k = (int)floor((t + 1e-6) / rain_int);
            if (have_rain) {
                double loc = idw_rain(stations, k, nx, nyl, j0, dx, idw_p, rain.data());
                MPI_Allreduce(&loc, &rain_m3s, 1, MPI_DOUBLE, MPI_SUM, comm);
                S->set_rain(rain.data());
            }
            next_rain = (k + 1) * rain_int;
        }
        double t1 = MPI_Wtime(); t_io += t1 - tm;
        double sm = (double)S->max_speed(), gs;                // CFL: global minimum dt
        MPI_Allreduce(&sm, &gs, 1, MPI_DOUBLE, MPI_MAX, comm);
        double dt = std::min(cfl * dx / std::max(gs, 1e-3), dt_max);
        dt = std::min(dt, std::min(next_rain - t, std::min(next_snap - t, T_end - t)));
        dt = std::max(dt, 1e-6);
        double t2 = MPI_Wtime(); t_dt += t2 - t1;
        exchange();                                            // halo cells between strips
        S->apply_bc(up == MPI_PROC_NULL, down == MPI_PROC_NULL);
        double t3 = MPI_Wtime(); t_halo += t3 - t2;
        double Q = (have_hydro && n_in > 0) ? hydro.at((t + 0.5 * dt) / 3600.0) : 0.0;   // m3/s
        real inflow = n_in > 0 ? (real)(Q / ((double)n_in * dx * dx)) : (real)0;
        S->step((real)dt, t, inflow, gi0, gi1, lj0, lj1);      // i-range is global == local columns
        S->sync();
        t_step += MPI_Wtime() - t3;
        vol_src += (rain_m3s + Q) * dt; t += dt; ++steps;
        if (t >= next_snap - 1e-6) { snapshot(snap_id++, t); next_snap += snap_int; }
    }
    if (last_snap < T_end - 1e-6) snapshot(snap_id++, t);
    // ------------------------------------------------------------ final maps + village risk
    double tm = MPI_Wtime();
    std::vector<float> hm((size_t)nx * nyl), ar((size_t)nx * nyl);
    S->get_maps(hm.data(), ar.data());
    gather_write(hm.data(), "hmax.bin");
    gather_write(ar.data(), "arrival.bin");
    if (cfg.str("villages") != "" && !read_villages(cfg.str("villages"), villages)) die("cannot read villages file");
    if (!villages.empty()) {
        const int V = (int)villages.size();
        std::vector<double> md(V, -1.0), at(V, -1.0);
        #pragma omp parallel for schedule(dynamic)
        for (int v = 0; v < V; ++v) {                          // each village is owned by exactly one rank
            int ci = (int)floor(villages[v].x / dx), cj = (int)floor(villages[v].y / dx);
            if (ci < 0 || ci >= nx || cj < j0 || cj >= j0 + nyl) continue;
            int li = ci, lj = cj - j0; double m = 0, a = -1;
            for (int dj = -1; dj <= 1; ++dj) for (int di = -1; di <= 1; ++di) {   // 3x3 neighbourhood
                int ii = li + di, jj = lj + dj;
                if (ii < 0 || ii >= nx || jj < 0 || jj >= nyl) continue;
                size_t k = (size_t)jj * nx + ii;
                m = std::max(m, (double)hm[k]);
                if (ar[k] >= 0 && (a < 0 || ar[k] < a)) a = ar[k];
            }
            md[v] = m; at[v] = a;
        }
        MPI_Allreduce(MPI_IN_PLACE, md.data(), V, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(MPI_IN_PLACE, at.data(), V, MPI_DOUBLE, MPI_MAX, comm);
        if (rank == 0) {
            FILE *f = fopen((outDir + "/villages_risk.csv").c_str(), "w");
            fprintf(f, "village,x_m,y_m,max_depth_m,arrival_min,risk\n");
            int cnt_r[5] = {0, 0, 0, 0, 0};
            printf("\n--- Villages at risk (max depth over the forecast) ---\n%-14s %10s %12s %s\n", "village", "depth [m]", "arrival [min]", "risk");
            for (int v = 0; v < V; ++v) {
                const char *lab = risk_label(md[v]);
                if (at[v] >= 0) fprintf(f, "%s,%.1f,%.1f,%.3f,%.1f,%s\n", villages[v].name.c_str(), villages[v].x, villages[v].y, md[v], at[v] / 60.0, lab);
                else            fprintf(f, "%s,%.1f,%.1f,%.3f,NA,%s\n", villages[v].name.c_str(), villages[v].x, villages[v].y, md[v], lab);
                if (md[v] >= 0.10) printf("%-14s %10.2f %12.1f %s\n", villages[v].name.c_str(), md[v], at[v] / 60.0, lab);
                cnt_r[!strcmp(lab, "NONE") ? 0 : !strcmp(lab, "LOW") ? 1 : !strcmp(lab, "MEDIUM") ? 2 : !strcmp(lab, "HIGH") ? 3 : 4]++;
            }
            fclose(f);
            printf("summary: %d NONE, %d LOW, %d MEDIUM, %d HIGH, %d outside domain\n", cnt_r[0], cnt_r[1], cnt_r[2], cnt_r[3], cnt_r[4]);
        }
    }
    t_io += MPI_Wtime() - tm;
    // ------------------------------------------------------------ timing report
    double wall_s = MPI_Wtime() - wall0, wmax; MPI_Allreduce(&wall_s, &wmax, 1, MPI_DOUBLE, MPI_MAX, comm);
    if (rank == 0) {
        double mc = (double)nx * ny * steps / wmax / 1e6;
        printf("\nTime split: dt+reduce %.1f s | halo+BC %.1f s | stencil step %.1f s | rain+I/O %.1f s\n", t_dt, t_halo, t_step, t_io);
        printf("%s: %.0f simulated seconds in %.1f s wall (budget %.0f s) -> %s\n", "FORECAST", T_end, wmax, budget, wmax <= budget ? "PASS" : "TOO SLOW");
        printf("SUMMARY backend=%s ranks=%d threads=%d nx=%d ny=%d steps=%ld wall_s=%.3f mcells_per_s=%.2f t_dt=%.3f t_halo=%.3f t_step=%.3f t_io=%.3f\n",
               S->name(), P, omp_get_max_threads(), nx, ny, steps, wmax, mc, t_dt, t_halo, t_step, t_io);
    }
    delete S;
    MPI_Finalize();
    return 0;
}
