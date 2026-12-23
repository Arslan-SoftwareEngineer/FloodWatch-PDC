// swe_core.h -- numerics shared by the CPU (OpenMP) and GPU (CUDA) solvers.
// 2D shallow water equations, finite volumes, Rusanov flux,
// hydrostatic reconstruction (Audusse et al. 2004) => "well-balanced".
#pragma once
#include <math.h>
#ifdef USE_DOUBLE
typedef double real;
#define FW_SQRT sqrt
#define FW_POW pow
#else
typedef float real;
#define FW_SQRT sqrtf
#define FW_POW powf
#endif
#if defined(__CUDACC__)
#define HD static __host__ __device__ __forceinline__
#else
#define HD static inline
#endif
#define GRAV ((real)9.81)
#define H_DRY ((real)1.0e-3) // below this depth a cell is treated as dry (no velocity)
#define U_MAX ((real)30.0) // safety cap on flow speed [m/s]
HD real fmx(real a, real b) { return a > b ? a : b; }
HD real fmn(real a, real b) { return a < b ? a : b; }
HD real fab(real a) { return a < 0 ? -a : a; }
// Rusanov (local Lax-Friedrichs) flux through one interface.
// "L" is the cell we update, "R" its neighbour, un = velocity along the
// outward normal, ut = tangential velocity.
HD void rusanov(real hL, real unL, real utL, real hR, real unR, real utR,
                real &f0, real &f1, real &f2)
{
    real cL = FW_SQRT(GRAV * hL), cR = FW_SQRT(GRAV * hR);
    real a = fmx(fab(unL) + cL, fab(unR) + cR);
    real qL = hL * unL, qR = hR * unR;
    f0 = (real)0.5 * (qL + qR) - (real)0.5 * a * (hR - hL);
    f1 = (real)0.5 * (qL * unL + (real)0.5 * GRAV * hL * hL
                    + qR * unR + (real)0.5 * GRAV * hR * hR)
         - (real)0.5 * a * (qR - qL);
    f2 = (real)0.5 * (qL * utL + qR * utR) - (real)0.5 * a * (hR * utR - hL * utL);
}
// Flux leaving cell C through the face whose outward normal is (nx,ny).
// Adds its contribution to the accumulators (dH, dMx, dMy) = sum of outflows.
HD void face(real hC, real uC, real vC, real zC,
             real hN, real uN, real vN, real zN,
             int nx, int ny, real &dH, real &dMx, real &dMy)
{
    // hydrostatic reconstruction of the two depths at the face
    real hCs = fmx((real)0, hC - fmx((real)0, zN - zC));
    real hNs = fmx((real)0, hN - fmx((real)0, zC - zN));
    real unC = nx * uC + ny * vC, unN = nx * uN + ny * vN;
    real utC = nx ? vC : uC, utN = nx ? vN : uN; // tangent: +y for x-faces, +x for y-faces
    real f0, f1, f2;
    rusanov(hCs, unC, utC, hNs, unN, utN, f0, f1, f2);
    f1 += (real)0.5 * GRAV * (hC * hC - hCs * hCs); // well-balancing pressure term
    dH += f0;
    dMx += nx * f1 + (nx ? (real)0 : f2);
    dMy += ny * f1 + (nx ? f2 : (real)0);
}
HD void vel(real h, real hu, real hv, real &u, real &v)
{
    if (h > H_DRY) { u = hu / h; v = hv / h; } else { u = 0; v = 0; }
}
// Update ONE cell (gather form: every cell recomputes its 4 face fluxes, so no
// write conflicts -> trivially parallel on CPU threads and GPU threads).
// idx = cell index, W = row stride (nx+2). S = source depth rate [m/s].
HD void update_cell(const real *h, const real *hu, const real *hv, const real *z,
                    long idx, long W, real dt_dx, real dt, real S, real manning,
                    real &hn, real &hun, real &hvn)
{
    real hC = h[idx], uC, vC, zC = z[idx];
    vel(hC, hu[idx], hv[idx], uC, vC);
    real dH = 0, dMx = 0, dMy = 0;
    const long off[4] = { 1, -1, W, -W };
    const int nxs[4] = { 1, -1, 0, 0 };
    const int nys[4] = { 0, 0, 1, -1 };
    for (int k = 0; k < 4; ++k) {
        long m = idx + off[k];
        real hN = h[m], uN, vN;
        vel(hN, hu[m], hv[m], uN, vN);
        face(hC, uC, vC, zC, hN, uN, vN, z[m], nxs[k], nys[k], dH, dMx, dMy);
    }
    hn  = fmx((real)0, hC - dt_dx * dH + dt * S);
    hun = hu[idx] - dt_dx * dMx;
    hvn = hv[idx] - dt_dx * dMy;
    if (hn > H_DRY) {                      // Manning friction, semi-implicit
        real sp = FW_SQRT(hun * hun + hvn * hvn) / hn;
        real fr = (real)1 + dt * GRAV * manning * manning * sp / FW_POW(hn, (real)(4.0 / 3.0));
        hun /= fr; hvn /= fr;
        real s2 = FW_SQRT(hun * hun + hvn * hvn) / hn;   // cap runaway speeds
        if (s2 > U_MAX) { real c = U_MAX / s2; hun *= c; hvn *= c; }
    } else { hun = 0; hvn = 0; }
}
// wave-speed estimate of one cell, used for the CFL time step
HD real cell_speed(real h, real hu, real hv)
{
    real u, v; vel(h, hu, hv, u, v);
    return fmx(fab(u), fab(v)) + FW_SQRT(GRAV * fmx(h, (real)0));
}
