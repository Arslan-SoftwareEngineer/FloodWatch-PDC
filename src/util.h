// util.h -- configuration file, CSV readers, binary grid I/O, IDW rain interpolation.
#pragma once
#include "swe_core.h"
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <omp.h>
// ---------------------------------------------------------------- config file
struct Config {
    std::map<std::string, std::string> kv;
    static std::string trim(const std::string &s) {
        size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
    }
    bool load(const std::string &path) {                 // lines: key = value  (# = comment)
        std::ifstream f(path);
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            size_t c = line.find('#'); if (c != std::string::npos) line = line.substr(0, c);
            size_t e = line.find('='); if (e == std::string::npos) continue;
            kv[trim(line.substr(0, e))] = trim(line.substr(e + 1));
        }
        return true;
    }
    void set(const std::string &k, const std::string &v) { kv[k] = v; }
    std::string str(const std::string &k, const std::string &d = "") const {
        auto it = kv.find(k); return it == kv.end() ? d : it->second;
    }
    double num(const std::string &k, double d) const {
        auto it = kv.find(k); return it == kv.end() ? d : atof(it->second.c_str());
    }
    int integer(const std::string &k, int d) const { return (int)num(k, d); }
};
// ---------------------------------------------------------------- CSV helpers
static inline std::vector<std::string> split_csv(const std::string &line) {
    std::vector<std::string> out; std::string cur; std::stringstream ss(line);
    while (std::getline(ss, cur, ',')) out.push_back(Config::trim(cur));
    return out;
}
static inline bool is_data_line(const std::string &l) {
    std::string t = Config::trim(l); return !t.empty() && t[0] != '#';
}
struct Series {                                          // piecewise-linear table, e.g. inflow hydrograph
    std::vector<double> t, v;
    double at(double x) const {
        if (t.empty()) return 0;
        if (x <= t.front()) return v.front();
        if (x >= t.back()) return v.back();
        size_t k = std::upper_bound(t.begin(), t.end(), x) - t.begin();
        double f = (x - t[k - 1]) / (t[k] - t[k - 1]);
        return v[k - 1] + f * (v[k] - v[k - 1]);
    }
};
static inline bool read_series(const std::string &path, Series &s) {   // "time_h,value"
    std::ifstream f(path); if (!f) return false; std::string l;
    while (std::getline(f, l)) {
        if (!is_data_line(l)) continue;
        auto c = split_csv(l); if (c.size() < 2) continue;
        char *e; double a = strtod(c[0].c_str(), &e); if (e == c[0].c_str()) continue;   // header row
        s.t.push_back(a); s.v.push_back(atof(c[1].c_str()));
    }
    return !s.t.empty();
}
struct Station { std::string id; double x, y; std::vector<double> mmph; };   // mm/h per interval
static inline bool read_stations(const std::string &path, std::vector<Station> &st) {
    std::ifstream f(path); if (!f) return false; std::string l;
    while (std::getline(f, l)) {
        if (!is_data_line(l)) continue;
        auto c = split_csv(l); if (c.size() < 4) continue;
        char *e; double x = strtod(c[1].c_str(), &e); if (e == c[1].c_str()) continue;   // header row
        Station s; s.id = c[0]; s.x = x; s.y = atof(c[2].c_str());
        for (size_t k = 3; k < c.size(); ++k) s.mmph.push_back(atof(c[k].c_str()));
        st.push_back(s);
    }
    return !st.empty();
}
struct Village { std::string name; double x, y; };
static inline bool read_villages(const std::string &path, std::vector<Village> &v) {
    std::ifstream f(path); if (!f) return false; std::string l;
    while (std::getline(f, l)) {
        if (!is_data_line(l)) continue;
        auto c = split_csv(l); if (c.size() < 3) continue;
        char *e; double x = strtod(c[1].c_str(), &e); if (e == c[1].c_str()) continue;
        v.push_back({c[0], x, atof(c[2].c_str())});
    }
    return !v.empty();
}
// ---------------------------------------------------------------- binary grids
// Format: int32 nx, int32 ny, float32 dx, float32 0, then nx*ny float32 (row-major, row 0 = north).
struct GridHeader { int nx, ny; float dx, pad; };
static inline bool read_grid_header(const std::string &path, GridHeader &h) {
    FILE *f = fopen(path.c_str(), "rb"); if (!f) return false;
    bool ok = fread(&h, sizeof(h), 1, f) == 1; fclose(f); return ok;
}
static inline bool read_grid_rows(const std::string &path, const GridHeader &h, int j0, int nrows, float *out) {
    FILE *f = fopen(path.c_str(), "rb"); if (!f) return false;
    fseeko(f, (off_t)sizeof(h) + (off_t)j0 * h.nx * sizeof(float), SEEK_SET);
    size_t n = (size_t)nrows * h.nx, got = fread(out, sizeof(float), n, f);
    fclose(f); return got == n;
}
static inline bool write_grid(const std::string &path, int nx, int ny, float dx, const float *data) {
    FILE *f = fopen(path.c_str(), "wb"); if (!f) return false;
    GridHeader h = {nx, ny, dx, 0.f};
    fwrite(&h, sizeof(h), 1, f); fwrite(data, sizeof(float), (size_t)nx * ny, f);
    fclose(f); return true;
}
// ---------------------------------------------------------------- IDW rainfall interpolation (OpenMP)
// Fills rate[] (m/s) for the local strip (nyl rows starting at global row j0) from the station
// readings of interval k. Returns this rank's rainfall volume rate in m^3/s.
static inline double idw_rain(const std::vector<Station> &st, int k, int nx, int nyl, int j0,
                              double dx, double power, real *rate)
{
    const int S = (int)st.size();
    std::vector<double> sx(S), sy(S), sv(S);
    for (int s = 0; s < S; ++s) { sx[s] = st[s].x; sy[s] = st[s].y; sv[s] = (k < (int)st[s].mmph.size()) ? st[s].mmph[k] : 0.0; }
    const double eps = dx * dx, conv = 1.0 / 3.6e6;      // mm/h -> m/s
    double total = 0;
    #pragma omp parallel for reduction(+ : total) schedule(static)
    for (int j = 0; j < nyl; ++j) {
        double y = (j0 + j + 0.5) * dx;
        for (int i = 0; i < nx; ++i) {
            double x = (i + 0.5) * dx, sw = 0, sr = 0;
            for (int s = 0; s < S; ++s) {
                double d2 = (x - sx[s]) * (x - sx[s]) + (y - sy[s]) * (y - sy[s]) + eps;
                double w = (power == 2.0) ? 1.0 / d2 : pow(d2, -0.5 * power);
                sw += w; sr += w * sv[s];
            }
            double r = (sw > 0 ? sr / sw : 0.0) * conv;
            rate[(size_t)j * nx + i] = (real)r;
            total += r * dx * dx;
        }
    }
    return total;
}
