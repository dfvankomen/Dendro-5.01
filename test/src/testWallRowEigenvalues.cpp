// Growth rates (per grid spacing) of every registered scheme on a 1-D line with
// its one-sided wall rows. Oracle: known eigenvalues, then a reference table.
// Catches: unstable wall rows, changed rows, a new scheme without a table row.
// Usage: testWallRowEigenvalues ELEMENT_ORDER REFERENCE [--write]
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "derivatives.h"
#include "derivatives/derivs_factory.h"

using namespace dendroderivs;

extern "C" void dgeev_(const char *jobvl, const char *jobvr, const int *n,
                       double *a, const int *lda, double *wr, double *wi,
                       double *vl, const int *ldvl, double *vr, const int *ldvr,
                       double *work, const int *lwork, int *info);

namespace {

constexpr double GROW =
    1e-3;  // slower than an e-fold per 1000 h counts as no growth
constexpr double RATE_TOL = 1e-3;  // absolute; the table has 4 decimals
constexpr double KO_SIGMA = 0.4;

struct Mat {
    int n = 0;
    std::vector<double> a;  // row-major
    explicit Mat(int n_ = 0) : n(n_), a((size_t)n_ * n_, 0.0) {}
    double &operator()(int i, int j) { return a[(size_t)i * n + j]; }
    double operator()(int i, int j) const { return a[(size_t)i * n + j]; }
};

using Kernel = std::function<void(double *out, const double *in,
                                  const unsigned int *sz, unsigned int bflag)>;

// One line of nb blocks of e elements with a wall at both ends, read from the
// library's kernel by unit impulses.
Mat line_operator(const Kernel &kernel, unsigned int eo, int e, int nb) {
    const int pw = eo / 2, m = eo * e, nx = m + 1 + 2 * pw;
    const unsigned int sz[3] = {(unsigned)nx, (unsigned)nx, (unsigned)nx};
    const size_t plane = (size_t)nx * nx, tot = plane * nx,
                 row = nx * (pw + (size_t)nx * pw);
    std::vector<double> u(tot), out(tot);
    Mat L(m * nb + 1);
    for (int b = 0; b < nb; b++) {
        if (b > 1 &&
            b < nb - 1) {  // interior blocks are alike: copy the first one
            for (int i = 0; i < m; i++)
                for (int j = -pw; j <= m + pw; j++)
                    if (m * b + j < L.n && m + j >= 0)
                        L(m * b + i, m * b + j) = L(m + i, m + j);
            continue;
        }
        const unsigned int bflag = (b == 0 ? 1u << OCT_DIR_LEFT : 0u) |
                                   (b == nb - 1 ? 1u << OCT_DIR_RIGHT : 0u);
        for (int j = 0; j < nx; j++) {
            std::fill(u.begin(), u.end(), 0.0);
            std::fill(out.begin(), out.end(), 0.0);
            for (size_t q = 0; q < plane; q++) u[q * nx + j] = 1.0;
            kernel(out.data(), u.data(), sz, bflag);
            const int col = m * b + j - pw;
            for (int i = 0; i < m + (b == nb - 1); i++) {
                const double v = out[row + pw + i];
                if (!std::isfinite(v)) throw std::runtime_error("not finite");
                if (col >= 0 && col < L.n)
                    L(m * b + i, col) = v;
                else if (std::fabs(v) > 1e-12)
                    throw std::runtime_error("reads the padding beyond a wall");
            }
        }
    }
    return L;
}

std::vector<std::complex<double>> eigenvalues(Mat A) {
    const int n = A.n, one = 1, lwork = 34 * n;
    std::vector<double> wr(n), wi(n), work(lwork);
    int info = 0;
    // LAPACK sees the transpose, which has the same eigenvalues
    dgeev_("N", "N", &n, A.a.data(), &n, wr.data(), wi.data(), nullptr, &one,
           nullptr, &one, work.data(), &lwork, &info);
    if (info != 0) throw std::runtime_error("dgeev failed");
    std::vector<std::complex<double>> w(n);
    for (int i = 0; i < n; i++) w[i] = {wr[i], wi[i]};
    return w;
}

Mat strike_walls(const Mat &D) {
    Mat S(D.n - 2);
    for (int i = 0; i < S.n; i++)
        for (int j = 0; j < S.n; j++) S(i, j) = D(i + 1, j + 1);
    return S;
}

double exact_wall_rate(const Mat &D, int order) {
    double r = 0.0;
    for (const auto &w : eigenvalues(strike_walls(D)))
        r = std::max(r, order == 2 ? std::sqrt(w).real() : std::fabs(w.real()));
    return r;
}

// u_t = A v, v_t = B u with KO on both. The wall row of both fields is one
// layer of outflow, f_t = -cos * (outward derivative): speed 1 whatever the
// interior's speed, as the Sommerfeld condition applies it to the faster lapse
// wave.
double outflow_rate(const Mat &A, const Mat &B, const Mat &D1, const Mat &KO,
                    double cos, double sigma) {
    const int n = D1.n;
    Mat S(2 * n);
    for (int f = 0; f < 2; f++)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                const bool wall = i == 0 || i == n - 1;
                const double same =
                    wall ? (i == 0 ? cos : -cos) * D1(i, j) : 0.0;
                S(f * n + i, f * n + j) = same + sigma * KO(i, j);
                if (!wall)
                    S(f * n + i, (1 - f) * n + j) = f == 0 ? A(i, j) : B(i, j);
            }
    double r = 0.0;
    for (const auto &w : eigenvalues(S)) r = std::max(r, w.real());
    return r;
}

struct Rates {
    std::string refused;  // why no operator could be built, else empty
    double exact = 0, outflow = 0, outflow_ko = 0;
    bool grows() const { return std::max(exact, outflow_ko) > GROW; }
};

const std::pair<int, int> LINES[] = {{1, 8},
                                     {2, 4}};  // (elements per block, blocks)

// Kernel of "NAME" or, for the schemes that take a closure ID, "NAME:ID".
Kernel scheme_kernel(const std::string &scheme, int order, unsigned int eo) {
    const size_t colon     = scheme.find(':');
    const std::string name = scheme.substr(0, colon);
    const unsigned int id =
        colon == std::string::npos ? 0 : std::stoul(scheme.substr(colon + 1));
    const std::shared_ptr<Derivs> d =
        order == 1
            ? DerivsFactory::create_first_order(name, eo, {}, id, "none", {})
            : DerivsFactory::create_second_order(name, eo, {}, id, "none", {});
    if (!d) throw std::runtime_error("no scheme " + name);
    return [d](double *o, const double *u, const unsigned int *sz,
               unsigned int bf) { d->do_grad_x(o, u, 1.0, sz, bf); };
}

// Registered names of one derivative order, with every closure ID of the
// schemes that need one.
std::vector<std::string> scheme_names(int order) {
    static const std::map<std::string, int> closures = {
        {"BL6", 15}, {"BorisO4", 3}, {"BorisO6", 3}, {"BorisO6Eta", 3}};
    std::vector<std::string> names;
    for (const auto &entry : order == 1 ? get_first_order_registry()
                                        : get_second_order_registry()) {
        const auto c = closures.find(entry.first);
        if (c == closures.end())
            names.push_back(entry.first);
        else
            for (int id = 1; id <= c->second; id++)
                names.push_back(entry.first + ":" + std::to_string(id));
    }
    return names;
}

// The scheme's operator on each of LINES.
std::vector<Mat> scheme_lines(const std::string &scheme, int order,
                              unsigned int eo) {
    const Kernel k = scheme_kernel(scheme, order, eo);
    std::vector<Mat> l;
    for (const auto &[e, nb] : LINES) l.push_back(line_operator(k, eo, e, nb));
    return l;
}

// The element order's default KO, coefficient 1.
std::vector<Mat> ko_lines(unsigned int eo) {
    DendroDerivatives d("E4", "E4", eo);
    std::vector<double> wx, wy, wz;
    const Kernel k = [&](double *o, const double *u, const unsigned int *sz,
                         unsigned int bf) {
        const size_t tot = (size_t)sz[0] * sz[1] * sz[2];
        wx.resize(tot), wy.resize(tot), wz.resize(tot);
        d.filter(u, o, wx.data(), wy.data(), wz.data(), 1.0, 1.0, 1.0, 1.0, sz,
                 bf);
    };
    std::vector<Mat> l;
    for (const auto &[e, nb] : LINES) l.push_back(line_operator(k, eo, e, nb));
    return l;
}

// What every scheme of one element order is tested with: two first derivatives
// for the wall row, and KO.
struct Partners {
    std::vector<std::vector<Mat>> first;
    std::vector<Mat> ko;
    explicit Partners(unsigned int eo) : ko(ko_lines(eo)) {
        for (const std::string &n :
             {std::string("BYU_A6_1ST_R070_OP15"), "E" + std::to_string(eo)})
            first.push_back(scheme_lines(n, 1, eo));
    }
};

Rates scheme_rates(const std::string &name, int order, unsigned int eo,
                   const Partners &p) {
    Rates r;
    std::vector<Mat> l;
    try {
        l = scheme_lines(name, order, eo);
    } catch (const std::exception &ex) {
        if (std::strstr(ex.what(), "not finite")) throw;
        r.refused = std::strstr(ex.what(), "beyond a wall") ? "reads-padding"
                                                            : "refused";
        return r;
    }
    for (size_t k = 0; k < std::size(LINES); k++) {
        const Mat &KO = p.ko[k];
        r.exact       = std::max(r.exact, exact_wall_rate(l[k], order));
        for (const double cos : {1.0, std::sqrt(0.5)}) {
            const auto add = [&](const Mat &A, const Mat &B, const Mat &D1) {
                r.outflow =
                    std::max(r.outflow, outflow_rate(A, B, D1, KO, cos, 0.0));
                r.outflow_ko = std::max(
                    r.outflow_ko, outflow_rate(A, B, D1, KO, cos, KO_SIGMA));
            };
            if (order == 1) {
                add(l[k], l[k], l[k]);
                continue;
            }
            Mat I(l[k].n), C(l[k]);
            for (int i = 0; i < I.n; i++) I(i, i) = 1.0;
            for (double &v : C.a) v *= 2.0;  // c^2
            for (const auto &f : p.first) add(I, C, f[k]);
        }
    }
    // the table's 4 decimals, so a verdict reads back unchanged
    for (double *v : {&r.exact, &r.outflow, &r.outflow_ko})
        *v = std::round(*v * 1e4) / 1e4;
    return r;
}

// Exact walls, u_tt = K_ij d_i d_j u, K a rotated diag(1, 0.6, 0.35), mixed
// terms D1 twice: growth rate of the l2 norm of (u, u_t) from noise, by RK4.
double exact_wall_rate_3d(const Mat &D1, const Mat &D2) {
    const int n = D1.n, N = n * n * n;
    const double ca = std::cos(0.5), sa = std::sin(0.5), cb = std::cos(0.3),
                 sb = std::sin(0.3), cc = std::cos(0.7), sc = std::sin(0.7),
                 k[3]    = {1.0, 0.6, 0.35};
    const double R[3][3] = {
        {ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc},
        {sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc},
        {-sb, cb * sc, cb * cc}};
    double K[3][3] = {};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int m = 0; m < 3; m++) K[i][j] += R[i][m] * k[m] * R[j][m];

    using Vec          = std::vector<double>;
    const int stride[] = {n * n, n, 1};
    // out += s * M u along one axis
    const auto apply   = [&](const Mat &M, int axis, double s, const Vec &u,
                             Vec &out) {
        const int st = stride[axis];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                const double m = s * M(i, j);
                if (m == 0.0) continue;
                for (int base = 0; base < N; base += st * n)
                    for (int q = base; q < base + st; q++)
                        out[q + i * st] += m * u[q + j * st];
            }
    };
    const auto wall = [&](int p) {
        for (const int st : stride)
            if (p / st % n == 0 || p / st % n == n - 1) return true;
        return false;
    };
    const auto rhs = [&](const Vec &u, const Vec &v, Vec &du, Vec &dv) {
        Vec a(N, 0.0), b(N, 0.0), c(N, 0.0);
        std::fill(dv.begin(), dv.end(), 0.0);
        for (int i = 0; i < 3; i++) apply(D2, i, K[i][i], u, dv);
        apply(D1, 0, 1.0, u, a);
        for (int p = 0; p < N; p++)
            b[p] = 2 * K[0][1] * a[p], c[p] = 2 * K[0][2] * a[p];
        apply(D1, 2, 2 * K[1][2], u, b);
        apply(D1, 1, 1.0, b, dv);
        apply(D1, 2, 1.0, c, dv);
        for (int p = 0; p < N; p++) {
            du[p] = wall(p) ? 0.0 : v[p];
            if (wall(p)) dv[p] = 0.0;
        }
    };
    Vec y[2] = {Vec(N), Vec(N)}, s[2] = {Vec(N), Vec(N)},
        q[2] = {Vec(N), Vec(N)}, sum[2] = {Vec(N), Vec(N)};
    unsigned int seed = 1;
    for (Vec &f : y)
        for (int p = 0; p < N; p++)
            f[p] = wall(p) ? 0.0
                           : ((seed = seed * 1103515245u + 12345u) >> 16) /
                                     65536.0 -
                                 0.5;
    const double dt = 0.125;
    double log_norm = 0.0, mark = 0.0;
    const int steps = 1200, half = steps / 2;
    for (int t = 0; t < steps; t++) {
        for (int f = 0; f < 2; f++) s[f] = y[f], sum[f] = y[f];
        const double w[4]    = {dt / 6, dt / 3, dt / 3, dt / 6},
                     next[4] = {dt / 2, dt / 2, dt, 0.0};
        for (int r = 0; r < 4; r++) {
            rhs(s[0], s[1], q[0], q[1]);
            for (int f = 0; f < 2; f++)
                for (int p = 0; p < N; p++)
                    sum[f][p] += w[r] * q[f][p],
                        s[f][p] = y[f][p] + next[r] * q[f][p];
        }
        double norm = 0.0;
        for (const Vec &f : sum)
            for (const double v : f) norm += v * v;
        norm = std::sqrt(norm);
        for (int f = 0; f < 2; f++)
            for (int p = 0; p < N; p++) y[f][p] = sum[f][p] / norm;
        log_norm += std::log(norm);
        if (t + 1 == half) mark = log_norm;
    }
    return (log_norm - mark) / ((steps - half) * dt);
}

using Key = std::pair<int, std::string>;  // derivative, scheme

std::string verdict(const Rates &r) {
    return !r.refused.empty() ? r.refused : r.grows() ? "grows" : "holds";
}

std::map<Key, Rates> read_reference(const char *path) {
    std::map<Key, Rates> ref;
    std::ifstream in(path);
    std::string text;
    while (std::getline(in, text)) {
        if (text.empty() || text[0] == '#') continue;
        std::istringstream s(text);
        Key k;
        Rates r;
        std::string word;
        s >> k.first >> k.second >> word;
        if (word == "refused" || word == "reads-padding")
            r.refused = word;
        else
            s >> r.exact >> r.outflow >> r.outflow_ko;
        if (!s || word != verdict(r))
            throw std::runtime_error("bad reference line: " + text);
        ref[k] = r;
    }
    return ref;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::printf(
            "usage: testWallRowEigenvalues ELEMENT_ORDER REFERENCE "
            "[--write]\n");
        return 2;
    }
    const unsigned int eo = std::stoul(argv[1]);
    const char *path      = argv[2];
    const bool write      = argc > 3 && std::strcmp(argv[3], "--write") == 0;

    std::map<Key, Rates> got;
    const Partners partners(eo);
    for (const int order : {1, 2})
        for (const std::string &name : scheme_names(order))
            got[{order, name}] = scheme_rates(name, order, eo, partners);

    int bad          = 0;
    const auto check = [&](const std::string &what, double value, double want,
                           double tol) {
        const bool ok = std::fabs(value - want) <= tol;
        bad += !ok;
        std::printf("%s %s: %.4f, expected %.4f\n", ok ? "ok  " : "FAIL",
                    what.c_str(), value, want);
    };
    // A6: root of the half-line determinant. Others: eigenvalues of the dumped
    // operators; E8 in 3-D: Arnoldi on the 3-D operator, equal to a solver run.
    const auto one_block = [&](const char *name, int order, int e) {
        return line_operator(scheme_kernel(name, order, eo), eo, e, 1);
    };
    const auto rate = [&](const char *name) {
        return exact_wall_rate(one_block(name, 2, 8), 2);
    };
    check("E6, exact walls", rate("E6"), 0.0, GROW);
    check("A6, exact walls", rate("BYU_A6_2ND_R065_OP1"), 0.3961, 5e-4);
    check("JTT6, exact walls", rate("JTT6"), 0.31, 5e-3);
    check("BYUP8, exact walls", rate("BYUP8"), 0.55, 5e-3);
    if (eo == 8) {
        check("E8, exact walls", rate("E8"), 0.2886, 5e-4);
        check("E8, exact walls, 3-D with mixed derivatives",
              exact_wall_rate_3d(one_block("E8", 1, 4), one_block("E8", 2, 4)),
              0.470, 3e-3);
    }

    if (write) {
        std::ofstream out(path);
        out << "# Written by: testWallRowEigenvalues ELEMENT_ORDER THIS_FILE "
               "--write\n"
               "# grows: exact walls or outflow with KO 0.4 above 0.001; "
               "outflow "
               "without KO is not judged\n"
               "# derivative, scheme, verdict, growth per h: exact walls, "
               "outflow, outflow with KO 0.4\n";
        for (const auto &[k, r] : got) {
            out << k.first << ' ' << k.second << ' ' << verdict(r);
            char text[96];
            std::snprintf(text, sizeof text, " %.4f %.4f %.4f", r.exact,
                          r.outflow, r.outflow_ko);
            out << (r.refused.empty() ? text : "") << '\n';
        }
    } else {
        const auto ref = read_reference(path);
        for (const auto &[k, r] : got) {
            const std::string id =
                k.second + " (derivative " + std::to_string(k.first) + ")";
            const auto it = ref.find(k);
            if (it == ref.end()) {
                bad++;
                std::printf("FAIL %s has no reference row; it %s\n", id.c_str(),
                            verdict(r).c_str());
                continue;
            }
            const Rates &w = it->second;
            if (verdict(r) != verdict(w) ||
                std::fabs(r.exact - w.exact) > RATE_TOL ||
                std::fabs(r.outflow - w.outflow) > RATE_TOL ||
                std::fabs(r.outflow_ko - w.outflow_ko) > RATE_TOL) {
                bad++;
                std::printf(
                    "FAIL %s: %s %.4f %.4f %.4f, reference %s %.4f %.4f %.4f\n",
                    id.c_str(), verdict(r).c_str(), r.exact, r.outflow,
                    r.outflow_ko, verdict(w).c_str(), w.exact, w.outflow,
                    w.outflow_ko);
            }
        }
        for (const auto &[k, w] : ref)
            if (!got.count(k)) {
                bad++;
                std::printf(
                    "FAIL reference row %s is not a registered scheme\n",
                    k.second.c_str());
            }
    }
    std::map<std::string, int> count;
    for (const auto &[k, r] : got) count[verdict(r)]++;
    for (const auto &[v, n] : count) std::printf("%d %s, ", n, v.c_str());
    std::printf("%zu rows, %d failures -> %s\n", got.size(), bad,
                bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
