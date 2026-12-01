// Offline CPU experiment for #310. This is not a runtime renderer.
// Guard radii include engineering floating-point allowances; they are not
// verified IEEE interval arithmetic. See the companion Python report.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <quadmath.h>
#include <stdexcept>
#include <string>
#include <vector>

using C = std::complex<double>;
using L = long double;
using LC = std::complex<L>;
using Clock = std::chrono::steady_clock;
constexpr int MAX_DEGREE = 8;
constexpr double ESCAPE = 16.0;
constexpr double MU_TOLERANCE = 1e-3;
constexpr double LOCAL_RELATIVE_TAIL = 1e-15;
constexpr double GAMMA = 32 * std::numeric_limits<double>::epsilon();
constexpr L LGAMMA = 32 * std::numeric_limits<L>::epsilon();

struct Config {
    C c;
    double diameter = 0, radius = 0;
    int width = 0, height = 0, cap = 0, degree = 0, max_block = 0;
};
struct QComplex { __float128 re, im; };
QComplex qsquare_plus(QComplex z, QComplex c) {
    return {z.re * z.re - z.im * z.im + c.re, 2 * z.re * z.im + c.im};
}
__float128 qabs(QComplex z) { return sqrtq(z.re * z.re + z.im * z.im); }

struct Reference {
    std::vector<C> z;
    std::vector<double> error;
};
Reference reference_orbit(const Config& cfg) {
    Reference result;
    QComplex z{0, 0}, c{cfg.c.real(), cfg.c.imag()};
    __float128 error = 0;
    const __float128 eps = ldexpq(1, -112), cnorm = qabs(c);
    for (int n = 0; n <= cfg.cap; ++n) {
        C rounded(static_cast<double>(z.re), static_cast<double>(z.im));
        QComplex rounding{z.re - rounded.real(), z.im - rounded.imag()};
        result.z.push_back(rounded);
        result.error.push_back(std::nextafter(static_cast<double>(error + qabs(rounding)),
                                              std::numeric_limits<double>::infinity()));
        const __float128 r = qabs(z);
        if (r >= ESCAPE || n == cfg.cap) break;
        // Conditional forward roundoff allowance for this binary128 orbit.
        error = (2 * r + error) * error + 16 * eps * (r * r + cnorm);
        z = qsquare_plus(z, c);
    }
    return result;
}

struct Ball {
    LC value{0, 0};
    L error = 0;
};
L norm(const Ball& x) { return std::sqrt(std::norm(x.value)) + x.error; }
Ball add(const Ball& a, const Ball& b) {
    return {a.value + b.value, a.error + b.error + LGAMMA * (norm(a) + norm(b))};
}
Ball mul(const Ball& a, const Ball& b) {
    return {a.value * b.value, std::sqrt(std::norm(a.value)) * b.error + std::sqrt(std::norm(b.value)) * a.error
            + a.error * b.error + LGAMMA * norm(a) * norm(b)};
}
Ball scale(const Ball& a, L s) {
    return {a.value * s, a.error * std::abs(s) + LGAMMA * norm(a) * std::abs(s)};
}
using Poly = std::array<Ball, MAX_DEGREE + 1>;
struct Block {
    int length = 0;
    double radius = 0, accuracy_radius = 0, tail = 0;
    std::array<C, MAX_DEGREE + 1> coefficient{};
    std::array<double, MAX_DEGREE + 1> coefficient_error{};
    bool safe = false;
};
struct BuildBlock {
    Poly p{};
    L radius = 0, tail = 0;
    int length = 0;
    bool safe = false;
};
L bound(const BuildBlock& a, L s, int degree) {
    L sum = a.tail;
    for (int j = degree; j >= 1; --j) sum = sum * s + norm(a.p[j]);
    return sum * s * (1 + LGAMMA * (degree + 4));
}
BuildBlock compose(const BuildBlock& a, const BuildBlock& b, int degree) {
    BuildBlock result;
    if (!a.safe || !b.safe || a.radius <= 0 || b.radius <= 0) return result;
    // Shrink the source disk until its entire image fits the next chart.
    L lo = 0, hi = 1;
    for (int it = 0; it < 32; ++it) {
        const L mid = (lo + hi) / 2;
        if (bound(a, mid, degree) <= b.radius * .875L) lo = mid;
        else hi = mid;
    }
    if (lo < 1e-30L) return result;
    result.radius = a.radius * lo;
    result.length = a.length + b.length;
    Poly input{};
    L power = lo;
    for (int j = 1; j <= degree; ++j) {
        input[j] = scale(a.p[j], power / b.radius);
        power *= lo;
    }
    const L input_tail = a.tail * std::pow(lo, degree + 1);
    const L image = bound(a, lo, degree);
    const L normalized_image = image / b.radius;
    // Compose the finite polynomials exactly up to degree d*d, enclosing
    // coefficient arithmetic, then retain degrees 1..d.
    std::vector<Ball> poly_power(1, Ball{{1, 0}, 0});
    std::vector<Ball> composed(degree * degree + 1);
    for (int outer = 1; outer <= degree; ++outer) {
        std::vector<Ball> next(poly_power.size() + degree);
        for (std::size_t j = 0; j < poly_power.size(); ++j)
            for (int k = 1; k <= degree; ++k)
                next[j + k] = add(next[j + k], mul(poly_power[j], input[k]));
        poly_power = std::move(next);
        for (std::size_t j = 1; j < poly_power.size(); ++j)
            composed[j] = add(composed[j], mul(b.p[outer], poly_power[j]));
    }
    L discarded = 0, lipschitz = 0;
    for (int j = 1; j <= degree * degree; ++j) {
        if (j <= degree) result.p[j] = composed[j];
        else discarded += norm(composed[j]);
    }
    power = 1;
    for (int j = 1; j <= degree; ++j) {
        lipschitz += j * norm(b.p[j]) * power / b.radius;
        power *= normalized_image;
    }
    result.tail = (discarded + lipschitz * input_tail
                   + b.tail * std::pow(normalized_image, degree + 1))
                  * (1 + LGAMMA * (degree * degree + 16));
    result.safe = std::isfinite(result.tail) && std::isfinite(result.radius)
                  && result.radius > 1e-150L;
    return result;
}
Block narrow(const BuildBlock& source, int degree) {
    Block b;
    b.length = source.length;
    b.radius = std::nextafter(static_cast<double>(source.radius), 0.0);
    b.tail = std::nextafter(static_cast<double>(source.tail), INFINITY);
    b.safe = source.safe && b.radius > 0;
    // Shrinking the stored radius requires corresponding coefficient scaling.
    const L ratio = b.safe ? L(b.radius) / source.radius : 1;
    for (int j = 1; j <= degree; ++j) {
        Ball p = scale(source.p[j], std::pow(ratio, j));
        b.coefficient[j] = C(static_cast<double>(p.value.real()), static_cast<double>(p.value.imag()));
        LC rounded(b.coefficient[j].real(), b.coefficient[j].imag());
        b.coefficient_error[j] = std::nextafter(static_cast<double>(p.error + std::abs(p.value - rounded)), INFINITY);
    }
    // Domain validity alone says nothing about useful image accuracy. Keep the
    // pointwise discarded tail below a fixed fraction of the linear response.
    const double fraction = b.tail > 0 ? std::min(1.0, std::pow(
        LOCAL_RELATIVE_TAIL * std::abs(b.coefficient[1]) / b.tail, 1.0 / degree)) : 1.0;
    b.accuracy_radius = b.radius * fraction;
    return b;
}
using Hierarchy = std::vector<std::vector<Block>>;
Hierarchy make_hierarchy(const Config& cfg, const Reference& ref) {
    const int count = static_cast<int>(ref.z.size()) - 2;
    if (count <= 0) return {};
    std::vector<BuildBlock> current;
    current.reserve(count);
    for (int m = 1; m <= count; ++m) {
        BuildBlock leaf;
        leaf.radius = cfg.radius;
        leaf.length = 1;
        leaf.p[1] = scale({LC(ref.z[m].real(), ref.z[m].imag()), ref.error[m]}, 2 * leaf.radius);
        leaf.p[2] = {{leaf.radius * leaf.radius, 0}, LGAMMA * leaf.radius * leaf.radius};
        const L image = bound(leaf, 1, cfg.degree);
        leaf.safe = std::abs(ref.z[m]) + ref.error[m] + leaf.radius < ESCAPE
                    && std::abs(ref.z[m + 1]) + ref.error[m + 1] + image < ESCAPE;
        current.push_back(leaf);
    }
    Hierarchy hierarchy;
    for (int length = 1; length <= cfg.max_block && !current.empty(); length *= 2) {
        std::vector<Block> level;
        level.reserve(current.size());
        for (const auto& b : current) level.push_back(narrow(b, cfg.degree));
        hierarchy.push_back(std::move(level));
        std::vector<BuildBlock> next;
        for (std::size_t j = 0; j + 1 < current.size(); j += 2)
            next.push_back(compose(current[j], current[j + 1], cfg.degree));
        current = std::move(next);
    }
    return hierarchy;
}

struct Result {
    double mu = 0, escape_n = 0, lower = 0, upper = 0;
    double jumps = 0, fallback = 0, accepted = 0;
    double steps = 0, skipped = 0, rebases = 0;
};
double smooth(int n, double radius) { return n + 1 - std::log2(std::log(radius)); }
Result direct64(C z, const Config& cfg) {
    Result result;
    for (int n = 0; n < cfg.cap; ++n) {
        if (std::norm(z) >= ESCAPE * ESCAPE) {
            result.mu = smooth(n, std::abs(z));
            result.escape_n = n;
            return result;
        }
        const double re = z.real(), im = z.imag();
        z = C(re * re - im * im + cfg.c.real(), 2 * re * im + cfg.c.imag());
        ++result.steps;
    }
    result.mu = cfg.cap;
    return result;
}
Result direct128(C initial, const Config& cfg) {
    Result result;
    QComplex z{initial.real(), initial.imag()}, c{cfg.c.real(), cfg.c.imag()};
    for (int n = 0; n < cfg.cap; ++n) {
        const __float128 r2 = z.re * z.re + z.im * z.im;
        if (r2 >= ESCAPE * ESCAPE) {
            result.mu = static_cast<double>(n + 1 - log2q(logq(sqrtq(r2))));
            result.escape_n = n;
            return result;
        }
        z = qsquare_plus(z, c);
        ++result.steps;
    }
    result.mu = cfg.cap;
    return result;
}
std::pair<C, double> evaluate(const Block& b, C delta, double error, int degree, bool guarded) {
    const C q = delta / b.radius;
    C value = b.coefficient[degree];
    for (int j = degree - 1; j >= 1; --j) value = value * q + b.coefficient[j];
    value *= q;
    if (!guarded) return {value, 0};
    const double s = (std::abs(delta) + error) / b.radius;
    double derivative = 0, coefficients = 0, magnitude = 0, power = 1;
    for (int j = 1; j <= degree; ++j) {
        derivative += j * std::abs(b.coefficient[j]) * power / b.radius;
        power *= s;
        coefficients += b.coefficient_error[j] * power;
        magnitude += (std::abs(b.coefficient[j]) + b.coefficient_error[j]) * power;
    }
    const double radius = derivative * error + coefficients
                          + b.tail * power * s + GAMMA * (degree + 2) * magnitude;
    return {value, radius};
}
Result perturb(C initial, const Config& cfg, const Reference& ref,
               const Hierarchy& hierarchy, bool blocks, bool guarded) {
    Result result;
    C delta = initial;
    double error = 0;
    int m = 0, n = 0;
    auto fallback = [&]() {
        const Result exact = direct128(initial, cfg);
        result.mu = exact.mu;
        result.escape_n = exact.escape_n;
        result.steps += exact.steps;
        result.fallback = 1;
        return result;
    };
    while (n < cfg.cap) {
        const C z = ref.z[m] + delta;
        const double radius2 = std::norm(z);
        const double radius = guarded ? std::sqrt(radius2) : 0;
        const double z_error = guarded ? error + ref.error[m]
                                            + GAMMA * (std::sqrt(std::norm(ref.z[m]))
                                                       + std::sqrt(std::norm(delta))) : 0;
        if ((guarded && radius + z_error >= ESCAPE) || (!guarded && radius2 >= ESCAPE * ESCAPE)) {
            if (!guarded) {
                result.mu = smooth(n, std::sqrt(radius2));
                result.escape_n = n;
                return result;
            }
            if (radius - z_error < ESCAPE || !std::isfinite(z_error)) return fallback();
            result.lower = smooth(n, radius + z_error);
            result.upper = smooth(n, radius - z_error);
            const double observable_roundoff = GAMMA * (std::abs(result.lower) + std::abs(result.upper) + 2);
            result.lower -= observable_roundoff;
            result.upper += observable_roundoff;
            if (result.upper - result.lower > MU_TOLERANCE) return fallback();
            result.mu = (result.lower + result.upper) / 2;
            result.escape_n = n;
            result.accepted = 1;
            return result;
        }
        if (!std::isfinite(error) || (guarded && error > .01)) return fallback();
        // Reference indices can reset; original iteration counts never reset.
        if (m > 0 && (radius2 < std::norm(delta) || m + 1 >= static_cast<int>(ref.z.size()))) {
            delta = z;
            error = z_error;
            m = 0;
            ++result.rebases;
        }
        const Block* selected = nullptr;
        if (blocks && m >= 1) {
            for (int level = static_cast<int>(hierarchy.size()) - 1; level >= 1; --level) {
                const int length = 1 << level;
                if (length <= cfg.degree || (m - 1) % length || n + length >= cfg.cap) continue;
                const std::size_t index = static_cast<std::size_t>((m - 1) / length);
                if (index >= hierarchy[level].size()) continue;
                const Block& b = hierarchy[level][index];
                const bool fits = guarded ? std::sqrt(std::norm(delta)) + error <= b.accuracy_radius
                                          : std::norm(delta) <= b.accuracy_radius * b.accuracy_radius;
                if (b.safe && fits) {
                    selected = &b;
                    break;
                }
            }
        }
        if (selected) {
            const auto evaluated = evaluate(*selected, delta, error, cfg.degree, guarded);
            delta = evaluated.first;
            error = evaluated.second;
            m += selected->length;
            n += selected->length;
            ++result.jumps;
            result.skipped += selected->length;
        } else {
            const C next = delta * (2.0 * ref.z[m] + delta);
            if (guarded) {
                const double d = std::sqrt(std::norm(delta)), a = std::sqrt(std::norm(ref.z[m]));
                error = (2 * a + 2 * d + error) * error + 2 * ref.error[m] * (d + error)
                        + GAMMA * (2 * a * d + d * d);
            }
            delta = next;
            ++m;
            ++n;
            ++result.steps;
        }
    }
    if (guarded) return fallback();
    result.mu = cfg.cap;
    return result;
}

int main(int argc, char** argv) {
    if (argc != 4) throw std::runtime_error("usage: probe config method output");
    Config cfg;
    std::ifstream input(argv[1]);
    double cr = 0, ci = 0;
    input >> cr >> ci >> cfg.diameter >> cfg.width >> cfg.height >> cfg.cap
          >> cfg.degree >> cfg.max_block >> cfg.radius;
    cfg.c = {cr, ci};
    if (!input || cfg.degree < 2 || cfg.degree > MAX_DEGREE || cfg.width < 1
        || cfg.height < 1 || cfg.cap < 1 || cfg.radius <= 0 || cfg.max_block < 2)
        throw std::runtime_error("invalid config");
    const std::string method(argv[2]);
    const bool use_blocks = method == "blocks" || method == "guarded_blocks";
    const bool guarded = method == "guarded_blocks" || method == "guarded_perturbation";
    const bool use_reference = method == "perturbation" || method == "guarded_perturbation" || use_blocks;
    if (!use_reference && method != "direct64" && method != "direct128")
        throw std::runtime_error("unknown method");
    const auto begin = Clock::now();
    Reference ref;
    if (use_reference) ref = reference_orbit(cfg);
    const auto referenced = Clock::now();
    Hierarchy hierarchy;
    if (use_blocks) hierarchy = make_hierarchy(cfg, ref);
    const auto prepared = Clock::now();
    std::vector<Result> field;
    field.reserve(cfg.width * cfg.height);
    Result sums;
    for (int y = 0; y < cfg.height; ++y) {
        for (int x = 0; x < cfg.width; ++x) {
            const C z(cfg.diameter * ((x + .5) / cfg.width - .5),
                      cfg.diameter * ((cfg.height / 2.0 - y - .5) / cfg.width));
            Result r;
            if (method == "direct64") r = direct64(z, cfg);
            else if (method == "direct128") r = direct128(z, cfg);
            else r = perturb(z, cfg, ref, hierarchy, use_blocks, guarded);
            sums.steps += r.steps;
            sums.skipped += r.skipped;
            sums.jumps += r.jumps;
            sums.rebases += r.rebases;
            sums.fallback += r.fallback;
            sums.accepted += r.accepted;
            field.push_back(r);
        }
    }
    const auto rendered = Clock::now();
    std::ofstream output(argv[3], std::ios::binary);
    static_assert(sizeof(Result) == 10 * sizeof(double), "binary result layout");
    output.write(reinterpret_cast<const char*>(field.data()), static_cast<std::streamsize>(field.size() * sizeof(Result)));
    if (!output) throw std::runtime_error("could not write output");
    auto seconds = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    std::uint64_t valid_blocks = 0;
    for (const auto& level : hierarchy) for (const auto& b : level) if (b.safe && b.length > 1) ++valid_blocks;
    std::cout << std::setprecision(17)
        << "{\"reference_seconds\":" << seconds(begin, referenced)
        << ",\"blocks_seconds\":" << seconds(referenced, prepared)
        << ",\"render_seconds\":" << seconds(prepared, rendered)
        << ",\"total_seconds\":" << seconds(begin, rendered)
        << ",\"reference_length\":" << ref.z.size()
        << ",\"valid_blocks\":" << valid_blocks
        << ",\"quadratic_steps\":" << sums.steps
        << ",\"skipped_iterations\":" << sums.skipped
        << ",\"jumps\":" << sums.jumps
        << ",\"rebases\":" << sums.rebases
        << ",\"fallback_samples\":" << sums.fallback
        << ",\"accepted_samples\":" << sums.accepted << "}\n";
}
