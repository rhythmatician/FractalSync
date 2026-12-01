// Isolated #310 CPU research probe. No runtime/training authority.
// Build/run through julia_return_acceleration.py. This is not a GPU benchmark.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using C = std::complex<double>;
constexpr double ESCAPE = 16.0;
constexpr double MU_TOLERANCE = 1.0e-3;
constexpr double ROUND_BUDGET = 32.0 * std::numeric_limits<double>::epsilon();

struct Config {
  C c;
  double radius{}, diameter{}, tail{}, intermediate{};
  int block{}, degree{}, width{}, height{}, cap{};
  std::vector<C> coefficient;
  std::vector<double> coefficient_error;
};

struct Result {
  double mu{};
  double bracket_width{};
  std::uint64_t quadratic_steps{}, polynomial_muls{}, error_work{};
  std::uint32_t escape_n{}, jumps{}, fallback{}, accepted{};
};

Config read_config(const char* path) {
  std::ifstream in(path);
  Config cfg;
  double cr, ci;
  in >> cr >> ci >> cfg.radius >> cfg.diameter >> cfg.block >> cfg.degree
     >> cfg.width >> cfg.height >> cfg.cap >> cfg.intermediate >> cfg.tail;
  cfg.c = C(cr, ci);
  for (int j = 0; j <= cfg.degree / 2; ++j) {
    double real, imag, error;
    in >> real >> imag >> error;
    cfg.coefficient.emplace_back(real, imag);
    cfg.coefficient_error.push_back(error);
  }
  if (!in) throw std::runtime_error("invalid configuration");
  return cfg;
}

C square_step(C z, C c) {
  const double real = z.real(), imag = z.imag();
  return C(real * real - imag * imag + c.real(), 2.0 * real * imag + c.imag());
}

template<class T>
Result direct(C initial, const Config& cfg, bool round_parameter = false, int cap_override = 0) {
  const int cap = cap_override ? cap_override : cfg.cap;
  T zr = T(initial.real()), zi = T(initial.imag());
  const T cr = round_parameter ? T(float(cfg.c.real())) : T(cfg.c.real());
  const T ci = round_parameter ? T(float(cfg.c.imag())) : T(cfg.c.imag());
  Result result;
  result.mu = cfg.cap;
  for (int n = 0; n < cap; ++n) {
    const T rr = zr * zr, ii = zi * zi;
    const T mag2 = rr + ii;
    if (mag2 >= T(ESCAPE * ESCAPE)) {
      result.mu = n + 1.0 - std::log2(std::log(std::sqrt(double(mag2))));
      result.escape_n = n;
      return result;
    }
    zi = T(2) * zr * zi + ci;
    zr = rr - ii + cr;
    ++result.quadratic_steps;
  }
  return result;
}

C polynomial(C z, const Config& cfg) {
  const C u = z / cfg.radius;
  const C x = u * u;
  C value = cfg.coefficient.back();
  for (int j = int(cfg.coefficient.size()) - 2; j >= 0; --j)
    value = value * x + cfg.coefficient[j];
  return value;
}

// Upper-error arithmetic uses explicit slack but is not a verified IEEE kernel.
// The Lean orbit theorem is conditional on these local budgets being valid.
double polynomial_error(C z, double old_error, const Config& cfg) {
  const double q = std::min(1.0, (std::abs(z) + old_error) / cfg.radius);
  const double x = q * q;
  double sum = 0.0, coefficient_error = 0.0, derivative = 0.0, power = 1.0;
  for (int j = 0; j < int(cfg.coefficient.size()); ++j) {
    const double a = std::abs(cfg.coefficient[j]);
    sum += a * power;
    coefficient_error += cfg.coefficient_error[j] * power;
    if (j > 0 && q > 0.0)
      derivative += 2.0 * j * a * power / (cfg.radius * q);
    power *= x;
  }
  const double tail = cfg.tail * std::pow(q, cfg.degree + 2);
  const double arithmetic = ROUND_BUDGET * (cfg.degree + 4) * (sum + 1.0e-300);
  return std::nextafter(derivative * old_error + tail + coefficient_error + arithmetic,
                        std::numeric_limits<double>::infinity());
}

Result jump_render(C initial, const Config& cfg, bool guarded) {
  Result result;
  result.mu = cfg.cap;
  C z = initial;
  double error = 0.0;
  int n = 0;
  const auto fallback = [&]() {
    Result full = direct<double>(initial, cfg);
    full.quadratic_steps += result.quadratic_steps;
    full.polynomial_muls += result.polynomial_muls;
    full.error_work += result.error_work;
    full.jumps = result.jumps;
    full.fallback = 1;
    return full;
  };
  while (n < cfg.cap) {
    const double modulus = std::abs(z);
    const double upper = modulus + error, lower = std::max(0.0, modulus - error);
    if (guarded && (!std::isfinite(error) || upper >= ESCAPE)) {
      if (lower >= ESCAPE && std::isfinite(upper)) {
        const double low_mu = n + 1.0 - std::log2(std::log(upper));
        const double high_mu = n + 1.0 - std::log2(std::log(lower));
        if (high_mu - low_mu <= MU_TOLERANCE) {
          result.mu = (low_mu + high_mu) / 2;
          result.bracket_width = high_mu - low_mu;
          result.escape_n = n;
          result.accepted = 1;
          return result;
        }
      }
      return fallback();
    }
    if (!guarded && modulus >= ESCAPE) {
      result.mu = n + 1.0 - std::log2(std::log(modulus));
      result.escape_n = n;
      return result;
    }
    const bool may_jump = cfg.intermediate < ESCAPE && upper <= cfg.radius &&
                          n + cfg.block < cfg.cap;
    if (may_jump) {
      const C next = polynomial(z, cfg);
      if (guarded) {
        error = polynomial_error(z, error, cfg);
        result.error_work += cfg.degree / 2 + 1;
      }
      z = next;
      n += cfg.block;
      ++result.jumps;
      result.polynomial_muls += cfg.degree / 2 + 1;
    } else {
      if (guarded) {
        error = std::nextafter((2.0 * modulus + error) * error +
          ROUND_BUDGET * (modulus * modulus + std::abs(cfg.c) + 1.0e-300),
          std::numeric_limits<double>::infinity());
        ++result.error_work;
      }
      z = square_step(z, cfg.c);
      ++n;
      ++result.quadratic_steps;
    }
  }
  // A cap means unresolved; fall back if any orbit uncertainty remains.
  return guarded ? fallback() : result;
}

Result global_quadratic(C initial, const Config& cfg) {
  // Deliberately naive: extend the local quadratic return model to all z.
  // Its output illustrates a different dynamical model, not a safe shortcut.
  Result result;
  result.mu = cfg.cap;
  const C b = cfg.coefficient[1] / (cfg.radius * cfg.radius);
  const C constant = b * cfg.coefficient[0];
  C w = b * initial;
  const double threshold = ESCAPE * std::abs(b);
  for (int k = 0; (k + 1) * cfg.block < cfg.cap; ++k) {
    if (std::abs(w) >= threshold) {
      result.escape_n = k * cfg.block;
      result.mu = result.escape_n + 1.0 - std::log2(std::log(std::abs(w) / std::abs(b)));
      return result;
    }
    w = square_step(w, constant);
    ++result.quadratic_steps;
    ++result.jumps;
  }
  return result;
}

int main(int argc, char** argv) {
  if (argc != 4) { std::cerr << "usage: probe config method output\n"; return 2; }
  const Config cfg = read_config(argv[1]);
  const std::string method(argv[2]);
  std::ofstream out(argv[3], std::ios::binary);
  const auto start = std::chrono::steady_clock::now();
  std::uint64_t steps = 0, polynomial_muls = 0, error_work = 0, jumps = 0, fallback = 0, accepted = 0;
  for (int y = 0; y < cfg.height; ++y) {
    for (int x = 0; x < cfg.width; ++x) {
      const C z(cfg.diameter * ((x + 0.5) / cfg.width - 0.5),
                cfg.diameter * ((cfg.height / 2.0 - y - 0.5) / cfg.width));
      Result result;
      if (method == "direct64") result = direct<double>(z, cfg);
      else if (method == "direct32") result = direct<float>(z, cfg);
      else if (method == "parameter32") result = direct<double>(z, cfg, true);
      else if (method == "cap500") result = direct<double>(z, cfg, false, 500);
      else if (method == "cap1024") result = direct<double>(z, cfg, false, 1024);
      else if (method == "polynomial") result = jump_render(z, cfg, false);
      else if (method == "guarded") result = jump_render(z, cfg, true);
      else if (method == "global_quadratic") result = global_quadratic(z, cfg);
      else throw std::runtime_error("unknown method");
      const double row[7] = {result.mu, double(result.escape_n), result.bracket_width,
        double(result.jumps), double(result.fallback), double(result.accepted), double(result.quadratic_steps)};
      out.write(reinterpret_cast<const char*>(row), sizeof(row));
      steps += result.quadratic_steps; polynomial_muls += result.polynomial_muls;
      error_work += result.error_work; jumps += result.jumps;
      fallback += result.fallback; accepted += result.accepted;
    }
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::cout << std::setprecision(17) << "{\"seconds\":" << seconds
    << ",\"quadratic_steps\":" << steps << ",\"polynomial_muls\":" << polynomial_muls
    << ",\"error_work_units\":" << error_work << ",\"jumps\":" << jumps
    << ",\"fallback_samples\":" << fallback << ",\"accepted_samples\":" << accepted << "}\n";
}
