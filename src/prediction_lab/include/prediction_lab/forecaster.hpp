#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace prediction_lab {

using Point = std::array<double, 2>;
struct Observation {
    std::int64_t stamp_ns;
    Point position;
};
struct Forecast {
    std::int64_t origin_ns, target_ns;
    Point position;
    double sigma_m;
};

class Forecaster {
    enum class Method { linear, quadratic, adaptive };
    Method method_;
    static constexpr double ns = 1e9;
    static constexpr double measurement = 0.05;
    static constexpr double acceleration = 1.5;
    static constexpr double maneuver = 0.5;

    // Neumaier compensation preserves small residuals after cancellation.
    struct Sum {
        double total{}, correction{};
        void add(double x) {
            const double t = total + x;
            correction += std::abs(total) >= std::abs(x) ? (total - t) + x : (x - t) + total;
            total = t;
        }
        double value() const { return total + correction; }
    };

    static bool finite(Point p) { return std::isfinite(p[0]) && std::isfinite(p[1]); }

    static std::int64_t duration(double seconds) {
        if (!(seconds > 0 && seconds < 0x1p63 / ns))
            throw std::invalid_argument("Invalid horizon");
        // Python rounds ties to even. Do not depend on the process rounding mode.
        const double scaled = seconds * ns;
        if (scaled >= 0x1p63) throw std::invalid_argument("Horizon overflow");
        const auto floor = static_cast<std::int64_t>(scaled);
        const double fraction = scaled - static_cast<double>(floor);
        return floor + (fraction > 0.5 || (fraction == 0.5 && floor % 2));
    }

  public:
    explicit Forecaster(std::string_view method) {
        if (method == "linear") method_ = Method::linear;
        else if (method == "quadratic") method_ = Method::quadratic;
        else if (method == "adaptive") method_ = Method::adaptive;
        else throw std::invalid_argument("Unknown forecast method");
    }

    std::vector<Forecast> predict(std::span<const Observation> history,
                                  std::span<const double> horizons_s) const {
        if (history.size() < 2) throw std::invalid_argument("Need at least two detections");
        if (horizons_s.empty()) throw std::invalid_argument("Need a forecast horizon");
        std::int64_t previous = -1;
        for (const auto& [t, p] : history) {
            if (t <= previous || !finite(p)) throw std::invalid_argument("Invalid observation");
            previous = t;
        }
        const auto origin = history.back().stamp_ns;
        const double n = static_cast<double>(history.size());
        std::vector<double> z;
        z.reserve(history.size());
        Sum times;
        for (const auto& obs : history) {
            z.push_back(static_cast<double>(obs.stamp_ns - origin) / ns);
            times.add(z.back());
        }
        const double mean = times.value() / n;
        Sum squares, cubes;
        for (auto& v : z) {
            v -= mean;
            squares.add(v * v);
            cubes.add(v * v * v);
        }
        // Orthogonalize the acceleration basis against offset and velocity.
        const double energy = squares.value();
        const double offset = energy / (2 * n), tilt = cubes.value() / (2 * energy);
        const auto curve = [=](double v) { return v * v / 2 - offset - tilt * v; };
        Sum residual;
        const double prior = measurement / acceleration;
        residual.add(prior * prior);
        for (double v : z) residual.add(curve(v) * curve(v));
        const double norm = method_ == Method::linear ? std::numeric_limits<double>::infinity()
                                                     : std::sqrt(residual.value());

        Point center, velocity, accel;
        for (std::size_t axis = 0; axis < 2; ++axis) {
            const double ref = history.back().position[axis];
            Sum delta, slope, bend;
            for (std::size_t i = 0; i < history.size(); ++i) {
                const double d = history[i].position[axis] - ref;
                delta.add(d);
                slope.add(d * z[i]);
                bend.add(d * (curve(z[i]) / norm));
            }
            center[axis] = ref + delta.value() / n;
            velocity[axis] = slope.value() / energy;
            accel[axis] = bend.value() / norm;
        }
        // The two axes share the same posterior probability of curvature.
        const double magnitude = std::hypot(accel[0], accel[1]);
        double weight = 1;
        if (method_ == Method::adaptive) {
            const double signal = magnitude * norm / measurement;
            const double penalty = 2 * (std::log(norm) + std::log(acceleration) - std::log(measurement));
            const double evidence = 0.5 * signal * signal - penalty;
            const double odds = std::exp(-std::abs(evidence));
            weight = (evidence >= 0 ? 1 : odds) / (1 + odds);
        }
        std::vector<Forecast> forecasts;
        forecasts.reserve(horizons_s.size());
        std::int64_t last = 0;
        for (double seconds : horizons_s) {
            const auto dt = duration(seconds);
            if (dt <= last || dt > std::numeric_limits<std::int64_t>::max() - origin)
                throw std::invalid_argument("Expected increasing future nanosecond targets");
            last = dt;
            const double h = static_cast<double>(dt) / ns;
            const double u = h - mean, q = curve(u);
            Point position;
            for (std::size_t j = 0; j < 2; ++j)
                position[j] = center[j] + velocity[j] * u + weight * accel[j] * q;
            const double fit = measurement * std::sqrt(1 / n + u * u / energy);
            const double drift = std::sqrt(weight) * measurement * q / norm;
            const double disagreement = std::sqrt(weight * (1 - weight) / 2) * q * magnitude;
            const double sigma = std::hypot(std::hypot(fit, drift),
                                            std::hypot(disagreement, maneuver * h * h / 2));
            if (!finite(position) || !std::isfinite(sigma) || sigma <= 0)
                throw std::invalid_argument("Invalid forecast");
            forecasts.push_back({origin, origin + dt, position, sigma});
        }
        return forecasts;
    }
};

}  // namespace prediction_lab
