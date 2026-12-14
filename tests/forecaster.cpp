#include <prediction_lab/forecaster.hpp>
#include <cassert>

int main() {
    using namespace prediction_lab;
    const Observation track[] = {{0, {0, 0}}, {1'000'000'000, {1, -1}}};
    const double horizons[] = {1.0};
    for (const auto* name : {"linear", "quadratic", "adaptive"}) {
        const auto result = Forecaster(name).predict(track, horizons);
        assert(result.size() == 1 && result[0].target_ns == 2'000'000'000);
        assert((result[0].position == Point{2, -2}));
        assert(result[0].sigma_m > 0);
    }
}
