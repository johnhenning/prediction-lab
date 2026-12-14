#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <prediction_lab/forecaster.hpp>

namespace py = pybind11;
using namespace prediction_lab;

static std::vector<Observation> observations(py::iterable history) {
    std::vector<Observation> result;
    for (auto row : history) {
        auto [stamp, xy] = row.cast<std::pair<py::object, Point>>();
        if (!PyLong_CheckExact(stamp.ptr())) throw py::value_error("Expected an integer timestamp");
        result.push_back({stamp.cast<std::int64_t>(), xy});
    }
    return result;
}

PYBIND11_MODULE(native, m) {
    auto forecast = py::module_::import("prediction_lab.contracts").attr("Forecast");
    py::class_<Forecaster>(m, "Forecaster")
        .def(py::init<std::string_view>(), py::arg("method"))
        .def("predict", [forecast](const Forecaster& self, py::iterable history,
                                   py::iterable seconds) {
            std::vector<Observation> points;
            std::vector<double> horizons;
            try {
                points = observations(history);
                for (auto h : seconds) horizons.push_back(h.cast<double>());
            } catch (const py::cast_error&) {
                throw py::value_error("Invalid observation or horizon");
            }
            const auto results = self.predict(points, horizons);
            py::tuple output(results.size());
            for (std::size_t i = 0; i < results.size(); ++i) {
                const auto& [origin, target, p, sigma] = results[i];
                output[i] = forecast(origin, target, py::make_tuple(p[0], p[1]), sigma);
            }
            return output;
        }, py::arg("history"), py::arg("horizons_s") = py::make_tuple(0.5, 1.0, 2.0));
}
