from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

header = "src/prediction_lab/include"

setup(
    ext_modules=[
        Pybind11Extension(
            "prediction_lab.native",
            ["src/bindings.cpp"],
            include_dirs=[header],
            depends=[header + "/prediction_lab/forecaster.hpp"],
            cxx_std=20,
        )
    ]
)
