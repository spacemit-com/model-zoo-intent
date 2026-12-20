/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "spacemit_intent.h"
#include "intent_model_fetch.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_spacemit_intent, module) {
    module.doc() = "model-zoo-intent backends (Laya/Kev) using system ONNX Runtime / llama-server";

    // The Python catalog supplies a pinned release. Reuse the native transport and SHA check.
    module.def("_fetch_model", [](
            const std::string& name, const std::string& url,
            const std::string& sha256, const std::vector<std::string>& files,
            bool bare, const std::string& destination) {
        spacemit_intent::ModelRelease release{name, url, sha256, files, bare};
        std::string error;
        if (!spacemit_intent::ensureModel(release, destination, &error))
            throw std::runtime_error(error);
    }, py::call_guard<py::gil_scoped_release>());

    py::class_<SpacemiT::IntentConfig>(module, "IntentConfig")
        .def(py::init<>())
        .def_readwrite("engine",             &SpacemiT::IntentConfig::engine)
        .def_readwrite("model_dir",          &SpacemiT::IntentConfig::model_dir)
        .def_readwrite("provider",           &SpacemiT::IntentConfig::provider)
        .def_readwrite("num_threads",        &SpacemiT::IntentConfig::num_threads)
        .def_readwrite("pad_multiple",       &SpacemiT::IntentConfig::pad_multiple)
        .def_readwrite("server_path",        &SpacemiT::IntentConfig::server_path)
        .def_readwrite("startup_timeout_ms", &SpacemiT::IntentConfig::startup_timeout_ms)
        .def_readwrite("request_timeout_ms", &SpacemiT::IntentConfig::request_timeout_ms)
        .def_static("preset",            &SpacemiT::IntentConfig::Preset)
        .def_static("available_presets", &SpacemiT::IntentConfig::AvailablePresets);

    py::class_<SpacemiT::IntentCapabilities>(module, "IntentCapabilities")
        .def_readonly("action_probability", &SpacemiT::IntentCapabilities::action_probability)
        .def_readonly("max_questions",      &SpacemiT::IntentCapabilities::max_questions)
        .def_readonly("max_options",        &SpacemiT::IntentCapabilities::max_options)
        .def_readonly("max_score_levels",   &SpacemiT::IntentCapabilities::max_score_levels);

    py::class_<SpacemiT::IntentEngine>(module, "NativeEngine")
        .def(py::init<const SpacemiT::IntentConfig&>(),
            py::arg("config"), py::call_guard<py::gil_scoped_release>())
        .def("call_json",            &SpacemiT::IntentEngine::Call,
            py::call_guard<py::gil_scoped_release>())
        .def("get_config",           &SpacemiT::IntentEngine::GetConfig)
        .def("get_runtime_version",  &SpacemiT::IntentEngine::GetRuntimeVersion)
        .def("get_capabilities",     &SpacemiT::IntentEngine::GetCapabilities);
}
