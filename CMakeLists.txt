cmake_minimum_required(VERSION 3.16)
project(spacemit-intent VERSION 0.1.2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(USE_SPACEMIT_EP "Use the installed SpaceMIT execution provider" ON)
option(BUILD_PYTHON_BINDINGS "Build the spacemit_intent Python package" ON)
option(INTENT_WITH_KEV "Build the Kev backend (requires llama-server at runtime)" OFF)

# Consume the installed ORT and EP.
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime)
find_library(ONNXRUNTIME_LIB NAMES onnxruntime)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "Install spacemit-onnxruntime (K3) or specify the installed ORT include/library paths")
endif()
message(STATUS "spacemit-intent ORT: ${ONNXRUNTIME_LIB} (${ONNXRUNTIME_INCLUDE_DIR})")
find_package(Threads REQUIRED)

set(INTENT_SOURCES
    src/intent_service.cpp
    src/model_fetch.cpp
    src/backends/laya/frontend.cpp
    src/backends/laya/laya_backend.cpp)

if(INTENT_WITH_KEV)
    list(APPEND INTENT_SOURCES
        src/backends/kev/kev_backend.cpp
        src/backends/kev/server_process.cpp)
endif()

add_library(spacemit-intent STATIC ${INTENT_SOURCES})
# Exported target name is SpacemiT::intent.
set_target_properties(spacemit-intent PROPERTIES EXPORT_NAME intent)
add_library(SpacemiT::intent ALIAS spacemit-intent)
target_include_directories(spacemit-intent PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE src ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(spacemit-intent PUBLIC ${ONNXRUNTIME_LIB} Threads::Threads)
target_compile_features(spacemit-intent PUBLIC cxx_std_17)

if(INTENT_WITH_KEV)
    target_compile_definitions(spacemit-intent PRIVATE INTENT_WITH_KEV)
    message(STATUS "spacemit-intent Kev backend: enabled (llama-server required at runtime)")
endif()

if(USE_SPACEMIT_EP)
    find_path(SPACEMIT_ORT_INCLUDE_DIR spacemit_ort_env.h HINTS ${ONNXRUNTIME_INCLUDE_DIR} PATH_SUFFIXES onnxruntime)
    find_library(SPACEMIT_EP_LIB NAMES spacemit_ep)
    if(NOT SPACEMIT_ORT_INCLUDE_DIR OR NOT SPACEMIT_EP_LIB)
        message(FATAL_ERROR "SpaceMIT EP requested but missing: install spacemit-onnxruntime; CPU builds use -DUSE_SPACEMIT_EP=OFF")
    endif()
    target_compile_definitions(spacemit-intent PRIVATE USE_SPACEMIT_EP)
    target_include_directories(spacemit-intent PRIVATE ${SPACEMIT_ORT_INCLUDE_DIR})
    target_link_libraries(spacemit-intent PUBLIC ${SPACEMIT_EP_LIB})
    message(STATUS "spacemit-intent EP: ${SPACEMIT_EP_LIB} (${SPACEMIT_ORT_INCLUDE_DIR})")
endif()

add_executable(spacemit-intent-demo examples/intent_demo.cpp)
target_link_libraries(spacemit-intent-demo PRIVATE spacemit-intent)

if(BUILD_PYTHON_BINDINGS)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_spacemit_intent python/intent_bindings.cpp)
    target_include_directories(_spacemit_intent PRIVATE src)
    target_link_libraries(_spacemit_intent PRIVATE spacemit-intent)
    set_target_properties(_spacemit_intent PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/spacemit_intent")
    set(INTENT_PYTHON_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
        CACHE STRING "Python package directory relative to the install prefix")
    install(TARGETS _spacemit_intent LIBRARY DESTINATION "${INTENT_PYTHON_INSTALL_DIR}/spacemit_intent")
    set(binding_dir "${CMAKE_BINARY_DIR}/python/spacemit_intent")
    foreach(file __init__.py models.py model_manifest.json)
        configure_file(python/spacemit_intent/${file} "${binding_dir}/${file}" COPYONLY)
    endforeach()
    if(NOT INTENT_WITH_KEV)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c
            "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); m=json.loads(p.read_text()); m['models']=[v for v in m['models'] if v['engine']['backend']=='laya']; p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\\n')"
            "${binding_dir}/model_manifest.json" RESULT_VARIABLE filter_result)
        if(filter_result)
            message(FATAL_ERROR "Cannot filter the Python model catalog")
        endif()
    endif()
    install(FILES "${binding_dir}/__init__.py" "${binding_dir}/models.py"
                  "${binding_dir}/model_manifest.json"
        DESTINATION "${INTENT_PYTHON_INSTALL_DIR}/spacemit_intent")
    # Native Robotics builds reuse the exact extension installed above.
    if(DEFINED ENV{BUILD_TARGET} AND NOT CMAKE_CROSSCOMPILING AND NOT DEFINED ENV{SPACEMIT_INTENT_PREBUILT_DIR})
        set(wheel_dir "${CMAKE_CURRENT_BINARY_DIR}/wheels")
        set(wheel_source "${CMAKE_CURRENT_BINARY_DIR}/wheel-src")
        add_custom_command(OUTPUT "${wheel_dir}/built.stamp"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${wheel_source}/spacemit_intent" "${wheel_dir}"
            COMMAND "${CMAKE_COMMAND}" -E copy python/pyproject.toml python/setup.py python/LICENSE python/README.md "${wheel_source}"
            COMMAND "${CMAKE_COMMAND}" -E copy "${binding_dir}/__init__.py" "${binding_dir}/models.py"
                    "${binding_dir}/model_manifest.json" "${wheel_source}/spacemit_intent"
            COMMAND "${CMAKE_COMMAND}" -E env "SPACEMIT_INTENT_PREBUILT_DIR=${binding_dir}"
                    "${Python3_EXECUTABLE}" -m build --no-isolation --wheel --outdir "${wheel_dir}" "${wheel_source}"
            COMMAND "${CMAKE_COMMAND}" -E touch "${wheel_dir}/built.stamp"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            DEPENDS _spacemit_intent python/pyproject.toml python/setup.py python/LICENSE python/README.md
                    "${binding_dir}/__init__.py" "${binding_dir}/models.py" "${binding_dir}/model_manifest.json"
            VERBATIM)
        add_custom_target(intent_wheel ALL DEPENDS "${wheel_dir}/built.stamp")
        install(DIRECTORY "${wheel_dir}/" DESTINATION share/spacemit-intent/wheels
                FILES_MATCHING PATTERN "spacemit_intent-${PROJECT_VERSION}-*.whl")
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(intent_contract_test tests/intent_contract_test.cpp src/backends/laya/frontend.cpp)
    target_include_directories(intent_contract_test PRIVATE src/backends/laya)
    add_test(NAME intent_contract COMMAND intent_contract_test)
    add_test(NAME intent_model_fetch COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_model_fetch.sh")
    set_tests_properties(intent_model_fetch PROPERTIES ENVIRONMENT "SROBOTIS_TEST_ARTIFACT_DIR=${CMAKE_BINARY_DIR}/test-artifacts")
endif()

install(TARGETS spacemit-intent spacemit-intent-demo EXPORT spacemitIntentTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/spacemit_intent.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES examples/request.json DESTINATION ${CMAKE_INSTALL_DATADIR}/spacemit-intent/examples)
install(FILES README.md API.md LICENSE NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/spacemit-intent)
# docs/plans/ holds local agent working notes (gitignored); never ship them.
install(DIRECTORY docs/ DESTINATION ${CMAKE_INSTALL_DATADIR}/spacemit-intent/docs
    FILES_MATCHING PATTERN "*.md" PATTERN "plans" EXCLUDE)

install(EXPORT spacemitIntentTargets NAMESPACE SpacemiT::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/spacemit-intent)
configure_package_config_file(cmake/spacemit-intentConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/spacemit-intentConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/spacemit-intent)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/spacemit-intentConfigVersion.cmake"
    COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/spacemit-intentConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/spacemit-intentConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/spacemit-intent)
