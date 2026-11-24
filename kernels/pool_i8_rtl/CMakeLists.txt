# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.19)
project(PoolingKernel8Rtl VERSION 1.0 LANGUAGES C CXX)

# The platform JSONs (AXI_PLATFORM_FILES, AXI_DEFAULT_PLATFORM_JSON): set by the
# top-level project, or here when this kernel is configured on its own.
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake")
include(AxiPlatform)
get_filename_component(P8_RTL_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
enable_testing()

# ---------------------------------------------------------------------------
# PoolingKernel8 — the 8-bit configuration's PoolingKernel (doc/plans/INT8_PLAN.md
# §10.8, doc/kernels/POOL_I8_RTL_KERNEL.md): a copy of the RTL PoolingKernel
# (kernels/pool_rtl, modules pl8_*, top PoolingKernel8) with its MAX and AVG on
# Q8.8 (no Lp) — their oracle the C++ model in kernels/pool_rtl/model — and an
# int8 mode (MAX, the exact average) bit-exact with
# inference-scheduler/src/int8_spec.py (its fixtures from scripts/gen_fixtures.py,
# its oracle tb/verilator/pl8_ref.h).
#
# Targets (each one only when its tool is found):
#   TestPoolI8Rtl          Verilator testbench (vl/Vtb); ctest runs the RTL
#                          PoolingKernel's fixtures (but Lp's) against the C++ model,
#                          the int8 fixtures against the oracle, and P8_RTL_RANDOM_CASES
#                          random jobs (half int8)
#   lint_pool_i8_rtl       verilator --lint-only -Wall
#   perf_pool_i8_rtl       cycle counts of typical jobs (ideal memory)
#   pool_i8_rtl_tb_fst     testbench with FST tracing (vlt/Vtb --trace F.fst)
#   driver_pool_i8_rtl     the C driver (scripts/gen_driver.py) -> driver/
#   package_pool_i8_rtl    Vivado IP catalog -> <build>/rtl_ip/PoolingKernel8_ip (+ .zip)
#   synth_pool_i8_rtl      Vivado out-of-context synthesis + P&R -> synth/
#   xsim_pool_i8_rtl       xvlog / xelab parse and elaboration
# ---------------------------------------------------------------------------

set(P8_RTL_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(P8_RTL_MODEL "${P8_RTL_REPO}/kernels/pool_rtl/model")
set(P8_RTL_SOURCES
    rtl/pl8_pkg.sv rtl/pl8_fifo.sv rtl/pl8_rs.sv rtl/pl8_lutram.sv rtl/pl8_ctrl_s_axi.sv rtl/pl8_loader.sv
    rtl/pl8_emit.sv rtl/pl8_reduce.sv rtl/pl8_writer.sv rtl/pl8_core.sv rtl/PoolingKernel8.v)
list(TRANSFORM P8_RTL_SOURCES PREPEND "${P8_RTL_DIR}/")
set(P8_RTL_TB_SOURCES
    "${P8_RTL_DIR}/tb/verilator/tb_main.cpp"
    "${P8_RTL_DIR}/tb/verilator/axi_models.h"
    "${P8_RTL_DIR}/tb/verilator/pl8_ref.h")
set(P8_RTL_WAIVERS "${P8_RTL_DIR}/scripts/lint_waivers.vlt")
set(P8_RTL_FIXTURES "${P8_RTL_REPO}/hw/test_data/pool_test_data"
    CACHE PATH "PoolingKernel fixtures (manifest.txt + test_NN_{x,y}.hex) for TestPoolI8Rtl")
set(P8_RTL_FIXTURES8 "${P8_RTL_REPO}/hw/test_data/pool_i8_test_data"
    CACHE PATH "PoolingKernel8 int8 fixtures (scripts/gen_fixtures.py) for TestPoolI8Rtl")
set(P8_RTL_RANDOM_CASES 200 CACHE STRING "TestPoolI8Rtl: random jobs after the fixtures")
set(P8_RTL_PERIOD 3.333 CACHE STRING "synth_pool_i8_rtl: clock period in ns (OOC timing check)")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

file(READ "${AXI_DEFAULT_PLATFORM_JSON}" _p8_rtl_pjson)
string(JSON P8_RTL_PART GET "${_p8_rtl_pjson}" part)

# pl8_pkg.sv holds the platform's kernels.pool bounds as constants
file(READ "${P8_RTL_DIR}/rtl/pl8_pkg.sv" _p8_rtl_pkg)
foreach(_pair "tile_c;TC" "max_kh;MAXK" "max_kw;MAXK" "max_line_buf_rows;LBR"
              "max_line_buf_cols;LBC" "ow_parallel;OWP")
    list(GET _pair 0 _key)
    list(GET _pair 1 _const)
    string(JSON _json_v GET "${_p8_rtl_pjson}" kernels pool ${_key})
    string(REGEX MATCH "localparam int ${_const} +=  *([0-9]+)" _m "${_p8_rtl_pkg}")
    if(NOT CMAKE_MATCH_1 STREQUAL _json_v)
        message(FATAL_ERROR "PoolingKernel8 RTL: kernels.pool.${_key} = ${_json_v} in "
                            "${AXI_DEFAULT_PLATFORM_JSON}, but rtl/pl8_pkg.sv has ${_const} = ${CMAKE_MATCH_1}")
    endif()
endforeach()

# ---------------------------------------------------------------------------
# The C driver (scripts/gen_driver.py, the RTL MatmulKernel's generator); the
# register table is checked against rtl/pl8_ctrl_s_axi.sv (ctest PoolI8RtlDriver).
# ---------------------------------------------------------------------------
set(P8_RTL_DRIVER_ROOT "${CMAKE_CURRENT_BINARY_DIR}/driver")
set(P8_RTL_DRIVER_SRC "${P8_RTL_DRIVER_ROOT}/PoolingKernel8_v1_0/src")
set(_p8_rtl_gen "${P8_RTL_DIR}/scripts/gen_driver.py" "${P8_RTL_REPO}/kernels/matmul_rtl/scripts/gen_driver.py")
set(_p8_rtl_driver_files
    "${P8_RTL_DRIVER_SRC}/xpoolingkernel8.c" "${P8_RTL_DRIVER_SRC}/xpoolingkernel8_linux.c"
    "${P8_RTL_DRIVER_SRC}/xpoolingkernel8_sinit.c" "${P8_RTL_DRIVER_SRC}/xpoolingkernel8.h"
    "${P8_RTL_DRIVER_SRC}/xpoolingkernel8_hw.h")
add_custom_command(
    OUTPUT ${_p8_rtl_driver_files}
    COMMAND "${Python3_EXECUTABLE}" "${P8_RTL_DIR}/scripts/gen_driver.py" --out "${P8_RTL_DRIVER_ROOT}"
    DEPENDS ${_p8_rtl_gen}
    COMMENT "PoolingKernel8 RTL: C driver -> ${P8_RTL_DRIVER_ROOT}"
    VERBATIM)
add_library(pool_i8_rtl_driver OBJECT
    "${P8_RTL_DRIVER_SRC}/xpoolingkernel8.c" "${P8_RTL_DRIVER_SRC}/xpoolingkernel8_linux.c")
target_compile_options(pool_i8_rtl_driver PRIVATE -Wall -Wextra -Werror)
add_custom_target(driver_pool_i8_rtl DEPENDS pool_i8_rtl_driver)
add_test(NAME PoolI8RtlDriver
         COMMAND "${Python3_EXECUTABLE}" "${P8_RTL_DIR}/scripts/gen_driver.py" --check)

# The int8 fixtures, written from int8_spec by scripts/gen_fixtures.py: checked
# current (the spec's numpy needs the scheduler's venv or a numpy install).
find_program(_p8_rtl_venv_py python3 HINTS "${P8_RTL_REPO}/inference-scheduler/.venv/bin" NO_DEFAULT_PATH)
set(_p8_rtl_py "${Python3_EXECUTABLE}")
if(_p8_rtl_venv_py)
    set(_p8_rtl_py "${_p8_rtl_venv_py}")
endif()
add_test(NAME PoolI8RtlFixtures
         COMMAND "${_p8_rtl_py}" "${P8_RTL_DIR}/scripts/gen_fixtures.py" --out "${P8_RTL_FIXTURES8}" --check)

# ---------------------------------------------------------------------------
# The oracle of the Q8.8 modes: the RTL PoolingKernel's C++ model
# (kernels/pool_rtl/model/src/PoolingKernel.cpp) built with the Vitis HLS headers.
# ---------------------------------------------------------------------------
find_path(P8_RTL_HLS_INCLUDE NAMES ap_fixed.h hls_burst_maxi.h
    HINTS $ENV{XILINX_HLS}/include $ENV{XILINX_VITIS}/include
    NO_DEFAULT_PATH
    DOC "Vitis HLS include directory (ap_fixed.h): the testbench's Q8.8 oracle (the C++ model)")
set(_p8_rtl_oracle_flags)
set(_p8_rtl_oracle_src)
if(P8_RTL_HLS_INCLUDE)
    set(_p8_rtl_cfg "${CMAKE_CURRENT_BINARY_DIR}/oracle")
    set(POOL_DATA_TYPE_INCLUDE   "#include \"ap_fixed.h\"")
    set(POOL_HAVE_APFIXED_DEFINE "#define POOL_HAVE_APFIXED")
    set(POOL_DATA_TYPE     "ap_fixed<16,8>")
    set(POOL_ACC_DATA_TYPE "ap_fixed<32,16>")
    set(POOL_DATA_MIN      "-128.0f")
    set(POOL_ACC_MIN       "-32768.0f")
    string(JSON POOL_TILE_C            GET "${_p8_rtl_pjson}" kernels pool tile_c)
    string(JSON POOL_MAX_KH            GET "${_p8_rtl_pjson}" kernels pool max_kh)
    string(JSON POOL_MAX_KW            GET "${_p8_rtl_pjson}" kernels pool max_kw)
    string(JSON POOL_MAX_LINE_BUF_ROWS GET "${_p8_rtl_pjson}" kernels pool max_line_buf_rows)
    string(JSON POOL_MAX_LINE_BUF_COLS GET "${_p8_rtl_pjson}" kernels pool max_line_buf_cols)
    string(JSON POOL_OW_PARALLEL       GET "${_p8_rtl_pjson}" kernels pool ow_parallel)
    configure_file("${P8_RTL_MODEL}/include/Config.h.in" "${_p8_rtl_cfg}/Config.h")
    set(_p8_rtl_oracle_src "${P8_RTL_MODEL}/src/PoolingKernel.cpp")
    set(_p8_rtl_oracle_flags -CFLAGS -DPL_ORACLE -CFLAGS -I${_p8_rtl_cfg}
        -CFLAGS -I${P8_RTL_MODEL}/include -CFLAGS -I${P8_RTL_HLS_INCLUDE}
        -CFLAGS -Wno-unused -CFLAGS -Wno-unknown-pragmas)
    message(STATUS "PoolingKernel8 RTL: Q8.8 oracle = the C++ model (${P8_RTL_HLS_INCLUDE})")
else()
    message(STATUS "PoolingKernel8 RTL: Vitis HLS headers not found — the testbench checks the int8 mode only")
endif()

# ---------------------------------------------------------------------------
# Verilator: lint and the C++ testbench
# ---------------------------------------------------------------------------
find_program(P8_RTL_VERILATOR verilator DOC "Verilator (5.x) for the PoolingKernel8 testbench")
if(P8_RTL_VERILATOR)
    execute_process(COMMAND "${P8_RTL_VERILATOR}" --version
                    OUTPUT_VARIABLE _p8_rtl_vl_version OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "[0-9]+\\.[0-9]+" _p8_rtl_vl_version "${_p8_rtl_vl_version}")
    if(_p8_rtl_vl_version VERSION_LESS 5.0)
        message(WARNING "PoolingKernel8 RTL: Verilator ${_p8_rtl_vl_version} found, the testbench needs 5.x "
                        "— TestPoolI8Rtl disabled")
        unset(P8_RTL_VERILATOR)
    endif()
endif()

if(P8_RTL_VERILATOR AND P8_RTL_HLS_INCLUDE)
    message(STATUS "PoolingKernel8 RTL: Verilator ${_p8_rtl_vl_version} at ${P8_RTL_VERILATOR}")
    cmake_host_system_information(RESULT _p8_rtl_jobs QUERY NUMBER_OF_LOGICAL_CORES)
    set(P8_RTL_VFLAGS -Wall -Wno-DECLFILENAME "${P8_RTL_WAIVERS}" --top-module PoolingKernel8)

    add_custom_target(lint_pool_i8_rtl
        COMMAND "${P8_RTL_VERILATOR}" --lint-only ${P8_RTL_VFLAGS} ${P8_RTL_SOURCES}
        COMMENT "PoolingKernel8 RTL: Verilator lint"
        VERBATIM)

    function(p8_rtl_tb dir opt)
        set(_out "${CMAKE_CURRENT_BINARY_DIR}/${dir}/Vtb")
        add_custom_command(
            OUTPUT "${_out}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${dir}"
            COMMAND "${P8_RTL_VERILATOR}" --cc --exe --build -j ${_p8_rtl_jobs} ${opt}
                    --x-assign unique --x-initial unique ${ARGN} ${_p8_rtl_oracle_flags} ${P8_RTL_VFLAGS}
                    -Mdir "${CMAKE_CURRENT_BINARY_DIR}/${dir}" -o Vtb
                    "${P8_RTL_DIR}/tb/verilator/tb_main.cpp" ${_p8_rtl_oracle_src} ${P8_RTL_SOURCES}
            DEPENDS ${P8_RTL_SOURCES} ${P8_RTL_TB_SOURCES} "${P8_RTL_WAIVERS}" ${_p8_rtl_oracle_src}
                    "${P8_RTL_MODEL}/include/PoolingKernel.h"
            COMMENT "PoolingKernel8 RTL: Verilator testbench -> ${dir}/Vtb"
            VERBATIM)
    endfunction()
    p8_rtl_tb(vl -O3 -CFLAGS -O2 -CFLAGS -std=c++17)
    p8_rtl_tb(vlt -O2 --trace-fst -CFLAGS -O2 -CFLAGS -std=c++17)

    set(P8_RTL_TB "${CMAKE_CURRENT_BINARY_DIR}/vl/Vtb")
    add_custom_target(TestPoolI8Rtl ALL DEPENDS "${P8_RTL_TB}")
    add_custom_target(pool_i8_rtl_tb_fst DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/vlt/Vtb")
    add_custom_target(perf_pool_i8_rtl
        COMMAND "${P8_RTL_TB}" --perf
        DEPENDS "${P8_RTL_TB}"
        COMMENT "PoolingKernel8 RTL: cycle counts (ideal memory)"
        USES_TERMINAL VERBATIM)

    add_test(NAME TestPoolI8Rtl
             COMMAND "${P8_RTL_TB}" --fixtures "${P8_RTL_FIXTURES}" --fixtures8 "${P8_RTL_FIXTURES8}"
                     --random ${P8_RTL_RANDOM_CASES} --seed 1 --timing rand --quiet)
    message(STATUS "PoolingKernel8 RTL: targets TestPoolI8Rtl, lint_pool_i8_rtl, perf_pool_i8_rtl, "
                   "pool_i8_rtl_tb_fst")
else()
    message(STATUS "PoolingKernel8 RTL: Verilator 5.x and the Vitis HLS headers needed — "
                   "TestPoolI8Rtl and lint_pool_i8_rtl disabled")
endif()

# ---------------------------------------------------------------------------
# Vivado: IP packaging, out-of-context synthesis, xsim
# ---------------------------------------------------------------------------
find_program(P8_RTL_VIVADO vivado
    HINTS $ENV{XILINX_VIVADO}/bin
    DOC "Vivado, for packaging the PoolingKernel8 IP")

if(P8_RTL_VIVADO)
    get_filename_component(_p8_rtl_vivado_bin "${P8_RTL_VIVADO}" DIRECTORY)
    set(P8_RTL_IP_DIR "${CMAKE_BINARY_DIR}/rtl_ip")
    set(P8_RTL_IP "${P8_RTL_IP_DIR}/PoolingKernel8_ip")
    set(_p8_rtl_pkg "${CMAKE_CURRENT_BINARY_DIR}/package")
    file(MAKE_DIRECTORY "${P8_RTL_IP_DIR}" "${_p8_rtl_pkg}" "${CMAKE_CURRENT_BINARY_DIR}/synth"
                        "${CMAKE_CURRENT_BINARY_DIR}/xsim")

    add_custom_command(
        OUTPUT "${P8_RTL_IP}/component.xml" "${P8_RTL_IP_DIR}/PoolingKernel8_ip.zip"
        COMMAND "${P8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${P8_RTL_DIR}/syn/package_ip.tcl"
                -tclargs "${P8_RTL_DIR}" "${P8_RTL_DRIVER_ROOT}" "${P8_RTL_PART}"
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${P8_RTL_IP}" "${P8_RTL_IP_DIR}/PoolingKernel8_ip.zip"
        COMMAND "${CMAKE_COMMAND}" -E rename "${_p8_rtl_pkg}/PoolingKernel8_ip" "${P8_RTL_IP}"
        COMMAND "${CMAKE_COMMAND}" -E rename "${_p8_rtl_pkg}/PoolingKernel8_ip.zip"
                "${P8_RTL_IP_DIR}/PoolingKernel8_ip.zip"
        DEPENDS ${P8_RTL_SOURCES} "${P8_RTL_DIR}/syn/package_ip.tcl" "${P8_RTL_DIR}/syn/rtl_files.tcl"
                ${_p8_rtl_driver_files} pool_i8_rtl_driver
        WORKING_DIRECTORY "${_p8_rtl_pkg}"
        COMMENT "PoolingKernel8 RTL: Vivado IP -> ${P8_RTL_IP}"
        VERBATIM)
    add_custom_target(package_pool_i8_rtl DEPENDS "${P8_RTL_IP}/component.xml")

    add_custom_target(synth_pool_i8_rtl
        COMMAND "${P8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${P8_RTL_DIR}/syn/synth_ooc.tcl"
                -tclargs "${P8_RTL_DIR}" ${P8_RTL_PERIOD} "${P8_RTL_PART}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/synth"
        COMMENT "PoolingKernel8 RTL: Vivado OOC synthesis + P&R (${P8_RTL_PART}, ${P8_RTL_PERIOD} ns)"
        USES_TERMINAL VERBATIM)

    add_custom_target(xsim_pool_i8_rtl
        COMMAND "${_p8_rtl_vivado_bin}/xvlog" -sv ${P8_RTL_SOURCES}
        COMMAND "${_p8_rtl_vivado_bin}/xelab" -debug off PoolingKernel8 -s pl8_elab
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/xsim"
        COMMENT "PoolingKernel8 RTL: xvlog / xelab"
        VERBATIM)
    message(STATUS "PoolingKernel8 RTL: Vivado targets package_pool_i8_rtl, synth_pool_i8_rtl, "
                   "xsim_pool_i8_rtl (part ${P8_RTL_PART})")
else()
    message(STATUS "PoolingKernel8 RTL: vivado not found — package_pool_i8_rtl / synth_pool_i8_rtl disabled")
endif()
