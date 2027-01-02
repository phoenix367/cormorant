# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.19)
project(VectorOPKernel8Rtl VERSION 1.0 LANGUAGES C CXX)

# The platform JSONs (AXI_PLATFORM_FILES, AXI_DEFAULT_PLATFORM_JSON): set by the
# top-level project, or here when this kernel is configured on its own.
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake")
include(AxiPlatform)
get_filename_component(V8_RTL_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
enable_testing()

# ---------------------------------------------------------------------------
# VectorOPKernel8 — the 8-bit build's VectorOPKernel (doc/plans/INT8_PLAN.md
# §10.4, doc/kernels/VECTOROP_I8_RTL_KERNEL.md): a copy of the RTL
# VectorOPKernel (kernels/vectorop_rtl: its Q8.8 ops, activation and softmax
# units) with an int8 mode — 16 int8 elements a word, static or offset operands
# pre-shifted onto a common grid, the exact ADD / SUB / MUL, a clamp, rne and
# saturation (int8_spec.vop8) — and a table activation mode (fmt 0x11: int16 in,
# int8 out by a binary search over a 2 KiB table, int8_spec.act8).  Its Q8.8
# modes keep the RTL VectorOPKernel's oracle, the C++ model in
# kernels/vectorop_rtl/model; the int8 and table modes' is tb/verilator/vo8_ref.h.
#
# Targets (each one only when its tool is found):
#   TestVectorOpI8Rtl        Verilator testbench (vl/Vtb); ctest runs the Q8.8
#                            fixtures, the int8 and table-mode fixtures and random cases
#   lint_vectorop_i8_rtl     verilator --lint-only -Wall
#   perf_vectorop_i8_rtl     cycle counts of typical jobs (ideal memory)
#   vectorop_i8_rtl_tb_fst   testbench with FST tracing (vlt/Vtb --trace F.fst)
#   driver_vectorop_i8_rtl   the C driver (scripts/gen_driver.py) -> driver/
#   package_vectorop_i8_rtl  Vivado IP catalog -> <build>/rtl_ip/VectorOPKernel8_ip (+ .zip)
#   synth_vectorop_i8_rtl    Vivado out-of-context synthesis + P&R -> synth/
#   xsim_vectorop_i8_rtl     xvlog / xelab parse and elaboration
# ---------------------------------------------------------------------------

set(V8_RTL_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(V8_RTL_MODEL "${V8_RTL_REPO}/kernels/vectorop_rtl/model")
set(V8_RTL_SOURCES
    rtl/vo8_pkg.sv rtl/vo8_fifo.sv rtl/vo8_rs.sv rtl/vo8_ctrl_s_axi.sv rtl/vo8_burstgen.sv
    rtl/vo8_rd_port.sv rtl/vo8_wr_port.sv rtl/vo8_act_rom.sv rtl/vo8_act.sv
    rtl/vo8_tab.sv rtl/vo8_compute.sv rtl/vo8_smx_rom.sv rtl/vo8_smx.sv rtl/vo8_core.sv rtl/VectorOPKernel8.v)
list(TRANSFORM V8_RTL_SOURCES PREPEND "${V8_RTL_DIR}/")
set(V8_RTL_TB_SOURCES
    "${V8_RTL_DIR}/tb/verilator/tb_main.cpp"
    "${V8_RTL_DIR}/tb/verilator/axi_models.h"
    "${V8_RTL_DIR}/tb/verilator/vo8_ref.h")
set(V8_RTL_WAIVERS "${V8_RTL_DIR}/scripts/lint_waivers.vlt")
set(V8_RTL_FIXTURES "${V8_RTL_REPO}/hw/test_data/vecop_test_data"
    CACHE PATH "VectorOPKernel8: the Q8.8 fixtures (the RTL VectorOPKernel's) for TestVectorOpI8Rtl")
set(V8_RTL_FIXTURES8 "${V8_RTL_REPO}/hw/test_data/vecop_i8_test_data"
    CACHE PATH "VectorOPKernel8: the int8 fixtures (scripts/gen_fixtures.py) for TestVectorOpI8Rtl")
set(V8_RTL_RANDOM_CASES 300 CACHE STRING "TestVectorOpI8Rtl: random cases after the fixtures")
set(V8_RTL_PERIOD 3.333 CACHE STRING "synth_vectorop_i8_rtl: clock period in ns (OOC timing check)")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

file(READ "${AXI_DEFAULT_PLATFORM_JSON}" _v8_rtl_pjson)
string(JSON V8_RTL_PART GET "${_v8_rtl_pjson}" part)
# the packaged IP's configuration: the platform's kernels.vectorop.smx_narrow (the softmax's
# narrow column mode, doc/plans/CONV8_WIDE_PLAN.md §9; absent: off, the KV260's build)
set(V8_RTL_IP_CONFIG)
string(JSON _v8_narrow ERROR_VARIABLE _v8_e GET "${_v8_rtl_pjson}" kernels vectorop smx_narrow)
if(NOT _v8_e AND (_v8_narrow STREQUAL "ON" OR _v8_narrow STREQUAL "true"))
    set(V8_RTL_IP_CONFIG SMX_NARROW=1)
endif()

# ---------------------------------------------------------------------------
# The C driver (scripts/gen_driver.py: the RTL MatmulKernel's generator with
# this kernel's register table, checked against rtl/vo8_ctrl_s_axi.sv by ctest
# VectorOpI8RtlDriver); the generated ROMs (copies of the RTL VectorOPKernel's
# tables) and the int8 fixtures checked current.
# ---------------------------------------------------------------------------
set(V8_RTL_DRIVER_ROOT "${CMAKE_CURRENT_BINARY_DIR}/driver")
set(V8_RTL_DRIVER_SRC "${V8_RTL_DRIVER_ROOT}/VectorOPKernel8_v1_0/src")
set(_v8_rtl_gen "${V8_RTL_DIR}/scripts/gen_driver.py" "${V8_RTL_REPO}/kernels/matmul_rtl/scripts/gen_driver.py")
set(_v8_rtl_driver_files
    "${V8_RTL_DRIVER_SRC}/xvectoropkernel8.c" "${V8_RTL_DRIVER_SRC}/xvectoropkernel8_linux.c"
    "${V8_RTL_DRIVER_SRC}/xvectoropkernel8_sinit.c" "${V8_RTL_DRIVER_SRC}/xvectoropkernel8.h"
    "${V8_RTL_DRIVER_SRC}/xvectoropkernel8_hw.h")
add_custom_command(
    OUTPUT ${_v8_rtl_driver_files}
    COMMAND "${Python3_EXECUTABLE}" "${V8_RTL_DIR}/scripts/gen_driver.py" --out "${V8_RTL_DRIVER_ROOT}"
    DEPENDS ${_v8_rtl_gen}
    COMMENT "VectorOPKernel8 RTL: C driver -> ${V8_RTL_DRIVER_ROOT}"
    VERBATIM)
add_library(vectorop_i8_rtl_driver OBJECT
    "${V8_RTL_DRIVER_SRC}/xvectoropkernel8.c" "${V8_RTL_DRIVER_SRC}/xvectoropkernel8_linux.c")
target_compile_options(vectorop_i8_rtl_driver PRIVATE -Wall -Wextra -Werror)
add_custom_target(driver_vectorop_i8_rtl DEPENDS vectorop_i8_rtl_driver)
add_test(NAME VectorOpI8RtlDriver
         COMMAND "${Python3_EXECUTABLE}" "${V8_RTL_DIR}/scripts/gen_driver.py" --check)
add_test(NAME VectorOpI8RtlActRom
         COMMAND "${Python3_EXECUTABLE}" "${V8_RTL_DIR}/scripts/gen_act_rom.py" --check)
add_test(NAME VectorOpI8RtlSmxRom
         COMMAND "${Python3_EXECUTABLE}" "${V8_RTL_DIR}/scripts/gen_smx_rom.py" --check)
# the int8 fixtures need numpy (int8_spec): the scheduler's venv when it is there
set(_v8_rtl_py "${V8_RTL_REPO}/inference-scheduler/.venv/bin/python")
if(NOT EXISTS "${_v8_rtl_py}")
    set(_v8_rtl_py "${Python3_EXECUTABLE}")
endif()
add_test(NAME VectorOpI8RtlFixtures
         COMMAND "${_v8_rtl_py}" "${V8_RTL_DIR}/scripts/gen_fixtures.py" --out "${V8_RTL_FIXTURES8}" --check)

# ---------------------------------------------------------------------------
# The Q8.8 modes' oracle: the RTL VectorOPKernel's C++ model
# (kernels/vectorop_rtl/model/src/VectorOP.cpp) built with the Vitis HLS headers
# into the testbench (Data_t = ap_fixed<16,8>, as the bitstream).
# ---------------------------------------------------------------------------
find_path(V8_RTL_HLS_INCLUDE NAMES ap_fixed.h hls_burst_maxi.h
    HINTS $ENV{XILINX_HLS}/include $ENV{XILINX_VITIS}/include
    NO_DEFAULT_PATH
    DOC "Vitis HLS include directory (ap_fixed.h): the testbench's Q8.8 oracle (the C++ model)")
set(_v8_rtl_oracle_flags)
set(_v8_rtl_oracle_src)
if(V8_RTL_HLS_INCLUDE)
    set(_v8_rtl_cfg "${CMAKE_CURRENT_BINARY_DIR}/oracle")
    set(VA_DATA_TYPE_INCLUDE "#include \"ap_fixed.h\"")
    set(VA_DATA_TYPE "ap_fixed<16,8>")
    set(VA_DATA_WIDTH_BITS 16)
    configure_file("${V8_RTL_MODEL}/include/Config.h.in" "${_v8_rtl_cfg}/Config.h")
    set(_v8_rtl_oracle_src "${V8_RTL_MODEL}/src/VectorOP.cpp")
    set(_v8_rtl_oracle_flags -CFLAGS -DVO_ORACLE -CFLAGS -I${_v8_rtl_cfg}
        -CFLAGS -I${V8_RTL_MODEL}/include -CFLAGS -I${V8_RTL_HLS_INCLUDE}
        -CFLAGS -Wno-unused -CFLAGS -Wno-unknown-pragmas)
    message(STATUS "VectorOPKernel8 RTL: Q8.8 oracle = the C++ model (${V8_RTL_HLS_INCLUDE})")
    # the RTL VectorOPKernel's exhaustive cases: every Q8.8 input through each
    # activation, after ADD, and through the softmax (no DIV: INT8_PLAN §10.5)
    set(_v8_rtl_ctest_random --random ${V8_RTL_RANDOM_CASES}
        --case "65536 6 1 0 0 0 3 655" --case "65536 6 1 0 0 0 3 32768"
        --case "65536 7 1 0 0 0 3" --case "65536 8 1 0 0 0 3" --case "65536 9 1 0 0 0 3"
        --case "65536 0 1 0 0 4 3" --case "65536 0 1 0 0 6 3"
        --case "2048 10 32 2048 2048 0 3 0 12102203 3859 2048"
        --case "2048 10 32 2048 2048 0 3 0 12102203 3352 2048")
else()
    message(STATUS "VectorOPKernel8 RTL: Vitis HLS headers not found — the testbench checks the fixtures only")
    set(_v8_rtl_ctest_random)
endif()

# ---------------------------------------------------------------------------
# Verilator: lint and the C++ testbench
# ---------------------------------------------------------------------------
find_program(V8_RTL_VERILATOR verilator DOC "Verilator (5.x) for the VectorOPKernel8 testbench")
if(V8_RTL_VERILATOR)
    execute_process(COMMAND "${V8_RTL_VERILATOR}" --version
                    OUTPUT_VARIABLE _v8_rtl_vl_version OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "[0-9]+\\.[0-9]+" _v8_rtl_vl_version "${_v8_rtl_vl_version}")
    if(_v8_rtl_vl_version VERSION_LESS 5.0)
        message(WARNING "VectorOPKernel8 RTL: Verilator ${_v8_rtl_vl_version} found, the testbench needs 5.x "
                        "— TestVectorOpI8Rtl disabled")
        unset(V8_RTL_VERILATOR)
    endif()
endif()

if(V8_RTL_VERILATOR)
    message(STATUS "VectorOPKernel8 RTL: Verilator ${_v8_rtl_vl_version} at ${V8_RTL_VERILATOR}")
    cmake_host_system_information(RESULT _v8_rtl_jobs QUERY NUMBER_OF_LOGICAL_CORES)
    set(V8_RTL_VFLAGS -Wall -Wno-DECLFILENAME "${V8_RTL_WAIVERS}" --top-module VectorOPKernel8)

    add_custom_target(lint_vectorop_i8_rtl
        COMMAND "${V8_RTL_VERILATOR}" --lint-only ${V8_RTL_VFLAGS} ${V8_RTL_SOURCES}
        COMMENT "VectorOPKernel8 RTL: Verilator lint"
        VERBATIM)

    # v8_rtl_tb(<dir> <opt> <extra flags...>) — one Verilator build of the testbench
    function(v8_rtl_tb dir opt)
        set(_out "${CMAKE_CURRENT_BINARY_DIR}/${dir}/Vtb")
        add_custom_command(
            OUTPUT "${_out}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${dir}"
            COMMAND "${V8_RTL_VERILATOR}" --cc --exe --build -j ${_v8_rtl_jobs} ${opt}
                    --x-assign unique --x-initial unique ${ARGN} ${_v8_rtl_oracle_flags} ${V8_RTL_VFLAGS}
                    -Mdir "${CMAKE_CURRENT_BINARY_DIR}/${dir}" -o Vtb
                    "${V8_RTL_DIR}/tb/verilator/tb_main.cpp" ${_v8_rtl_oracle_src} ${V8_RTL_SOURCES}
            DEPENDS ${V8_RTL_SOURCES} ${V8_RTL_TB_SOURCES} "${V8_RTL_WAIVERS}" ${_v8_rtl_oracle_src}
                    "${V8_RTL_MODEL}/include/VectorOP.h"
            COMMENT "VectorOPKernel8 RTL: Verilator testbench -> ${dir}/Vtb"
            VERBATIM)
    endfunction()
    v8_rtl_tb(vl -O3 -CFLAGS -O2 -CFLAGS -std=c++17)
    v8_rtl_tb(vlt -O2 --trace-fst -CFLAGS -O2 -CFLAGS -std=c++17)
    # the card's build (platform kernels.vectorop.smx_narrow): the softmax's narrow column
    # mode (doc/plans/CONV8_WIDE_PLAN.md §9)
    v8_rtl_tb(vln -O3 -GSMX_NARROW=1 -CFLAGS -DTB_SMX_NARROW -CFLAGS -O2 -CFLAGS -std=c++17)

    set(V8_RTL_TB "${CMAKE_CURRENT_BINARY_DIR}/vl/Vtb")
    add_custom_target(TestVectorOpI8Rtl ALL DEPENDS "${V8_RTL_TB}")
    add_custom_target(TestVectorOpI8RtlNarrow ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/vln/Vtb")
    add_custom_target(vectorop_i8_rtl_tb_fst DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/vlt/Vtb")
    add_custom_target(perf_vectorop_i8_rtl
        COMMAND "${V8_RTL_TB}" --perf
        DEPENDS "${V8_RTL_TB}"
        COMMENT "VectorOPKernel8 RTL: cycle counts (ideal memory)"
        USES_TERMINAL VERBATIM)

    add_test(NAME TestVectorOpI8Rtl
             COMMAND "${V8_RTL_TB}" --fixtures "${V8_RTL_FIXTURES}" --fixtures8 "${V8_RTL_FIXTURES8}"
                     ${_v8_rtl_ctest_random} --seed 1 --timing rand --quiet)
    if(_v8_rtl_ctest_random)
        add_test(NAME TestVectorOpI8RtlNarrow
                 COMMAND "${CMAKE_CURRENT_BINARY_DIR}/vln/Vtb" --random ${V8_RTL_RANDOM_CASES}
                         --seed 2 --timing rand --quiet)
    endif()
    message(STATUS "VectorOPKernel8 RTL: targets TestVectorOpI8Rtl, TestVectorOpI8RtlNarrow, lint_vectorop_i8_rtl, "
                   "perf_vectorop_i8_rtl, vectorop_i8_rtl_tb_fst")
else()
    message(STATUS "VectorOPKernel8 RTL: Verilator not found — TestVectorOpI8Rtl and lint_vectorop_i8_rtl disabled "
                   "(sudo apt install verilator)")
endif()

# ---------------------------------------------------------------------------
# Vivado: IP packaging, out-of-context synthesis, xsim
# ---------------------------------------------------------------------------
find_program(V8_RTL_VIVADO vivado
    HINTS $ENV{XILINX_VIVADO}/bin
    DOC "Vivado, for packaging the VectorOPKernel8 IP")

if(V8_RTL_VIVADO)
    get_filename_component(_v8_rtl_vivado_bin "${V8_RTL_VIVADO}" DIRECTORY)
    set(V8_RTL_IP_DIR "${CMAKE_BINARY_DIR}/rtl_ip")
    set(V8_RTL_IP "${V8_RTL_IP_DIR}/VectorOPKernel8_ip")
    set(_v8_rtl_pkg "${CMAKE_CURRENT_BINARY_DIR}/package")
    file(MAKE_DIRECTORY "${V8_RTL_IP_DIR}" "${_v8_rtl_pkg}" "${CMAKE_CURRENT_BINARY_DIR}/synth"
                        "${CMAKE_CURRENT_BINARY_DIR}/xsim")

    add_custom_command(
        OUTPUT "${V8_RTL_IP}/component.xml" "${V8_RTL_IP_DIR}/VectorOPKernel8_ip.zip"
        COMMAND "${V8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${V8_RTL_DIR}/syn/package_ip.tcl"
                -tclargs "${V8_RTL_DIR}" "${V8_RTL_DRIVER_ROOT}" "${V8_RTL_PART}" ${V8_RTL_IP_CONFIG}
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${V8_RTL_IP}" "${V8_RTL_IP_DIR}/VectorOPKernel8_ip.zip"
        COMMAND "${CMAKE_COMMAND}" -E rename "${_v8_rtl_pkg}/VectorOPKernel8_ip" "${V8_RTL_IP}"
        COMMAND "${CMAKE_COMMAND}" -E rename "${_v8_rtl_pkg}/VectorOPKernel8_ip.zip"
                "${V8_RTL_IP_DIR}/VectorOPKernel8_ip.zip"
        DEPENDS ${V8_RTL_SOURCES} "${V8_RTL_DIR}/syn/package_ip.tcl" "${V8_RTL_DIR}/syn/rtl_files.tcl"
                ${_v8_rtl_driver_files} vectorop_i8_rtl_driver
        WORKING_DIRECTORY "${_v8_rtl_pkg}"
        COMMENT "VectorOPKernel8 RTL: Vivado IP -> ${V8_RTL_IP}"
        VERBATIM)
    add_custom_target(package_vectorop_i8_rtl DEPENDS "${V8_RTL_IP}/component.xml")

    add_custom_target(synth_vectorop_i8_rtl
        COMMAND "${V8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${V8_RTL_DIR}/syn/synth_ooc.tcl"
                -tclargs "${V8_RTL_DIR}" ${V8_RTL_PERIOD} "${V8_RTL_PART}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/synth"
        COMMENT "VectorOPKernel8 RTL: Vivado OOC synthesis + P&R (${V8_RTL_PART}, ${V8_RTL_PERIOD} ns)"
        USES_TERMINAL VERBATIM)

    add_custom_target(xsim_vectorop_i8_rtl
        COMMAND "${_v8_rtl_vivado_bin}/xvlog" -sv ${V8_RTL_SOURCES}
        COMMAND "${_v8_rtl_vivado_bin}/xelab" -debug off VectorOPKernel8 -s vo8_elab
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/xsim"
        COMMENT "VectorOPKernel8 RTL: xvlog / xelab"
        VERBATIM)
    message(STATUS "VectorOPKernel8 RTL: Vivado targets package_vectorop_i8_rtl, synth_vectorop_i8_rtl, "
                   "xsim_vectorop_i8_rtl (part ${V8_RTL_PART})")
else()
    message(STATUS "VectorOPKernel8 RTL: vivado not found — package_vectorop_i8_rtl / synth_vectorop_i8_rtl disabled")
endif()
