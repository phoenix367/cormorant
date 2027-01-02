# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.19)
project(ConvKernel8Rtl VERSION 1.0 LANGUAGES C CXX)

list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake")
include(AxiPlatform)
get_filename_component(C8_RTL_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
enable_testing()

# ---------------------------------------------------------------------------
# ConvKernel8 — the 8-bit ConvKernel of the 8-bit configuration
# (doc/plans/INT8_PLAN.md §10.3): a fork of kernels/conv_rtl at 1024 MAC/cycle (§11.10)
# with int8 weights (or int16 ones as two int8 planes, §11.5), int8 (static or
# blocked) or int16 x widened as it loads,
# 40-bit accumulators, per-channel {bias, shift} records, int8 or int16 y.
# Its reference is inference-scheduler/src/int8_spec.py: the fixtures
# (scripts/gen_fixtures.py) and the testbench's C++ oracle (tb/verilator/cv8_ref.h).
#
# Targets (each one only when its tool is found):
#   TestConvI8Rtl          Verilator testbench (vl/Vtb); ctest runs the fixtures
#                          + C8_RTL_RANDOM_CASES random jobs
#   TestConvI8RtlWide      the same of the wide configuration C8_RTL_WIDE (vlw/Vtb;
#                          doc/plans/CONV8_WIDE_PLAN.md: the BCU-1525's kernel)
#   conv_i8_rtl_dsp_check  cv8_mac_chain's behavioural model against the DSP48E2
#                          unisim model (ctest ConvI8RtlDsp, with Vivado's data directory)
#   lint_conv_i8_rtl       verilator --lint-only -Wall (both configurations)
#   perf_conv_i8_rtl       cycle counts of the ConvKernel benchmarks (ideal memory)
#   conv_i8_rtl_tb_fst     testbench with FST tracing (vlt/Vtb --trace F.fst)
#   driver_conv_i8_rtl     the C driver (scripts/gen_driver.py) -> driver/
#   package_conv_i8_rtl    Vivado IP catalog -> <build>/rtl_ip/ConvKernel8_ip (+ .zip)
#   synth_conv_i8_rtl      Vivado out-of-context synthesis + P&R -> synth/
#   xsim_conv_i8_rtl       xvlog / xelab parse and elaboration
# ctest: ConvI8RtlDriver, ConvI8RtlFixtures (the checked-in fixtures are
# int8_spec's), TestConvI8Rtl, TestConvI8RtlWide, ConvI8RtlDsp.
# ---------------------------------------------------------------------------

set(C8_RTL_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(C8_RTL_SOURCES
    rtl/cv8_pkg.sv rtl/cv8_fifo.sv rtl/cv8_lutram.sv rtl/cv8_div.sv rtl/cv8_ctrl_s_axi.sv
    rtl/cv8_mac_chain.sv rtl/cv8_engine.sv rtl/cv8_xload.sv rtl/cv8_patch.sv rtl/cv8_wload.sv
    rtl/cv8_bias.sv rtl/cv8_drain.sv rtl/cv8_ywriter.sv rtl/cv8_rdn.sv
    rtl/cv8_core.sv rtl/ConvKernel8.v)
list(TRANSFORM C8_RTL_SOURCES PREPEND "${C8_RTL_DIR}/")
set(C8_RTL_TB_SOURCES
    "${C8_RTL_DIR}/tb/verilator/tb_main.cpp"
    "${C8_RTL_DIR}/tb/verilator/axi_models.h"
    "${C8_RTL_DIR}/tb/verilator/cv8_ref.h")
set(C8_RTL_WAIVERS "${C8_RTL_DIR}/scripts/lint_waivers.vlt")
set(C8_RTL_FIXTURES "${C8_RTL_REPO}/hw/test_data/conv_i8_test_data"
    CACHE PATH "ConvKernel8 fixtures (manifest.txt + test_NN_{x,d,w,b,y}.hex) for TestConvI8Rtl")
set(C8_RTL_RANDOM_CASES 200 CACHE STRING "TestConvI8Rtl: random jobs after the fixtures")
# the wide configuration's parameters (cv8_core's XB, NPIX; the defaults are the KV260's)
set(C8_RTL_WIDE "-GXB=64 -GNPIX=4 -GPBANK=1 -GCBAL=1" CACHE STRING "TestConvI8RtlWide: Verilator -G overrides of the wide configuration")
separate_arguments(_c8_rtl_wide_g UNIX_COMMAND "${C8_RTL_WIDE}")
set(C8_RTL_PERIOD 3.333 CACHE STRING "synth_conv_i8_rtl: clock period in ns (OOC timing check)")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

file(READ "${AXI_DEFAULT_PLATFORM_JSON}" _c8_rtl_pjson)
string(JSON C8_RTL_PART GET "${_c8_rtl_pjson}" part)
# the packaged IP's configuration: the platform's kernels.conv xb / npix / pbank / cbal
# (doc/plans/CONV8_WIDE_PLAN.md §3; absent, the KV260's 16 / 2 / false / false, the RTL's defaults)
set(C8_RTL_IP_CONFIG)
foreach(_k xb npix pbank cbal)
    string(JSON _v ERROR_VARIABLE _e GET "${_c8_rtl_pjson}" kernels conv ${_k})
    if(NOT _e)
        string(TOUPPER "${_k}" _K)
        if(_v STREQUAL "ON" OR _v STREQUAL "true")
            set(_v 1)
        elseif(_v STREQUAL "OFF" OR _v STREQUAL "false")
            set(_v 0)
        endif()
        list(APPEND C8_RTL_IP_CONFIG "${_K}=${_v}")
    endif()
endforeach()

# ---------------------------------------------------------------------------
# The C driver (scripts/gen_driver.py), compiled so a broken driver fails the build
# ---------------------------------------------------------------------------
set(C8_RTL_DRIVER_ROOT "${CMAKE_CURRENT_BINARY_DIR}/driver")
set(C8_RTL_DRIVER_SRC "${C8_RTL_DRIVER_ROOT}/ConvKernel8_v1_0/src")
set(_c8_rtl_driver_files
    "${C8_RTL_DRIVER_SRC}/xconvkernel8.c" "${C8_RTL_DRIVER_SRC}/xconvkernel8_linux.c"
    "${C8_RTL_DRIVER_SRC}/xconvkernel8_sinit.c" "${C8_RTL_DRIVER_SRC}/xconvkernel8.h"
    "${C8_RTL_DRIVER_SRC}/xconvkernel8_hw.h")
add_custom_command(
    OUTPUT ${_c8_rtl_driver_files}
    COMMAND "${Python3_EXECUTABLE}" "${C8_RTL_DIR}/scripts/gen_driver.py" --out "${C8_RTL_DRIVER_ROOT}"
    DEPENDS "${C8_RTL_DIR}/scripts/gen_driver.py" "${C8_RTL_DIR}/../matmul_rtl/scripts/gen_driver.py"
    COMMENT "ConvKernel8 RTL: C driver -> ${C8_RTL_DRIVER_ROOT}"
    VERBATIM)
add_library(conv_i8_rtl_driver OBJECT
    "${C8_RTL_DRIVER_SRC}/xconvkernel8.c" "${C8_RTL_DRIVER_SRC}/xconvkernel8_linux.c")
target_compile_options(conv_i8_rtl_driver PRIVATE -Wall -Wextra -Werror)
add_custom_target(driver_conv_i8_rtl DEPENDS conv_i8_rtl_driver)
add_test(NAME ConvI8RtlDriver
         COMMAND "${Python3_EXECUTABLE}" "${C8_RTL_DIR}/scripts/gen_driver.py" --check)

execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
                RESULT_VARIABLE _c8_rtl_np OUTPUT_QUIET ERROR_QUIET)
if(_c8_rtl_np EQUAL 0)
    add_test(NAME ConvI8RtlFixtures
             COMMAND "${Python3_EXECUTABLE}" "${C8_RTL_DIR}/scripts/gen_fixtures.py"
                     --out "${C8_RTL_FIXTURES}" --check)
endif()

# ---------------------------------------------------------------------------
# Verilator: lint, the testbench, the DSP check
# ---------------------------------------------------------------------------
find_program(C8_RTL_VERILATOR verilator DOC "Verilator (5.x) for the ConvKernel8 testbench")
if(C8_RTL_VERILATOR)
    execute_process(COMMAND "${C8_RTL_VERILATOR}" --version
                    OUTPUT_VARIABLE _c8_rtl_vl_version OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "[0-9]+\\.[0-9]+" _c8_rtl_vl_version "${_c8_rtl_vl_version}")
    if(_c8_rtl_vl_version VERSION_LESS 5.0)
        message(WARNING "ConvKernel8 RTL: Verilator ${_c8_rtl_vl_version} found, the testbench needs 5.x "
                        "— TestConvI8Rtl disabled")
        unset(C8_RTL_VERILATOR)
    endif()
endif()

if(C8_RTL_VERILATOR)
    message(STATUS "ConvKernel8 RTL: Verilator ${_c8_rtl_vl_version} at ${C8_RTL_VERILATOR}")
    cmake_host_system_information(RESULT _c8_rtl_jobs QUERY NUMBER_OF_LOGICAL_CORES)
    set(C8_RTL_VFLAGS -Wall -Wno-DECLFILENAME "${C8_RTL_WAIVERS}" --top-module ConvKernel8)

    add_custom_target(lint_conv_i8_rtl
        COMMAND "${C8_RTL_VERILATOR}" --lint-only ${C8_RTL_VFLAGS} ${C8_RTL_SOURCES}
        COMMAND "${C8_RTL_VERILATOR}" --lint-only ${C8_RTL_VFLAGS} ${_c8_rtl_wide_g} ${C8_RTL_SOURCES}
        COMMENT "ConvKernel8 RTL: Verilator lint (default and wide configurations)"
        VERBATIM)

    function(c8_rtl_tb dir opt)
        set(_out "${CMAKE_CURRENT_BINARY_DIR}/${dir}/Vtb")
        add_custom_command(
            OUTPUT "${_out}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${dir}"
            COMMAND "${C8_RTL_VERILATOR}" --cc --exe --build -j ${_c8_rtl_jobs} ${opt}
                    --x-assign unique --x-initial unique ${ARGN} ${C8_RTL_VFLAGS}
                    -Mdir "${CMAKE_CURRENT_BINARY_DIR}/${dir}" -o Vtb
                    "${C8_RTL_DIR}/tb/verilator/tb_main.cpp" ${C8_RTL_SOURCES}
            DEPENDS ${C8_RTL_SOURCES} ${C8_RTL_TB_SOURCES} "${C8_RTL_WAIVERS}"
            COMMENT "ConvKernel8 RTL: Verilator testbench -> ${dir}/Vtb"
            VERBATIM)
    endfunction()
    c8_rtl_tb(vl -O3 -CFLAGS "-O2 -std=c++17")
    c8_rtl_tb(vlt -O2 --trace-fst -CFLAGS "-O2 -std=c++17")
    c8_rtl_tb(vlw -O3 -CFLAGS "-O2 -std=c++17" ${_c8_rtl_wide_g})

    set(C8_RTL_TB "${CMAKE_CURRENT_BINARY_DIR}/vl/Vtb")
    add_custom_target(TestConvI8Rtl ALL DEPENDS "${C8_RTL_TB}")
    add_custom_target(TestConvI8RtlWide ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/vlw/Vtb")
    add_custom_target(conv_i8_rtl_tb_fst DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/vlt/Vtb")
    add_custom_target(perf_conv_i8_rtl
        COMMAND "${C8_RTL_TB}" --perf
        DEPENDS "${C8_RTL_TB}"
        COMMENT "ConvKernel8 RTL: cycle counts (ideal memory)"
        USES_TERMINAL VERBATIM)
    add_test(NAME TestConvI8Rtl
             COMMAND "${C8_RTL_TB}" --fixtures "${C8_RTL_FIXTURES}"
                     --random ${C8_RTL_RANDOM_CASES} --seed 1 --timing rand --quiet)
    add_test(NAME TestConvI8RtlWide
             COMMAND "${CMAKE_CURRENT_BINARY_DIR}/vlw/Vtb" --fixtures "${C8_RTL_FIXTURES}"
                     --random ${C8_RTL_RANDOM_CASES} --seed 1 --timing rand --quiet)

    # cv8_mac_chain's behavioural model (what the testbench simulates) against
    # Vivado's DSP48E2 model (what the hardware is), every cycle
    find_file(C8_RTL_UNISIM_DSP DSP48E2.v
        HINTS $ENV{XILINX_VIVADO}/data/verilog/src/unisims
        NO_DEFAULT_PATH DOC "Vivado's DSP48E2 unisim model, for the ConvI8RtlDsp check")
    if(C8_RTL_UNISIM_DSP)
        get_filename_component(_c8_rtl_glbl "${C8_RTL_UNISIM_DSP}/../../glbl.v" ABSOLUTE)
        set(_c8_rtl_dsp "${CMAKE_CURRENT_BINARY_DIR}/dsp")
        add_custom_command(
            OUTPUT "${_c8_rtl_dsp}/Vdsp"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${_c8_rtl_dsp}"
            COMMAND "${Python3_EXECUTABLE}" "${C8_RTL_DIR}/scripts/vl_unisim.py"
                    "${C8_RTL_UNISIM_DSP}" "${_c8_rtl_dsp}/DSP48E2_vl.v"
            COMMAND "${C8_RTL_VERILATOR}" --cc --exe --build -j ${_c8_rtl_jobs} -O2 --no-timing
                    -Wno-fatal -Wno-lint -Wno-style -DCV_UNISIM_DSP --top-module dsp_check
                    -Mdir "${_c8_rtl_dsp}" -o Vdsp "${C8_RTL_DIR}/tb/verilator/dsp_check.cpp"
                    "${_c8_rtl_glbl}" "${_c8_rtl_dsp}/DSP48E2_vl.v" "${C8_RTL_DIR}/rtl/cv8_pkg.sv"
                    "${C8_RTL_DIR}/rtl/cv8_mac_chain.sv" "${C8_RTL_DIR}/tb/verilator/dsp_check.sv"
            DEPENDS "${C8_RTL_DIR}/rtl/cv8_mac_chain.sv" "${C8_RTL_DIR}/rtl/cv8_pkg.sv"
                    "${C8_RTL_DIR}/tb/verilator/dsp_check.sv" "${C8_RTL_DIR}/tb/verilator/dsp_check.cpp"
                    "${C8_RTL_DIR}/scripts/vl_unisim.py"
            COMMENT "ConvKernel8 RTL: cv8_mac_chain vs the DSP48E2 model -> dsp/Vdsp"
            VERBATIM)
        add_custom_target(conv_i8_rtl_dsp_check ALL DEPENDS "${_c8_rtl_dsp}/Vdsp")
        add_test(NAME ConvI8RtlDsp COMMAND "${_c8_rtl_dsp}/Vdsp")
        set(_c8_rtl_dsp_msg ", ConvI8RtlDsp")
    endif()
    message(STATUS "ConvKernel8 RTL: targets TestConvI8Rtl, lint_conv_i8_rtl, perf_conv_i8_rtl, "
                   "conv_i8_rtl_tb_fst${_c8_rtl_dsp_msg}")
else()
    message(STATUS "ConvKernel8 RTL: Verilator not found — TestConvI8Rtl and lint_conv_i8_rtl disabled "
                   "(sudo apt install verilator)")
endif()

# ---------------------------------------------------------------------------
# Vivado: IP packaging, out-of-context synthesis, xsim
# ---------------------------------------------------------------------------
find_program(C8_RTL_VIVADO vivado
    HINTS $ENV{XILINX_VIVADO}/bin
    DOC "Vivado, for packaging the ConvKernel8 IP")

if(C8_RTL_VIVADO)
    get_filename_component(_c8_rtl_vivado_bin "${C8_RTL_VIVADO}" DIRECTORY)
    set(C8_RTL_IP_DIR "${CMAKE_BINARY_DIR}/rtl_ip")
    set(C8_RTL_IP "${C8_RTL_IP_DIR}/ConvKernel8_ip")
    set(_c8_rtl_pkg "${CMAKE_CURRENT_BINARY_DIR}/package")
    file(MAKE_DIRECTORY "${C8_RTL_IP_DIR}" "${_c8_rtl_pkg}" "${CMAKE_CURRENT_BINARY_DIR}/synth"
                        "${CMAKE_CURRENT_BINARY_DIR}/xsim")
    add_custom_command(
        OUTPUT "${C8_RTL_IP}/component.xml" "${C8_RTL_IP_DIR}/ConvKernel8_ip.zip"
        COMMAND "${C8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${C8_RTL_DIR}/syn/package_ip.tcl"
                -tclargs "${C8_RTL_DIR}" "${C8_RTL_DRIVER_ROOT}" "${C8_RTL_PART}" ${C8_RTL_IP_CONFIG}
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${C8_RTL_IP}" "${C8_RTL_IP_DIR}/ConvKernel8_ip.zip"
        COMMAND "${CMAKE_COMMAND}" -E rename "${_c8_rtl_pkg}/ConvKernel8_ip" "${C8_RTL_IP}"
        COMMAND "${CMAKE_COMMAND}" -E rename "${_c8_rtl_pkg}/ConvKernel8_ip.zip"
                "${C8_RTL_IP_DIR}/ConvKernel8_ip.zip"
        DEPENDS ${C8_RTL_SOURCES} "${C8_RTL_DIR}/syn/package_ip.tcl" "${C8_RTL_DIR}/syn/rtl_files.tcl"
                "${AXI_DEFAULT_PLATFORM_JSON}" ${_c8_rtl_driver_files} conv_i8_rtl_driver
        WORKING_DIRECTORY "${_c8_rtl_pkg}"
        COMMENT "ConvKernel8 RTL: Vivado IP -> ${C8_RTL_IP}"
        VERBATIM)
    add_custom_target(package_conv_i8_rtl DEPENDS "${C8_RTL_IP}/component.xml")

    add_custom_target(synth_conv_i8_rtl
        COMMAND "${C8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${C8_RTL_DIR}/syn/synth_ooc.tcl"
                -tclargs "${C8_RTL_DIR}" ${C8_RTL_PERIOD} "${C8_RTL_PART}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/synth"
        COMMENT "ConvKernel8 RTL: Vivado OOC synthesis + P&R (${C8_RTL_PART}, ${C8_RTL_PERIOD} ns)"
        USES_TERMINAL VERBATIM)

    # the MAC chains instantiate DSP48E2: elaborated against unisims_ver (+ glbl)
    add_custom_target(xsim_conv_i8_rtl
        COMMAND "${_c8_rtl_vivado_bin}/xvlog" -sv ${C8_RTL_SOURCES}
        COMMAND "${_c8_rtl_vivado_bin}/xvlog" "${_c8_rtl_vivado_bin}/../data/verilog/src/glbl.v"
        COMMAND "${_c8_rtl_vivado_bin}/xelab" -debug off --timescale 1ns/1ps -L unisims_ver ConvKernel8 glbl -s cv8_elab
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/xsim"
        COMMENT "ConvKernel8 RTL: xvlog / xelab"
        VERBATIM)
    message(STATUS "ConvKernel8 RTL: Vivado targets package_conv_i8_rtl, synth_conv_i8_rtl, "
                   "xsim_conv_i8_rtl (part ${C8_RTL_PART})")
else()
    message(STATUS "ConvKernel8 RTL: vivado not found — package_conv_i8_rtl / synth_conv_i8_rtl disabled")
endif()
