# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.19)
project(RowOpsKernel8Rtl VERSION 1.0 LANGUAGES C CXX)

# The platform JSONs (AXI_PLATFORM_FILES, AXI_DEFAULT_PLATFORM_JSON): set by the
# top-level project, or here when this kernel is configured on its own.
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake")
include(AxiPlatform)
get_filename_component(R8_RTL_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
enable_testing()

# ---------------------------------------------------------------------------
# RowOpsKernel8 in SystemVerilog — the 8-bit configuration's row-ops unit
# (doc/plans/INT8_PLAN.md §10.7, doc/kernels/ROWOPS_I8_RTL_KERNEL.md): a copy
# of the RTL RowOpsKernel (kernels/rowops_rtl, modules ro8_*, top RowOpsKernel8)
# for the 8-bit bitstream, bit for bit inference-scheduler/src/rowops_spec.py.
# It reads the RTL RowOpsKernel's fixtures (hw/test_data/rowops_test_data) and its
# own int8 ones (hw/test_data/rowops_i8_test_data, scripts/gen_fixtures.py: the C
# kind K_I8 of INT8_PLAN §10.10).
#
# Targets (each one only when its tool is found):
#   TestRowOpsI8Rtl          Verilator testbench (vl/Vtb); ctest runs the checked-in
#                          fixtures of both sets (written from the Python specification,
#                          the chain fixtures among them), random cases and random
#                          descriptor chains against the C++ oracle (tb/verilator/rowops_ref.h)
#   lint_rowops_i8_rtl        verilator --lint-only -Wall
#   perf_rowops_i8_rtl        cycle counts of the shipped models' job shapes (ideal memory)
#   rowops_i8_rtl_tb_fst      testbench with FST tracing (vlt/Vtb --trace F.fst)
#   driver_rowops_i8_rtl      the C driver (scripts/gen_driver.py) -> driver/
#   package_rowops_i8_rtl     Vivado IP catalog -> <build>/rtl_ip/RowOpsKernel8_ip (+ .zip)
#   synth_rowops_i8_rtl       Vivado out-of-context synthesis + P&R -> synth/
#   xsim_rowops_i8_rtl        xvlog / xelab parse and elaboration
# ---------------------------------------------------------------------------

set(R8_RTL_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(R8_RTL_SOURCES
    rtl/ro8_pkg.sv rtl/ro8_fifo.sv rtl/ro8_rs.sv rtl/ro8_ctrl_s_axi.sv rtl/ro8_burstgen.sv
    rtl/ro8_rd_port.sv rtl/ro8_wr_port.sv rtl/ro8_rd_arb.sv rtl/ro8_prm_ram.sv rtl/ro8_param.sv rtl/ro8_sig_ram.sv
    rtl/ro8_stream.sv rtl/ro8_rsqrt_ram.sv rtl/ro8_mul32.sv rtl/ro8_norm.sv rtl/ro8_rope.sv rtl/ro8_xpose.sv rtl/ro8_fold.sv rtl/ro8_core.sv rtl/RowOpsKernel8.v)
list(TRANSFORM R8_RTL_SOURCES PREPEND "${R8_RTL_DIR}/")
set(R8_RTL_TB_SOURCES
    "${R8_RTL_DIR}/tb/verilator/tb_main.cpp"
    "${R8_RTL_DIR}/tb/verilator/rowops_ref.h"
    "${R8_RTL_DIR}/tb/verilator/axi_models.h")
set(R8_RTL_WAIVERS "${R8_RTL_DIR}/scripts/lint_waivers.vlt")
set(R8_RTL_FIXTURES "${R8_RTL_REPO}/hw/test_data/rowops_test_data"
    CACHE PATH "RowOpsKernel8 fixtures (manifest.txt + test_NN_*.hex) for TestRowOpsI8Rtl")
set(R8_RTL_FIXTURES8 "${R8_RTL_REPO}/hw/test_data/rowops_i8_test_data"
    CACHE PATH "RowOpsKernel8 int8 fixtures (scripts/gen_fixtures.py) for TestRowOpsI8Rtl")
set(R8_RTL_RANDOM_CASES 300 CACHE STRING "TestRowOpsI8Rtl: random cases after the fixtures")
set(R8_RTL_CHAIN_CASES 300 CACHE STRING "TestRowOpsI8Rtl: random descriptor chains after the random cases")
set(R8_RTL_PERIOD 3.333 CACHE STRING "synth_rowops_i8_rtl: clock period in ns (OOC timing check)")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

file(READ "${AXI_DEFAULT_PLATFORM_JSON}" _r8_rtl_pjson)
string(JSON R8_RTL_PART GET "${_r8_rtl_pjson}" part)

# ---------------------------------------------------------------------------
# The C driver (scripts/gen_driver.py, the RTL MatmulKernel's generator); the
# register table is checked against rtl/ro8_ctrl_s_axi.sv by ctest (RowOpsI8RtlDriver).
# ---------------------------------------------------------------------------
set(R8_RTL_DRIVER_ROOT "${CMAKE_CURRENT_BINARY_DIR}/driver")
set(R8_RTL_DRIVER_SRC "${R8_RTL_DRIVER_ROOT}/RowOpsKernel8_v1_0/src")
set(_r8_rtl_gen "${R8_RTL_DIR}/scripts/gen_driver.py" "${R8_RTL_REPO}/kernels/matmul_rtl/scripts/gen_driver.py")
set(_r8_rtl_driver_files
    "${R8_RTL_DRIVER_SRC}/xrowopskernel8.c" "${R8_RTL_DRIVER_SRC}/xrowopskernel8_linux.c"
    "${R8_RTL_DRIVER_SRC}/xrowopskernel8_sinit.c" "${R8_RTL_DRIVER_SRC}/xrowopskernel8.h"
    "${R8_RTL_DRIVER_SRC}/xrowopskernel8_hw.h")
add_custom_command(
    OUTPUT ${_r8_rtl_driver_files}
    COMMAND "${Python3_EXECUTABLE}" "${R8_RTL_DIR}/scripts/gen_driver.py" --out "${R8_RTL_DRIVER_ROOT}"
    DEPENDS ${_r8_rtl_gen}
    COMMENT "RowOpsKernel8 RTL: C driver -> ${R8_RTL_DRIVER_ROOT}"
    VERBATIM)
add_library(rowops_i8_rtl_driver OBJECT
    "${R8_RTL_DRIVER_SRC}/xrowopskernel8.c" "${R8_RTL_DRIVER_SRC}/xrowopskernel8_linux.c")
target_compile_options(rowops_i8_rtl_driver PRIVATE -Wall -Wextra -Werror)
add_custom_target(driver_rowops_i8_rtl DEPENDS rowops_i8_rtl_driver)
add_test(NAME RowOpsI8RtlDriver
         COMMAND "${Python3_EXECUTABLE}" "${R8_RTL_DIR}/scripts/gen_driver.py" --check)

# The int8 fixtures, written from rowops_spec by scripts/gen_fixtures.py: checked
# current (the spec's numpy needs the scheduler's venv or a numpy install).
find_program(_r8_rtl_venv_py python3 HINTS "${R8_RTL_REPO}/inference-scheduler/.venv/bin" NO_DEFAULT_PATH)
set(_r8_rtl_py "${Python3_EXECUTABLE}")
if(_r8_rtl_venv_py)
    set(_r8_rtl_py "${_r8_rtl_venv_py}")
endif()
add_test(NAME RowOpsI8RtlFixtures
         COMMAND "${_r8_rtl_py}" "${R8_RTL_DIR}/scripts/gen_fixtures.py" --out "${R8_RTL_FIXTURES8}" --check)

# ---------------------------------------------------------------------------
# Verilator: lint and the C++ testbench
# ---------------------------------------------------------------------------
find_program(R8_RTL_VERILATOR verilator DOC "Verilator (5.x) for the RTL RowOpsKernel8 testbench")
if(R8_RTL_VERILATOR)
    execute_process(COMMAND "${R8_RTL_VERILATOR}" --version
                    OUTPUT_VARIABLE _r8_rtl_vl_version OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "[0-9]+\\.[0-9]+" _r8_rtl_vl_version "${_r8_rtl_vl_version}")
    if(_r8_rtl_vl_version VERSION_LESS 5.0)
        message(WARNING "RowOpsKernel8 RTL: Verilator ${_r8_rtl_vl_version} found, the testbench needs 5.x "
                        "— TestRowOpsI8Rtl disabled")
        unset(R8_RTL_VERILATOR)
    endif()
endif()

if(R8_RTL_VERILATOR)
    message(STATUS "RowOpsKernel8 RTL: Verilator ${_r8_rtl_vl_version} at ${R8_RTL_VERILATOR}")
    cmake_host_system_information(RESULT _r8_rtl_jobs QUERY NUMBER_OF_LOGICAL_CORES)
    set(R8_RTL_VFLAGS -Wall -Wno-DECLFILENAME "${R8_RTL_WAIVERS}" --top-module RowOpsKernel8)

    add_custom_target(lint_rowops_i8_rtl
        COMMAND "${R8_RTL_VERILATOR}" --lint-only ${R8_RTL_VFLAGS} ${R8_RTL_SOURCES}
        COMMENT "RowOpsKernel8 RTL: Verilator lint"
        VERBATIM)

    function(r8_rtl_tb dir opt)
        set(_out "${CMAKE_CURRENT_BINARY_DIR}/${dir}/Vtb")
        add_custom_command(
            OUTPUT "${_out}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${dir}"
            COMMAND "${R8_RTL_VERILATOR}" --cc --exe --build -j ${_r8_rtl_jobs} ${opt}
                    --x-assign unique --x-initial unique ${ARGN} ${R8_RTL_VFLAGS}
                    -Mdir "${CMAKE_CURRENT_BINARY_DIR}/${dir}" -o Vtb
                    "${R8_RTL_DIR}/tb/verilator/tb_main.cpp" ${R8_RTL_SOURCES}
            DEPENDS ${R8_RTL_SOURCES} ${R8_RTL_TB_SOURCES} "${R8_RTL_WAIVERS}"
            COMMENT "RowOpsKernel8 RTL: Verilator testbench -> ${dir}/Vtb"
            VERBATIM)
    endfunction()
    r8_rtl_tb(vl -O3 -CFLAGS -O2 -CFLAGS -std=c++17)
    r8_rtl_tb(vlt -O2 --trace-fst -CFLAGS -O2 -CFLAGS -std=c++17)

    set(R8_RTL_TB "${CMAKE_CURRENT_BINARY_DIR}/vl/Vtb")
    add_custom_target(TestRowOpsI8Rtl ALL DEPENDS "${R8_RTL_TB}")
    add_custom_target(rowops_i8_rtl_tb_fst DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/vlt/Vtb")
    add_custom_target(perf_rowops_i8_rtl
        COMMAND "${R8_RTL_TB}" --perf
        DEPENDS "${R8_RTL_TB}"
        COMMENT "RowOpsKernel8 RTL: cycle counts (ideal memory)"
        USES_TERMINAL VERBATIM)

    add_test(NAME TestRowOpsI8Rtl
             COMMAND "${R8_RTL_TB}" --fixtures "${R8_RTL_FIXTURES}" --fixtures "${R8_RTL_FIXTURES8}"
                     --random ${R8_RTL_RANDOM_CASES} --chains ${R8_RTL_CHAIN_CASES} --seed 1 --timing rand --quiet)
    message(STATUS "RowOpsKernel8 RTL: targets TestRowOpsI8Rtl, lint_rowops_i8_rtl, perf_rowops_i8_rtl, rowops_i8_rtl_tb_fst")
else()
    message(STATUS "RowOpsKernel8 RTL: Verilator not found — TestRowOpsI8Rtl and lint_rowops_i8_rtl disabled "
                   "(sudo apt install verilator)")
endif()

# ---------------------------------------------------------------------------
# Vivado: IP packaging, out-of-context synthesis, xsim
# ---------------------------------------------------------------------------
find_program(R8_RTL_VIVADO vivado
    HINTS $ENV{XILINX_VIVADO}/bin
    DOC "Vivado, for packaging the RTL RowOpsKernel8 IP")

if(R8_RTL_VIVADO)
    get_filename_component(_r8_rtl_vivado_bin "${R8_RTL_VIVADO}" DIRECTORY)
    set(R8_RTL_IP_DIR "${CMAKE_BINARY_DIR}/rtl_ip")
    set(R8_RTL_IP "${R8_RTL_IP_DIR}/RowOpsKernel8_ip")
    set(_r8_rtl_pkg "${CMAKE_CURRENT_BINARY_DIR}/package")
    file(MAKE_DIRECTORY "${R8_RTL_IP_DIR}" "${_r8_rtl_pkg}" "${CMAKE_CURRENT_BINARY_DIR}/synth"
                        "${CMAKE_CURRENT_BINARY_DIR}/xsim")

    add_custom_command(
        OUTPUT "${R8_RTL_IP}/component.xml" "${R8_RTL_IP_DIR}/RowOpsKernel8_ip.zip"
        COMMAND "${R8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${R8_RTL_DIR}/syn/package_ip.tcl"
                -tclargs "${R8_RTL_DIR}" "${R8_RTL_DRIVER_ROOT}" "${R8_RTL_PART}"
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${R8_RTL_IP}" "${R8_RTL_IP_DIR}/RowOpsKernel8_ip.zip"
        COMMAND "${CMAKE_COMMAND}" -E rename "${_r8_rtl_pkg}/RowOpsKernel8_ip" "${R8_RTL_IP}"
        COMMAND "${CMAKE_COMMAND}" -E rename "${_r8_rtl_pkg}/RowOpsKernel8_ip.zip"
                "${R8_RTL_IP_DIR}/RowOpsKernel8_ip.zip"
        DEPENDS ${R8_RTL_SOURCES} "${R8_RTL_DIR}/syn/package_ip.tcl" "${R8_RTL_DIR}/syn/rtl_files.tcl"
                ${_r8_rtl_driver_files} rowops_i8_rtl_driver
        WORKING_DIRECTORY "${_r8_rtl_pkg}"
        COMMENT "RowOpsKernel8 RTL: Vivado IP -> ${R8_RTL_IP}"
        VERBATIM)
    add_custom_target(package_rowops_i8_rtl DEPENDS "${R8_RTL_IP}/component.xml")

    add_custom_target(synth_rowops_i8_rtl
        COMMAND "${R8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${R8_RTL_DIR}/syn/synth_ooc.tcl"
                -tclargs "${R8_RTL_DIR}" ${R8_RTL_PERIOD} "${R8_RTL_PART}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/synth"
        COMMENT "RowOpsKernel8 RTL: Vivado OOC synthesis + P&R (${R8_RTL_PART}, ${R8_RTL_PERIOD} ns)"
        USES_TERMINAL VERBATIM)

    # --relax: ro8_norm / ro8_rope / ro8_xpose use a few signals above their declarations,
    # which strict xvlog rejects (Verilator and synthesis accept it)
    add_custom_target(xsim_rowops_i8_rtl
        COMMAND "${_r8_rtl_vivado_bin}/xvlog" --relax -sv ${R8_RTL_SOURCES}
        COMMAND "${_r8_rtl_vivado_bin}/xelab" -relax -debug off RowOpsKernel8 -s ro8_elab
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/xsim"
        COMMENT "RowOpsKernel8 RTL: xvlog / xelab"
        VERBATIM)
    message(STATUS "RowOpsKernel8 RTL: Vivado targets package_rowops_i8_rtl, synth_rowops_i8_rtl, xsim_rowops_i8_rtl "
                   "(part ${R8_RTL_PART})")
else()
    message(STATUS "RowOpsKernel8 RTL: vivado not found — package_rowops_i8_rtl / synth_rowops_i8_rtl disabled")
endif()
