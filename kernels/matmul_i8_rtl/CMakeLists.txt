# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.19)
project(MatmulKernel8Rtl VERSION 1.0 LANGUAGES C CXX)

# The platform JSONs (AXI_PLATFORM_FILES, AXI_DEFAULT_PLATFORM_JSON): set by the
# top-level project, or here when this kernel is configured on its own.
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake")
include(AxiPlatform)
get_filename_component(M8_RTL_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
enable_testing()

# ---------------------------------------------------------------------------
# MatmulKernel8 — the 8-bit MatmulKernel of the 8-bit configuration
# (doc/plans/INT8_PLAN.md §10.1): a fork of kernels/matmul_rtl with int8 B,
# int8 (static or blocked) or int16 A, per-column bias and shift, int8 or
# int16 C.  Its reference is inference-scheduler/src/int8_spec.py: the
# fixtures (scripts/gen_fixtures.py) and the testbench's C++ oracle
# (tb/verilator/m8_ref.h).
#
# Targets (each one only when its tool is found):
#   TestMatmulI8Rtl          Verilator testbench (vl/Vtb); ctest runs the
#                            fixtures + 200 random cases
#   lint_matmul_i8_rtl       verilator --lint-only -Wall
#   perf_matmul_i8_rtl       cycle counts of typical shapes (ideal memory)
#   matmul_i8_rtl_tb_fst     testbench with FST tracing (vlt/Vtb --trace F.fst)
#   driver_matmul_i8_rtl     the C driver (scripts/gen_driver.py) -> driver/
#   package_matmul_i8_rtl    Vivado IP catalog -> <build>/rtl_ip/MatmulKernel8_ip (+ .zip)
#   synth_matmul_i8_rtl      Vivado out-of-context synthesis + P&R -> synth/
#   xsim_matmul_i8_rtl       xvlog / xelab parse and elaboration
# ctest: MatmulI8RtlDriver (driver table vs RTL), MatmulI8RtlFixtures (the
# checked-in fixtures are int8_spec's), TestMatmulI8Rtl.
# ---------------------------------------------------------------------------

set(M8_RTL_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(M8_RTL_SOURCES
    rtl/m8_pkg.sv rtl/m8_fifo.sv rtl/m8_rs.sv rtl/m8_gearbox.sv rtl/m8_axi_rd.sv
    rtl/m8_axi_wr.sv rtl/m8_packer.sv rtl/m8_ctrl_s_axi.sv rtl/m8_walker.sv
    rtl/m8_rungen.sv rtl/m8_abuf.sv rtl/m8_awr.sv rtl/m8_xpf.sv rtl/m8_mac.sv
    rtl/m8_lane.sv rtl/m8_drain.sv rtl/m8_core.sv rtl/MatmulKernel8.v)
list(TRANSFORM M8_RTL_SOURCES PREPEND "${M8_RTL_DIR}/")
set(M8_RTL_TB_SOURCES
    "${M8_RTL_DIR}/tb/verilator/tb_main.cpp"
    "${M8_RTL_DIR}/tb/verilator/axi_models.h"
    "${M8_RTL_DIR}/tb/verilator/m8_ref.h")
set(M8_RTL_WAIVERS "${M8_RTL_DIR}/scripts/lint_waivers.vlt")
set(M8_RTL_FIXTURES "${M8_RTL_REPO}/hw/test_data/matmul_i8_test_data"
    CACHE PATH "MatmulKernel8 fixtures (manifest.txt + test_NN_{a,d,b,p,c}.hex) for TestMatmulI8Rtl")
set(M8_RTL_RANDOM_CASES 200 CACHE STRING "TestMatmulI8Rtl: random cases after the fixtures")
set(M8_RTL_PERIOD 3.333 CACHE STRING "synth_matmul_i8_rtl: clock period in ns (OOC timing check)")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

# The FPGA part of the default platform (packaging and OOC synthesis).
file(READ "${AXI_DEFAULT_PLATFORM_JSON}" _m8_rtl_pjson)
string(JSON M8_RTL_PART GET "${_m8_rtl_pjson}" part)

# ---------------------------------------------------------------------------
# The C driver (scripts/gen_driver.py: MatmulKernel's generator with this
# kernel's register table, checked against rtl/m8_ctrl_s_axi.sv), compiled
# here so a broken driver fails the build.
# ---------------------------------------------------------------------------
set(M8_RTL_DRIVER_ROOT "${CMAKE_CURRENT_BINARY_DIR}/driver")
set(M8_RTL_DRIVER_SRC "${M8_RTL_DRIVER_ROOT}/MatmulKernel8_v1_0/src")
set(_m8_rtl_driver_files
    "${M8_RTL_DRIVER_SRC}/xmatmulkernel8.c" "${M8_RTL_DRIVER_SRC}/xmatmulkernel8_linux.c"
    "${M8_RTL_DRIVER_SRC}/xmatmulkernel8_sinit.c" "${M8_RTL_DRIVER_SRC}/xmatmulkernel8.h"
    "${M8_RTL_DRIVER_SRC}/xmatmulkernel8_hw.h")
add_custom_command(
    OUTPUT ${_m8_rtl_driver_files}
    COMMAND "${Python3_EXECUTABLE}" "${M8_RTL_DIR}/scripts/gen_driver.py" --out "${M8_RTL_DRIVER_ROOT}"
    DEPENDS "${M8_RTL_DIR}/scripts/gen_driver.py" "${M8_RTL_DIR}/../matmul_rtl/scripts/gen_driver.py"
    COMMENT "MatmulKernel8 RTL: C driver -> ${M8_RTL_DRIVER_ROOT}"
    VERBATIM)
add_library(matmul_i8_rtl_driver OBJECT
    "${M8_RTL_DRIVER_SRC}/xmatmulkernel8.c" "${M8_RTL_DRIVER_SRC}/xmatmulkernel8_linux.c")
target_compile_options(matmul_i8_rtl_driver PRIVATE -Wall -Wextra -Werror)
add_custom_target(driver_matmul_i8_rtl DEPENDS matmul_i8_rtl_driver)
add_test(NAME MatmulI8RtlDriver
         COMMAND "${Python3_EXECUTABLE}" "${M8_RTL_DIR}/scripts/gen_driver.py" --check)

# The fixtures are the specification's: regenerate them and compare (needs numpy).
execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
                RESULT_VARIABLE _m8_rtl_np OUTPUT_QUIET ERROR_QUIET)
if(_m8_rtl_np EQUAL 0)
    add_test(NAME MatmulI8RtlFixtures
             COMMAND "${Python3_EXECUTABLE}" "${M8_RTL_DIR}/scripts/gen_fixtures.py"
                     --out "${M8_RTL_FIXTURES}" --check)
endif()

# ---------------------------------------------------------------------------
# Verilator: lint and the C++ testbench
# ---------------------------------------------------------------------------
find_program(M8_RTL_VERILATOR verilator DOC "Verilator (5.x) for the MatmulKernel8 testbench")
if(M8_RTL_VERILATOR)
    execute_process(COMMAND "${M8_RTL_VERILATOR}" --version
                    OUTPUT_VARIABLE _m8_rtl_vl_version OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "[0-9]+\\.[0-9]+" _m8_rtl_vl_version "${_m8_rtl_vl_version}")
    if(_m8_rtl_vl_version VERSION_LESS 5.0)
        message(WARNING "MatmulKernel8 RTL: Verilator ${_m8_rtl_vl_version} found, the testbench needs 5.x "
                        "— TestMatmulI8Rtl disabled")
        unset(M8_RTL_VERILATOR)
    endif()
endif()

if(M8_RTL_VERILATOR)
    message(STATUS "MatmulKernel8 RTL: Verilator ${_m8_rtl_vl_version} at ${M8_RTL_VERILATOR}")
    cmake_host_system_information(RESULT _m8_rtl_jobs QUERY NUMBER_OF_LOGICAL_CORES)
    set(M8_RTL_VFLAGS -Wall -Wno-DECLFILENAME "${M8_RTL_WAIVERS}" --top-module MatmulKernel8)

    add_custom_target(lint_matmul_i8_rtl
        COMMAND "${M8_RTL_VERILATOR}" --lint-only ${M8_RTL_VFLAGS} ${M8_RTL_SOURCES}
        COMMENT "MatmulKernel8 RTL: Verilator lint"
        VERBATIM)

    # m8_rtl_tb(<dir> <opt> <extra flags...>) — one Verilator build of the testbench
    function(m8_rtl_tb dir opt)
        set(_out "${CMAKE_CURRENT_BINARY_DIR}/${dir}/Vtb")
        add_custom_command(
            OUTPUT "${_out}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${dir}"
            COMMAND "${M8_RTL_VERILATOR}" --cc --exe --build -j ${_m8_rtl_jobs} ${opt}
                    --x-assign unique --x-initial unique ${ARGN} ${M8_RTL_VFLAGS}
                    -Mdir "${CMAKE_CURRENT_BINARY_DIR}/${dir}" -o Vtb
                    "${M8_RTL_DIR}/tb/verilator/tb_main.cpp" ${M8_RTL_SOURCES}
            DEPENDS ${M8_RTL_SOURCES} ${M8_RTL_TB_SOURCES} "${M8_RTL_WAIVERS}"
            COMMENT "MatmulKernel8 RTL: Verilator testbench -> ${dir}/Vtb"
            VERBATIM)
    endfunction()
    m8_rtl_tb(vl -O3 -CFLAGS "-O2 -std=c++17")
    m8_rtl_tb(vlt -O2 --trace-fst -CFLAGS "-O2 -std=c++17")

    set(M8_RTL_TB "${CMAKE_CURRENT_BINARY_DIR}/vl/Vtb")
    add_custom_target(TestMatmulI8Rtl ALL DEPENDS "${M8_RTL_TB}")
    add_custom_target(matmul_i8_rtl_tb_fst DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/vlt/Vtb")
    add_custom_target(perf_matmul_i8_rtl
        COMMAND "${M8_RTL_TB}" --perf
        DEPENDS "${M8_RTL_TB}"
        COMMENT "MatmulKernel8 RTL: cycle counts (ideal memory)"
        USES_TERMINAL VERBATIM)

    add_test(NAME TestMatmulI8Rtl
             COMMAND "${M8_RTL_TB}" --fixtures "${M8_RTL_FIXTURES}"
                     --random ${M8_RTL_RANDOM_CASES} --seed 1 --timing rand --quiet)
    message(STATUS "MatmulKernel8 RTL: targets TestMatmulI8Rtl, lint_matmul_i8_rtl, perf_matmul_i8_rtl, "
                   "matmul_i8_rtl_tb_fst")
else()
    message(STATUS "MatmulKernel8 RTL: Verilator not found — TestMatmulI8Rtl and lint_matmul_i8_rtl disabled "
                   "(sudo apt install verilator)")
endif()

# ---------------------------------------------------------------------------
# Vivado: IP packaging, out-of-context synthesis, xsim
# ---------------------------------------------------------------------------
find_program(M8_RTL_VIVADO vivado
    HINTS $ENV{XILINX_VIVADO}/bin
    DOC "Vivado, for packaging the MatmulKernel8 IP")

if(M8_RTL_VIVADO)
    get_filename_component(_m8_rtl_vivado_bin "${M8_RTL_VIVADO}" DIRECTORY)
    # Outside <build>/kernels on purpose, as MatmulKernel's IP (the hardware
    # builds scan their IP repositories whole).
    set(M8_RTL_IP_DIR "${CMAKE_BINARY_DIR}/rtl_ip")
    set(M8_RTL_IP "${M8_RTL_IP_DIR}/MatmulKernel8_ip")
    file(MAKE_DIRECTORY "${M8_RTL_IP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/synth"
                        "${CMAKE_CURRENT_BINARY_DIR}/xsim")

    add_custom_command(
        OUTPUT "${M8_RTL_IP}/component.xml" "${M8_RTL_IP_DIR}/MatmulKernel8_ip.zip"
        COMMAND "${M8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${M8_RTL_DIR}/syn/package_ip.tcl"
                -tclargs "${M8_RTL_DIR}" "${M8_RTL_DRIVER_ROOT}" "${M8_RTL_PART}"
        DEPENDS ${M8_RTL_SOURCES} "${M8_RTL_DIR}/syn/package_ip.tcl" "${M8_RTL_DIR}/syn/rtl_files.tcl"
                ${_m8_rtl_driver_files} matmul_i8_rtl_driver
        WORKING_DIRECTORY "${M8_RTL_IP_DIR}"
        COMMENT "MatmulKernel8 RTL: Vivado IP -> ${M8_RTL_IP}"
        VERBATIM)
    add_custom_target(package_matmul_i8_rtl DEPENDS "${M8_RTL_IP}/component.xml")

    add_custom_target(synth_matmul_i8_rtl
        COMMAND "${M8_RTL_VIVADO}" -mode batch -nojournal -nolog
                -source "${M8_RTL_DIR}/syn/synth_ooc.tcl"
                -tclargs "${M8_RTL_DIR}" ${M8_RTL_PERIOD} "${M8_RTL_PART}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/synth"
        COMMENT "MatmulKernel8 RTL: Vivado OOC synthesis + P&R (${M8_RTL_PART}, ${M8_RTL_PERIOD} ns)"
        USES_TERMINAL VERBATIM)

    add_custom_target(xsim_matmul_i8_rtl
        COMMAND "${_m8_rtl_vivado_bin}/xvlog" -sv ${M8_RTL_SOURCES}
        COMMAND "${_m8_rtl_vivado_bin}/xelab" -debug off MatmulKernel8 -s m8_elab
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/xsim"
        COMMENT "MatmulKernel8 RTL: xvlog / xelab"
        VERBATIM)
    message(STATUS "MatmulKernel8 RTL: Vivado targets package_matmul_i8_rtl, synth_matmul_i8_rtl, "
                   "xsim_matmul_i8_rtl (part ${M8_RTL_PART})")
else()
    message(STATUS "MatmulKernel8 RTL: vivado not found — package_matmul_i8_rtl / synth_matmul_i8_rtl disabled")
endif()
