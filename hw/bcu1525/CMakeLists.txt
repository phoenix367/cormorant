# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0
#
# The BCU-1525's command sequencer (rtl/bcu_seq*.sv; doc/plans/BCU1525_SEQ_PLAN.md):
# Verilator lint and testbench.  The card's bitstream targets (build_hw_bcu1525 /
# build_hw_bcu1525_i8) are in the top-level CMakeLists.
#
# Targets (when Verilator 5.x is found):
#   TestBcuSeqRtl   the testbench (tb/), built for both kernel sets: all five lanes
#                   (vl/Vtb, the int16 set) and lane 1 unbuilt (vl_i8/Vtb, the 8-bit set);
#                   ctest runs each on BCU_SEQ_RANDOM_PROGRAMS random programs with
#                   the host's traffic beside them, then the directed tests
#   lint_bcu_seq    verilator --lint-only -Wall, both lane sets: the module and its
#                   block-design wrapper (rtl/bcu_seq_bd.v)

set(BCU_SEQ_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(BCU_SEQ_SOURCES rtl/bcu_seq.sv rtl/bcu_seq_arb.sv rtl/bcu_seq_fetch.sv rtl/bcu_seq_trace.sv)
list(TRANSFORM BCU_SEQ_SOURCES PREPEND "${BCU_SEQ_DIR}/")
set(BCU_SEQ_TB_SOURCES "${BCU_SEQ_DIR}/tb/tb_kernel.sv" "${BCU_SEQ_DIR}/tb/tb_seq.sv")
set(BCU_SEQ_WAIVERS "${BCU_SEQ_DIR}/scripts/lint_waivers.vlt")
set(BCU_SEQ_RANDOM_PROGRAMS 1000 CACHE STRING "TestBcuSeqRtl: random programs before the directed tests")

find_program(BCU_SEQ_VERILATOR verilator DOC "Verilator (5.x) for the BCU-1525 sequencer testbench")
if(BCU_SEQ_VERILATOR)
    execute_process(COMMAND "${BCU_SEQ_VERILATOR}" --version
                    OUTPUT_VARIABLE _bcu_seq_vl OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "[0-9]+\\.[0-9]+" _bcu_seq_vl "${_bcu_seq_vl}")
    if(_bcu_seq_vl VERSION_LESS 5.0)
        message(WARNING "BCU-1525 sequencer: Verilator ${_bcu_seq_vl} found, the testbench needs 5.x "
                        "— TestBcuSeqRtl disabled")
        unset(BCU_SEQ_VERILATOR)
    endif()
endif()

if(BCU_SEQ_VERILATOR)
    cmake_host_system_information(RESULT _bcu_seq_jobs QUERY NUMBER_OF_LOGICAL_CORES)
    set(_bcu_seq_vflags -Wall -Wno-DECLFILENAME "${BCU_SEQ_WAIVERS}")

    # The two lane sets and their LANES masks
    set(_bcu_seq_mask_int16 001F)
    set(_bcu_seq_mask_i8 001D)
    set(_bcu_seq_lint)
    set(_bcu_seq_tbs)
    foreach(_name int16 i8)
        set(_mask ${_bcu_seq_mask_${_name}})
        math(EXPR _lanes "0x${_mask}")
        list(APPEND _bcu_seq_lint
             COMMAND "${BCU_SEQ_VERILATOR}" --lint-only ${_bcu_seq_vflags} --top-module bcu_seq
                     "-GLANES=16'h${_mask}" ${BCU_SEQ_SOURCES}
             COMMAND "${BCU_SEQ_VERILATOR}" --lint-only ${_bcu_seq_vflags} --top-module bcu_seq_bd
                     "-GLANES=${_lanes}" "${BCU_SEQ_DIR}/rtl/bcu_seq_bd.v" ${BCU_SEQ_SOURCES})
        set(_dir "${CMAKE_CURRENT_BINARY_DIR}/vl")
        if(NOT _name STREQUAL "int16")
            set(_dir "${CMAKE_CURRENT_BINARY_DIR}/vl_${_name}")
        endif()
        add_custom_command(
            OUTPUT "${_dir}/Vtb"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${_dir}"
            COMMAND "${BCU_SEQ_VERILATOR}" --cc --exe --build -j ${_bcu_seq_jobs} -O3
                    --x-assign unique --x-initial unique ${_bcu_seq_vflags} --top-module tb_seq
                    "-GLANES=16'h${_mask}" -CFLAGS -O2 -CFLAGS -std=c++17 -CFLAGS -DTB_LANES=0x${_mask}
                    -Mdir "${_dir}" -o Vtb
                    "${BCU_SEQ_DIR}/tb/tb_main.cpp" ${BCU_SEQ_SOURCES} ${BCU_SEQ_TB_SOURCES}
            DEPENDS ${BCU_SEQ_SOURCES} ${BCU_SEQ_TB_SOURCES} "${BCU_SEQ_DIR}/tb/tb_main.cpp" "${BCU_SEQ_WAIVERS}"
            COMMENT "BCU-1525 sequencer: Verilator testbench (${_name} lanes) -> ${_dir}/Vtb"
            VERBATIM)
        list(APPEND _bcu_seq_tbs "${_dir}/Vtb")
        set(_test TestBcuSeqRtl)
        if(NOT _name STREQUAL "int16")
            set(_test TestBcuSeqRtl_${_name})
        endif()
        add_test(NAME ${_test}
                 COMMAND "${_dir}/Vtb" --programs ${BCU_SEQ_RANDOM_PROGRAMS} --seed 1 --quiet)
    endforeach()

    add_custom_target(lint_bcu_seq ${_bcu_seq_lint} COMMENT "BCU-1525 sequencer: Verilator lint" VERBATIM)
    add_custom_target(TestBcuSeqRtl ALL DEPENDS ${_bcu_seq_tbs})
    message(STATUS "BCU-1525 sequencer: targets TestBcuSeqRtl, lint_bcu_seq")
else()
    message(STATUS "BCU-1525 sequencer: Verilator not found — TestBcuSeqRtl and lint_bcu_seq disabled "
                   "(sudo apt install verilator)")
endif()
