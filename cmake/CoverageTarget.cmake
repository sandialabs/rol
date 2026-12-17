macro(create_coverage_target)
    add_library(CoverageInterface INTERFACE)

    target_compile_options(CoverageInterface INTERFACE "$<$<AND:$<BOOL:${ROL_TEST_COVERAGE}>,$<CXX_COMPILER_ID:GNU>>:--coverage>")
    target_link_options(CoverageInterface INTERFACE "$<$<AND:$<BOOL:${ROL_TEST_COVERAGE}>,$<CXX_COMPILER_ID:GNU>>:--coverage>")

    target_compile_options(CoverageInterface INTERFACE "$<$<AND:$<BOOL:${ROL_TEST_COVERAGE}>,$<CXX_COMPILER_ID:Clang>>:-fprofile-instr-generate;-fcoverage-mapping>")
    target_link_options(CoverageInterface INTERFACE "$<$<AND:$<BOOL:${ROL_TEST_COVERAGE}>,$<CXX_COMPILER_ID:Clang>>:-fprofile-instr-generate>")

    add_custom_target(clean_coverage_artifacts
        COMMAND ${CMAKE_COMMAND} -P "${PROJECT_SOURCE_DIR}/cmake/CleanCoverageArtifacts.cmake"
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
        COMMENT "Deleting all coverage artifacts")

endmacro(create_coverage_target)