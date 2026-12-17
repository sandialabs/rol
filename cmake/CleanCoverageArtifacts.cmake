# CleanCoverageArtifacts
# This script runs at build-time and deletes all *.gcda and *.profraw files in the build directory
if(NOT DEFINED CMAKE_BINARY_DIR)
  message(FATAL_ERROR "CMAKE_BINARY_DIR is not defined")
endif()

file(GLOB_RECURSE GCDA_FILES "${CMAKE_BINARY_DIR}/*.gcda")
file(REMOVE ${GCDA_FILES})

file(GLOB_RECURSE PROFRAW_FILES "${CMAKE_BINARY_DIR}/*.profraw")
file(REMOVE ${PROFRAW_FILES})
