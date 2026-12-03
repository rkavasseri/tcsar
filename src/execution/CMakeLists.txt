# Complete raw-echo -> complex-image host integration. GPU execution is a
# separate milestone; host emulation timings are not hardware performance.
add_library(tcsar_execution INTERFACE)
target_include_directories(tcsar_execution INTERFACE include)
target_link_libraries(tcsar_execution INTERFACE tcsar_k3 tcsar_bp)
target_compile_features(tcsar_execution INTERFACE cxx_std_17)

add_executable(sar_execution_host tools/run_host.cpp)
target_link_libraries(sar_execution_host PRIVATE tcsar_execution)
target_compile_options(sar_execution_host PRIVATE -Wall -Wextra)
add_executable(sar_execution_test tests/host_test.cpp)
target_link_libraries(sar_execution_test PRIVATE tcsar_execution)
target_compile_options(sar_execution_test PRIVATE -Wall -Wextra)
add_test(NAME execution_raw_to_complex COMMAND sar_execution_test)
