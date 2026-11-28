# Fused RDA azimuth stage (RCMC + azimuth filter + IFFT).
add_library(tcsar_rda INTERFACE)
target_include_directories(tcsar_rda INTERFACE include)
target_link_libraries(tcsar_rda INTERFACE tcfft)

add_executable(rda_host_test tests/host_test.cpp)
target_include_directories(rda_host_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../tcfft/tests)
target_link_libraries(rda_host_test PRIVATE tcsar_rda)
target_compile_options(rda_host_test PRIVATE -Wall -Wextra)
add_test(NAME rda_host_accuracy COMMAND rda_host_test)
