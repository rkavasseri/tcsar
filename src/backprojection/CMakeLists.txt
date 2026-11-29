# K8 gather back-projection.
add_library(tcsar_bp INTERFACE)
target_include_directories(tcsar_bp INTERFACE include ${CMAKE_CURRENT_SOURCE_DIR}/../../tccore/include)
target_compile_features(tcsar_bp INTERFACE cxx_std_17)

add_executable(bp_host_test tests/host_test.cpp)
target_link_libraries(bp_host_test PRIVATE tcsar_bp)
target_compile_options(bp_host_test PRIVATE -Wall -Wextra)
add_test(NAME bp_host_accuracy COMMAND bp_host_test)
