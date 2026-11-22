cmake_minimum_required(VERSION 3.24)
project(tcfft LANGUAGES CXX)

# tcfft is header-only. Host tests always build; device tests are opt-in:
#   cmake -B build -DTCFFT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75     # nvcc
#   cmake -B build -DTCFFT_HIP=ON  -DCMAKE_HIP_ARCHITECTURES=gfx942   # ROCm
option(TCFFT_CUDA "Build CUDA device tests" OFF)
option(TCFFT_HIP "Build HIP device tests" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# tccore lives beside tcfft today; override when it moves to its own package.
set(TCCORE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../tccore/include" CACHE PATH "tccore headers")

add_library(tcfft INTERFACE)
target_include_directories(tcfft INTERFACE include ${TCCORE_INCLUDE_DIR})
target_compile_features(tcfft INTERFACE cxx_std_17)

enable_testing()
add_executable(tcfft_host_test tests/host_test.cpp)
target_link_libraries(tcfft_host_test PRIVATE tcfft)
target_compile_options(tcfft_host_test PRIVATE -Wall -Wextra)
add_test(NAME host_accuracy COMMAND tcfft_host_test)
add_executable(tcfft_host_matrix_test tests/host_matrix_test.cpp)
target_link_libraries(tcfft_host_matrix_test PRIVATE tcfft)
target_compile_options(tcfft_host_matrix_test PRIVATE -Wall -Wextra)
add_test(NAME host_matrix_accuracy COMMAND tcfft_host_matrix_test)

if(TCFFT_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  add_executable(tcfft_device_test_cuda tests/device_test.cu)
  target_link_libraries(tcfft_device_test_cuda PRIVATE tcfft)
  add_test(NAME device_accuracy_cuda COMMAND tcfft_device_test_cuda)
endif()

if(TCFFT_HIP)
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 17)
  add_executable(tcfft_device_test_hip tests/device_test.cu)
  set_source_files_properties(tests/device_test.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(tcfft_device_test_hip PRIVATE tcfft)
  add_test(NAME device_accuracy_hip COMMAND tcfft_device_test_hip)
endif()
