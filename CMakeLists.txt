cmake_minimum_required(VERSION 3.24)
project(tcsar LANGUAGES CXX)

# Host emulation tests (MMA tile emulation especially) are slow unoptimized.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Top-level build: adds each sub-library that is present.
#   cmake -S . -B build                                          # host tests
#   cmake -S . -B build -DTCFFT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
#   cmake -S . -B build -DTCFFT_HIP=ON  -DCMAKE_HIP_ARCHITECTURES=gfx942
enable_testing()
foreach(lib tcfft tceig src/k3_fastconv src/rda_azimuth src/backprojection src/execution)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${lib}/CMakeLists.txt")
    add_subdirectory(${lib})
  endif()
endforeach()
