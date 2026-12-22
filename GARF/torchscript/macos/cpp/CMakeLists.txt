# GARF TorchScript macOS C++ 예제 (T-019). Apple Silicon arm64, LibTorch 2.8.0·2.9.0·2.14.0·2.15.0 확인.
#   GARF/torchscript/macos/cpp/build_mac.sh <LibTorch 폴더> [빌드 폴더]
#   또는 cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<LibTorch 폴더>/share/cmake
#        cmake --build build -j
#   build/garf_infer_mac garf_ts_mac.pt sample mps
# LibTorch 폴더: 공식 libtorch-macos-arm64-<버전>.zip을 푼 폴더, 또는 같은 버전 torch arm64 wheel의 site-packages/torch
# C++ 표준: LibTorch 2.10 이상은 C++20이 필요하다(헤더가 C++20 기능 사용). 그 전 버전은 C++17. -DGARF_CXX_STANDARD로 지정 가능.
cmake_minimum_required(VERSION 3.18)
project(garf_infer_mac CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_OSX_ARCHITECTURES arm64)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(garf_infer_mac garf_infer_mac.cpp)
target_link_libraries(garf_infer_mac "${TORCH_LIBRARIES}")
if(NOT GARF_CXX_STANDARD)
  if(DEFINED Torch_VERSION AND Torch_VERSION VERSION_GREATER_EQUAL "2.10")
    set(GARF_CXX_STANDARD 20)
  else()
    set(GARF_CXX_STANDARD 17)
  endif()
endif()
message(STATUS "LibTorch ${Torch_VERSION}, C++${GARF_CXX_STANDARD}")
set_property(TARGET garf_infer_mac PROPERTY CXX_STANDARD ${GARF_CXX_STANDARD})
# 실행 파일이 LibTorch dylib를 찾도록 rpath 지정 (DYLD_LIBRARY_PATH 불필요)
set_target_properties(garf_infer_mac PROPERTIES BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib")
