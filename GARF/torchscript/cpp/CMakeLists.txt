# GARF TorchScript C++ 예제 (T-018). Windows x64 MSVC Release 예:
#   cmake -S . -B build -A x64 -DCMAKE_PREFIX_PATH=C:/libtorch            (LibTorch 2.8.0 + cu128)
#   cmake --build build --config Release
#   build\Release\garf_infer.exe garf_ts.pt sample cuda
# CPU 전용 LibTorch면 -DGARF_FORCE_TORCH_CUDA=OFF
cmake_minimum_required(VERSION 3.18)
project(garf_infer CXX)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(garf_infer garf_infer.cpp)
target_link_libraries(garf_infer "${TORCH_LIBRARIES}")
set_property(TARGET garf_infer PROPERTY CXX_STANDARD 17)

if(MSVC)
  # CUDA용 LibTorch에서 torch_cuda.dll이 링크에서 빠져 CUDA를 찾지 못하는 경우를 막음
  option(GARF_FORCE_TORCH_CUDA "Force-link torch_cuda on MSVC" ON)
  if(GARF_FORCE_TORCH_CUDA)
    target_link_options(garf_infer PRIVATE "/INCLUDE:?warp_size@cuda@at@@YAHXZ")
  endif()
  target_compile_options(garf_infer PRIVATE /utf-8)
  # 실행 파일 옆에 LibTorch DLL 복사
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET garf_infer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:garf_infer>)
endif()
