# Windows 예:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=C:/libtorch -A x64
#   cmake --build build --config Release
#   build\Release\rpf_infer.exe rpf_bite.pt sample cuda
cmake_minimum_required(VERSION 3.18)
project(rpf_infer CXX)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(rpf_infer rpf_infer.cpp)
target_link_libraries(rpf_infer "${TORCH_LIBRARIES}")
set_property(TARGET rpf_infer PROPERTY CXX_STANDARD 17)

if(MSVC)
  # CUDA용 libtorch에서 torch_cuda.dll이 링크에서 빠져 CUDA를 못 찾는 경우를 막음 (CPU용 libtorch면 OFF)
  option(RPF_FORCE_TORCH_CUDA "Force-link torch_cuda on MSVC" ON)
  if(RPF_FORCE_TORCH_CUDA)
    target_link_options(rpf_infer PRIVATE "/INCLUDE:?warp_size@cuda@at@@YAHXZ")
  endif()
  # 실행 파일 옆에 libtorch DLL 복사
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET rpf_infer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:rpf_infer>)
endif()
