cmake_minimum_required(VERSION 3.24)
project(meshgrad VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(MESHGRAD_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(MESHGRAD_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(MESHGRAD_NATIVE_ARCH "Enable native CPU tuning (-mcpu=native / -march=native)" OFF)
option(MESHGRAD_BUILD_TESTS "Build C++ unit tests" ON)

if(MESHGRAD_ENABLE_ASAN AND MESHGRAD_ENABLE_TSAN)
  message(FATAL_ERROR "Cannot enable both ASan and TSan simultaneously.")
endif()

find_package(Threads REQUIRED)

add_library(meshgrad_options INTERFACE)
target_compile_options(meshgrad_options INTERFACE
  -Wall
  -Wextra
  -Wpedantic
  -Wshadow
  -Wconversion
  -Wno-sign-conversion
)

if(MESHGRAD_ENABLE_ASAN)
  target_compile_options(meshgrad_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer -O1)
  target_link_options(meshgrad_options INTERFACE -fsanitize=address,undefined)
elseif(MESHGRAD_ENABLE_TSAN)
  target_compile_options(meshgrad_options INTERFACE -fsanitize=thread -fno-omit-frame-pointer -O1)
  target_link_options(meshgrad_options INTERFACE -fsanitize=thread)
elseif(MESHGRAD_NATIVE_ARCH)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(meshgrad_options INTERFACE -mcpu=native)
  else()
    target_compile_options(meshgrad_options INTERFACE -march=native)
  endif()
endif()

# ---------------------------------------------------------------------------
# Core C++20 collective communication library: miniccl
# ---------------------------------------------------------------------------
add_library(miniccl STATIC
  src/miniccl/shm_transport.cpp
  src/miniccl/collectives.cpp
)
target_include_directories(miniccl PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(miniccl PUBLIC Threads::Threads PRIVATE meshgrad_options)
set_target_properties(miniccl PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# Zero-stall double-buffered AsyncCheckpointer + CRC32/SHA-256 + ETTR
# ---------------------------------------------------------------------------
add_library(meshgrad_ckpt STATIC
  src/checkpoint/async_checkpointer.cpp
)
target_include_directories(meshgrad_ckpt PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(meshgrad_ckpt PUBLIC Threads::Threads PRIVATE meshgrad_options)
set_target_properties(meshgrad_ckpt PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Shared C-ABI bridge library for Python ctypes / FFI (libminiccl_c.dylib / .so)
add_library(miniccl_c SHARED
  src/miniccl/miniccl_c.cpp
)
target_include_directories(miniccl_c PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(miniccl_c PRIVATE miniccl meshgrad_ckpt meshgrad_options)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(MESHGRAD_BUILD_TESTS)
  enable_testing()

  add_executable(test_miniccl tests/test_miniccl.cpp)
  target_link_libraries(test_miniccl PRIVATE miniccl miniccl_c meshgrad_options)
  add_test(NAME test_miniccl COMMAND test_miniccl)

  add_executable(test_checkpointer tests/test_checkpointer.cpp)
  target_link_libraries(test_checkpointer PRIVATE meshgrad_ckpt miniccl_c meshgrad_options)
  add_test(NAME test_checkpointer COMMAND test_checkpointer)
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
option(MESHGRAD_BUILD_BENCHMARKS "Build C++ benchmark executables" ON)
if(MESHGRAD_BUILD_BENCHMARKS)
  add_executable(meshgrad_bench benchmarks/meshgrad_bench.cpp)
  target_link_libraries(meshgrad_bench PRIVATE miniccl meshgrad_ckpt meshgrad_options)
endif()
