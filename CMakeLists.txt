cmake_minimum_required(VERSION 3.28)
project(legged CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
enable_testing()
option(LEGGED_TSAN "Build with thread sanitizer" OFF)

include(FetchContent)
foreach(part EXAMPLES TESTS SIMULATE)
  set(MUJOCO_BUILD_${part} OFF CACHE BOOL "" FORCE)
endforeach()
set(MUJOCO_TEST_PYTHON_UTIL OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
macro(legged_fetch name url tag)
  FetchContent_Declare(${name} GIT_REPOSITORY ${url} GIT_TAG ${tag}
                       GIT_SHALLOW TRUE SYSTEM ${ARGN})
endmacro()
legged_fetch(mujoco https://github.com/google-deepmind/mujoco.git 3.3.7)
legged_fetch(catch2 https://github.com/catchorg/Catch2.git v3.7.1)
# Headers only: no CMakeLists.txt at this path, so nothing of Eigen is built.
legged_fetch(eigen https://gitlab.com/libeigen/eigen.git 3.4.0
             SOURCE_SUBDIR headers-only)
FetchContent_MakeAvailable(mujoco catch2 eigen)
# MuJoCo 3.3.7 builds with -Werror and drops a const that newer C libraries
# return from strchr and strstr.
target_compile_options(
  mujoco PRIVATE -Wno-error=incompatible-pointer-types-discards-qualifiers)
include(${catch2_SOURCE_DIR}/extras/Catch.cmake)

add_library(
  legged_core STATIC
  src/backward.cpp src/control.cpp src/dynamics.cpp src/estimate.cpp src/ilqr.cpp src/inekf.cpp
  src/lanes.cpp src/model.cpp src/plant.cpp src/policy.cpp src/record.cpp
  src/run.cpp src/task.cpp)
target_include_directories(legged_core PUBLIC src)
target_include_directories(legged_core SYSTEM PUBLIC ${eigen_SOURCE_DIR})
target_link_libraries(legged_core PUBLIC mujoco)
target_compile_options(legged_core PUBLIC -Wall -Wextra -Werror -Wconversion
                                          -Wsign-conversion -Wshadow
                                          -march=x86-64-v3)
target_compile_definitions(
  legged_core
  PUBLIC EIGEN_INITIALIZE_MATRICES_BY_ZERO
         LEGGED_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
         LEGGED_MENAGERIE_DIR="${CMAKE_SOURCE_DIR}/third_party/mujoco_menagerie")
if(LEGGED_TSAN)
  target_compile_options(legged_core PUBLIC -fsanitize=thread)
  target_link_options(legged_core PUBLIC -fsanitize=thread)
endif()

add_executable(legged src/main.cpp)
target_link_libraries(legged PRIVATE legged_core)

# A hung solver loop must fail the gate, not block it. The closed-loop tests
# run 10 s or more of simulation each.
set(LEGGED_LONG "[consistency],[stand],[trot]")
set(LEGGED_SHORT "~[consistency]~[stand]~[trot]")
file(GLOB LEGGED_TESTS CONFIGURE_DEPENDS tests/*.cpp)
foreach(source IN LISTS LEGGED_TESTS)
  get_filename_component(name ${source} NAME_WE)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE legged_core Catch2::Catch2WithMain)
  catch_discover_tests(${name} TEST_SPEC "${LEGGED_SHORT}"
                       PROPERTIES TIMEOUT 120)
  catch_discover_tests(${name} TEST_SPEC "${LEGGED_LONG}"
                       PROPERTIES TIMEOUT 1800)
endforeach()
