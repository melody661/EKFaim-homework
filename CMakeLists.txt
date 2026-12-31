cmake_minimum_required(VERSION 3.19)
project(rm_auto_aim_bevy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Threads REQUIRED)

# TalosIpc.hpp uses the simulator's shared-memory protocol directly.
add_library(aim_dependencies INTERFACE)
target_include_directories(aim_dependencies INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/Modules/Bandieraaaa/BevyBridge"
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(aim_dependencies INTERFACE Eigen3::Eigen ${OpenCV_LIBS} Threads::Threads)

add_executable(rm_auto_aim_bevy User/main.cpp User/cmEKF.cpp)
target_link_libraries(rm_auto_aim_bevy PRIVATE aim_dependencies)
target_compile_options(rm_auto_aim_bevy PRIVATE -Wall)

option(BUILD_TESTING "Build tracking regression tests" OFF)
if(BUILD_TESTING)
  enable_testing()
  add_executable(cmekf_tracking_test tests/cmEKF_tracking.cpp)
  target_link_libraries(cmekf_tracking_test PRIVATE aim_dependencies)
  add_test(NAME cmekf_tracking COMMAND cmekf_tracking_test)
endif()
