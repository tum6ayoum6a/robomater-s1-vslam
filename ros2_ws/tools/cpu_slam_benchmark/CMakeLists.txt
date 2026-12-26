cmake_minimum_required(VERSION 3.16)
project(cpu_slam_benchmark LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
find_package(fbow REQUIRED)
# Installed stella exports the legacy bare name; bind it to the 4.6 vendor build.
if(NOT TARGET fbow)
    add_library(fbow ALIAS fbow::fbow)
endif()
find_package(stella_vslam REQUIRED)
add_executable(bench_stella runner.cc)
target_compile_definitions(bench_stella PRIVATE BENCH_STELLA)
target_link_libraries(bench_stella PRIVATE stella_vslam::stella_vslam ${OpenCV_LIBS})
target_compile_options(bench_stella PRIVATE -O3)

if(ORB_SOURCE)
    find_package(Pangolin REQUIRED)
    find_package(Eigen3 REQUIRED)
    add_executable(bench_orb3 runner.cc)
    target_include_directories(bench_orb3 PRIVATE ${ORB_SOURCE}/include
        ${ORB_SOURCE}/include/CameraModels ${ORB_SOURCE}
        ${ORB_SOURCE}/Thirdparty/Sophus ${EIGEN3_INCLUDE_DIRS} ${Pangolin_INCLUDE_DIRS})
    target_link_libraries(bench_orb3 PRIVATE ${ORB_SOURCE}/lib/libORB_SLAM3.so
        ${OpenCV_LIBS} ${Pangolin_LIBRARIES})
    # Match upstream Eigen alignment/ISA settings across the library boundary.
    set_property(TARGET bench_orb3 PROPERTY CXX_STANDARD 11)
    target_compile_options(bench_orb3 PRIVATE -O3 -march=native)
endif()
