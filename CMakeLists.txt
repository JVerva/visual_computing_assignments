cmake_minimum_required(VERSION 3.16)
project(AURenderer)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(glfw3 REQUIRED)
find_package(OpenCV REQUIRED)

include(FetchContent)

FetchContent_Declare(glad GIT_REPOSITORY https://github.com/Dav1dde/glad.git)
FetchContent_MakeAvailable(glad)

add_executable(calibration src/calibration.cpp src/stb_image.c)

target_compile_definitions(calibration PUBLIC PROJECT_DIR="${CMAKE_SOURCE_DIR}")

target_include_directories(calibration PRIVATE ${glm_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PROJECT_SOURCE_DIR}/include
  glad
)

target_link_libraries(calibration PRIVATE
    ${OpenCV_LIBS}
    glfw
    glad
)


add_executable(feature_tracking src/feature_tracking.cpp src/stb_image.c)

target_compile_definitions(feature_tracking PUBLIC PROJECT_DIR="${CMAKE_SOURCE_DIR}")

target_include_directories(feature_tracking PRIVATE ${glm_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PROJECT_SOURCE_DIR}/include
  glad
)

target_link_libraries(feature_tracking PRIVATE
    ${OpenCV_LIBS}
    glfw
    glad
)

add_executable(benchmark_detectors src/benchmark_detectors.cpp)

target_compile_definitions(benchmark_detectors PUBLIC PROJECT_DIR="${CMAKE_SOURCE_DIR}")

target_include_directories(benchmark_detectors PRIVATE
  ${glm_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(benchmark_detectors PRIVATE
    ${OpenCV_LIBS}
)


add_executable(triangle_render src/triangle_render.cpp)

target_compile_definitions(triangle_render PUBLIC PROJECT_DIR="${CMAKE_SOURCE_DIR}")

target_include_directories(triangle_render PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${PROJECT_SOURCE_DIR}/include
  glad
)

target_link_libraries(triangle_render PRIVATE
    ${OpenCV_LIBS}
    glfw
    glad
)


add_executable(engine src/main.cpp src/stb_image.c)

target_compile_definitions(engine PUBLIC PROJECT_DIR="${CMAKE_SOURCE_DIR}")

target_include_directories(engine PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${PROJECT_SOURCE_DIR}/include
  glad
)

target_link_libraries(engine PRIVATE
    ${OpenCV_LIBS}
    glfw
    glad
)
