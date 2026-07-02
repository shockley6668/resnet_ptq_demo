cmake_minimum_required(VERSION 3.10)
project(infer_resnet18)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)

add_executable(infer_resnet18 infer_resnet18.cpp)

target_include_directories(infer_resnet18 PRIVATE
    /usr/include/dnn
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(infer_resnet18
    dnn
    ${OpenCV_LIBS}
)
