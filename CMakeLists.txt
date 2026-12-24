cmake_minimum_required(VERSION 3.8)
project(fast_lio)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_definitions(-DROOT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/\")

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fexceptions")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Preserve the inherited optimization and flag precedence; CMake supplies C++17.
set(CMAKE_CXX_FLAGS "-O3 -pthread -fexceptions")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

message("Current CPU archtecture: ${CMAKE_SYSTEM_PROCESSOR}")

set(UWFL2_MP_PROC_NUM "" CACHE STRING
  "OpenMP workers for scan correspondence; empty keeps the architecture default")
if("${UWFL2_MP_PROC_NUM}" STREQUAL "")
  include(ProcessorCount)
  ProcessorCount(N)
  message("Processer number:  ${N}")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)")
    if(N GREATER 4)
      set(UWFL2_EFFECTIVE_MP_PROC_NUM 3)
    elseif(N GREATER 3)
      set(UWFL2_EFFECTIVE_MP_PROC_NUM 2)
    else()
      set(UWFL2_EFFECTIVE_MP_PROC_NUM 1)
    endif()
  else()
    if(N GREATER 3)
      set(UWFL2_EFFECTIVE_MP_PROC_NUM 2)
    else()
      set(UWFL2_EFFECTIVE_MP_PROC_NUM 1)
    endif()
  endif()
else()
  if(NOT UWFL2_MP_PROC_NUM MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "UWFL2_MP_PROC_NUM must be a positive integer")
  endif()
  set(UWFL2_EFFECTIVE_MP_PROC_NUM ${UWFL2_MP_PROC_NUM})
endif()
if(UWFL2_EFFECTIVE_MP_PROC_NUM GREATER 1)
  add_definitions(-DMP_EN)
endif()
add_definitions(-DMP_PROC_NUM=${UWFL2_EFFECTIVE_MP_PROC_NUM})
message("OpenMP correspondence workers: ${UWFL2_EFFECTIVE_MP_PROC_NUM}")

# thesis/sup-visual: tight camera update needs the cloned pose in the filter state (27 -> 33).
# OFF (default) = his 27-state filter, unchanged.
option(UWFL_TIGHT "Add the cloned camera-frame pose to the state (tight visual update)" OFF)
if(UWFL_TIGHT)
  add_compile_definitions(UWFL_HAS_CLONE_STATE)
  message(STATUS "UWFL_TIGHT: 33-state filter with clone (tight visual update available)")
endif()
find_package(OpenMP QUIET)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}   ${OpenMP_C_FLAGS}")

# ROS dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(cv_bridge REQUIRED)   # thesis/sup-visual
find_package(OpenCV REQUIRED)      # thesis/sup-visual
find_package(rosidl_default_generators REQUIRED)

set(dependencies
  ament_index_cpp
  rclcpp
  geometry_msgs
  nav_msgs
  diagnostic_msgs
  sensor_msgs
  std_msgs
  std_srvs
  visualization_msgs
  tf2_ros
  pcl_conversions
  cv_bridge
)

# Thirdparty libraries
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io kdtree filters)
# Import the public library without loading distro-specific private targets.
find_path(GTSAM_INCLUDE_DIR NAMES gtsam/config.h REQUIRED)
find_library(GTSAM_LIBRARY NAMES gtsam REQUIRED)
file(STRINGS "${GTSAM_INCLUDE_DIR}/gtsam/config.h" gtsam_version_lines
  REGEX "^#define GTSAM_VERSION_(MAJOR|MINOR|PATCH) [0-9]+$")
foreach(component MAJOR MINOR PATCH)
  unset(gtsam_version_${component})
  foreach(line IN LISTS gtsam_version_lines)
    if(line MATCHES "^#define GTSAM_VERSION_${component} ([0-9]+)$")
      set(gtsam_version_${component} "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  if(NOT DEFINED gtsam_version_${component})
    message(FATAL_ERROR "Cannot read GTSAM ${component} version from gtsam/config.h")
  endif()
endforeach()
set(gtsam_version "${gtsam_version_MAJOR}.${gtsam_version_MINOR}.${gtsam_version_PATCH}")
if(gtsam_version VERSION_LESS "4.2")
  message(FATAL_ERROR "GTSAM 4.2 or newer is required (found ${gtsam_version})")
endif()
add_library(gtsam UNKNOWN IMPORTED)
set_target_properties(gtsam PROPERTIES IMPORTED_LOCATION "${GTSAM_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${GTSAM_INCLUDE_DIR}")
message(STATUS "GTSAM ${gtsam_version}: ${GTSAM_LIBRARY}")
find_package(yaml-cpp REQUIRED)

message(Eigen: ${EIGEN3_INCLUDE_DIR})
message(STATUS "PCL: ${PCL_INCLUDE_DIRS}")

set(msg_files
  "msg/Pose6D.msg"
)

rosidl_generate_interfaces(${PROJECT_NAME}
  ${msg_files}
  DEPENDENCIES geometry_msgs
)
ament_export_dependencies(rosidl_default_runtime)

# Keep upstream pristine and apply the reviewed fix to a build-directory copy.
find_program(UWFL2_PATCH_EXECUTABLE patch REQUIRED)
set(UWFL2_IKDTREE_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/patched_include")
set(UWFL2_IKDTREE_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/ikdtree-deterministic-ties.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${UWFL2_IKDTREE_PATCH}")
foreach(file ikd_Tree.h ikd_Tree.cpp)
  configure_file("include/ikd-Tree/${file}"
    "${UWFL2_IKDTREE_INCLUDE}/ikd-Tree/${file}" COPYONLY)
endforeach()
execute_process(
  COMMAND "${UWFL2_PATCH_EXECUTABLE}" --batch --forward --fuzz=0 -p1 -i "${UWFL2_IKDTREE_PATCH}"
  WORKING_DIRECTORY "${UWFL2_IKDTREE_INCLUDE}"
  RESULT_VARIABLE UWFL2_IKDTREE_PATCH_RESULT
  OUTPUT_VARIABLE UWFL2_IKDTREE_PATCH_OUTPUT
  ERROR_VARIABLE UWFL2_IKDTREE_PATCH_ERROR
)
if(NOT UWFL2_IKDTREE_PATCH_RESULT EQUAL 0)
  message(FATAL_ERROR "Cannot apply ikd-tree tie fix: ${UWFL2_IKDTREE_PATCH_OUTPUT}${UWFL2_IKDTREE_PATCH_ERROR}")
endif()
set(UWFL2_IKDTREE_SNAPSHOT_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/ikdtree-safe-snapshot.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${UWFL2_IKDTREE_SNAPSHOT_PATCH}")
execute_process(
  COMMAND "${UWFL2_PATCH_EXECUTABLE}" --batch --forward --fuzz=0 -p1 -i "${UWFL2_IKDTREE_SNAPSHOT_PATCH}"
  WORKING_DIRECTORY "${UWFL2_IKDTREE_INCLUDE}"
  RESULT_VARIABLE UWFL2_IKDTREE_SNAPSHOT_RESULT
  OUTPUT_VARIABLE UWFL2_IKDTREE_SNAPSHOT_OUTPUT
  ERROR_VARIABLE UWFL2_IKDTREE_SNAPSHOT_ERROR
)
if(NOT UWFL2_IKDTREE_SNAPSHOT_RESULT EQUAL 0)
  message(FATAL_ERROR "Cannot apply ikd-tree snapshot fix: ${UWFL2_IKDTREE_SNAPSHOT_OUTPUT}${UWFL2_IKDTREE_SNAPSHOT_ERROR}")
endif()
# All translation units must use the same patched inline heap comparator.
include_directories(BEFORE "${UWFL2_IKDTREE_INCLUDE}")
add_library(uwfl2_ikdtree "${UWFL2_IKDTREE_INCLUDE}/ikd-Tree/ikd_Tree.cpp")
target_include_directories(uwfl2_ikdtree PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
)
target_link_libraries(uwfl2_ikdtree PUBLIC ${PCL_LIBRARIES})

add_library(uwfl2_loop_closure
  src/loop_closure/config_profile.cpp
  src/loop_closure/loop_closure_manager.cpp
  src/loop_closure/latest_scan_registration.cpp
  src/loop_closure/pose_graph.cpp
  src/loop_closure/shadow_map.cpp
  src/loop_closure/std_detector.cpp
)
target_include_directories(uwfl2_loop_closure PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(uwfl2_loop_closure PUBLIC Eigen3::Eigen gtsam yaml-cpp uwfl2_ikdtree ${PCL_LIBRARIES})

add_executable(fastlio_mapping src/main.cpp src/laserMapping.cpp src/preprocess.cpp
  src/auxiliary_sensor_fusion.cpp src/IMU_Processing.cpp src/mapping_input_buffers.cpp
  src/accelerometer_bias_observer.cpp)
target_include_directories(fastlio_mapping PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(fastlio_mapping ${PCL_LIBRARIES} Eigen3::Eigen uwfl2_loop_closure ${OpenCV_LIBRARIES})

list(APPEND EOL_LIST "foxy" "galactic" "eloquent" "dashing" "crystal")

if($ENV{ROS_DISTRO} IN_LIST EOL_LIST)
  # Interface type support for older ROS distros
  rosidl_target_interfaces(fastlio_mapping
    ${PROJECT_NAME} "rosidl_typesupport_cpp")
else()
  rosidl_get_typesupport_target(cpp_typesupport_target
    ${PROJECT_NAME} "rosidl_typesupport_cpp")
  target_link_libraries(fastlio_mapping ${cpp_typesupport_target})
endif()

ament_target_dependencies(fastlio_mapping ${dependencies})

# ---------------- Install --------------- #
install(TARGETS fastlio_mapping uwfl2_loop_closure uwfl2_ikdtree
  RUNTIME DESTINATION lib/${PROJECT_NAME}
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)

install(
  DIRECTORY config launch rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
