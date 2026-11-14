cmake_minimum_required(VERSION 3.14)
project(rosetta_interfaces)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(action_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

# Generate interfaces
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/ManageHILEpisode.action"
  "action/RecordEpisode.action"
  "action/RunPolicy.action"
  "msg/InferenceCapabilities.msg"
  "msg/InferenceReply.msg"
  "msg/InferenceRequest.msg"
  "msg/ManageHILEpisodeResult.msg"
  "msg/ManageHILEpisodeStatus.msg"
  "msg/PolicyAnswer.msg"
  "msg/PolicyQuery.msg"
  "msg/RecordEpisodeResult.msg"
  "msg/RecordEpisodeStatus.msg"
  "msg/RunPolicyResult.msg"
  "msg/RunPolicyStatus.msg"
  "srv/LabelEpisode.srv"
  "srv/StartHILEpisode.srv"
  "srv/StartRecording.srv"
  "srv/StartPolicy.srv"
  DEPENDENCIES action_msgs builtin_interfaces diagnostic_msgs sensor_msgs
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # Interface definitions carry no license header, and there is no C++ to lint.
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
