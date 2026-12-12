# Progress of a policy run, published on the runner's ~/status topic while it
# runs, however it was started. Same fields as RunPolicy feedback.
uint32 published_actions             # Total actions published so far
uint32 queue_depth                   # Current action queue depth
float64 inference_s                  # Seconds the last inference request took to answer (0 before the first)
diagnostic_msgs/KeyValue[] language  # Text the model last predicted beside its actions, by annotation style (key: LeRobot's subtask, plan, memory); empty unless it predicts language
