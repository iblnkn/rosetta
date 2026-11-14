# The actions an inference node predicted for one InferenceRequest, published
# on <inference node>/reply.
string request_id                    # The request_id of the request this answers
uint32 steps                         # Rows in actions
uint32 action_dim                    # Columns in actions
uint32 execution_steps               # Leading rows of actions to play
float32[] actions                    # Robot units, row-major, steps x action_dim
diagnostic_msgs/KeyValue[] language  # Text the model predicted beside its actions, by annotation style (key: LeRobot's subtask, plan, memory); empty unless it predicts language
string error                         # Why the request failed; empty otherwise
