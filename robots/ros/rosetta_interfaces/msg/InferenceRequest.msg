# One observation for an inference node to predict actions from, published
# by a policy runner on <inference node>/request. The reply comes back on
# <inference node>/reply with the same request_id.
#
# Features are keyed by the contract's keys (observation.state,
# observation.images.<camera>, ...). Images are HWC with the encoding their
# dtype and channel count give (mono8, rgb8 or rgba8 for uint8; 32FC1 for a
# float32 depth map in metres). Vectors are flattened one after another,
# vector_sizes[i] values for vector_keys[i].
#
# A request with query_kind asks the model a question about the observation
# instead of asking for actions: the reply has no actions, and its language
# carries the answer under query_kind. The kinds are the model's own, listed
# in its InferenceCapabilities query_kinds (PolicyQuery names LeRobot's).

builtin_interfaces/Time stamp    # When the runner sent it, on the runner's ROS clock
string session_id                # The run this request belongs to; a new one resets the model's state
string request_id                # Echoed in the reply
string task                      # Task
string query_kind                # The kind of question, one the model lists; empty on an ordinary request
string query_text                # The question; empty on an ordinary request

string[] image_keys              # Feature name of each image, in order
sensor_msgs/Image[] images       # One per image key

string[] vector_keys             # Feature name of each vector, in order
uint32[] vector_sizes            # Length of each vector
float32[] vector_values          # Every vector, concatenated

# The plan the robot is still playing, for a model that continues it rather
# than starting over (real-time chunking). Empty when its queue is empty.
string plan_reply_id             # The request_id of the reply whose actions are queued
uint32 plan_played               # Rows of that reply already played
uint32 plan_rows                 # Rows still queued
float32[] plan_remaining         # Those rows, robot units, row-major, plan_rows x action_dim
uint32 plan_delay                # Rows that will have played before the reply to this request lands
