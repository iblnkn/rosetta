# A question for the policy a runner is running, published on its ~/query
# topic. The answer comes back on ~/answer with the same query_id. The model
# answers about the robot's current observation, and the robot keeps moving.
# QUERY_VQA asks about the scene. QUERY_NEXT_SUBTASK gives a goal, and the
# answer is the next subtask toward it.
string QUERY_VQA="vqa"
string QUERY_NEXT_SUBTASK="next_subtask"

string query_id                  # Echoed in the answer
string kind                      # One of the QUERY_* constants
string text                      # The question or the goal
