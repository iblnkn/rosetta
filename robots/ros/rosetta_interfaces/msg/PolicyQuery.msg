# A question for the policy a runner is running, published on its ~/query
# topic. The answer comes back on ~/answer with the same query_id. The model
# answers about the robot's current observation, and the robot keeps moving.
# kind is the model's own word for the kind of question, one it lists in its
# capabilities; the runner refuses any other. The QUERY_* constants are the
# kinds LeRobot's models answer: QUERY_VQA asks about the scene, and
# QUERY_NEXT_SUBTASK gives a goal, and the answer is the next subtask toward it.
string QUERY_VQA="vqa"
string QUERY_NEXT_SUBTASK="next_subtask"

string query_id                  # Echoed in the answer
string kind                      # A kind the model answers, such as a QUERY_* constant
string text                      # The question or the goal
