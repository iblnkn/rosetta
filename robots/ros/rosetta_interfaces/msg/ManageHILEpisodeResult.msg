# How an episode ended, published once on the manager's ~/result topic
# (transient-local), however it was started. Same fields as ManageHILEpisode's
# result, and the same termination_reason and outcome values.
string TERMINATION_STOPPED="stopped"
string TERMINATION_TIMEOUT="timeout"
string TERMINATION_REWARD_THRESHOLD="reward_threshold"
string TERMINATION_CANCELED="canceled"
string TERMINATION_NODE_DEACTIVATED="node_deactivated"
string TERMINATION_ERROR="error"
string OUTCOME_SUCCESS="success"
string OUTCOME_FAILURE="failure"
string OUTCOME_UNLABELED="unlabeled"

string termination_reason           # Why the episode ended
string outcome                      # Task verdict
string message                      # Detail when something went wrong, or the recording's as "recorder: ..."; empty otherwise
string bag_path                     # Path to the recorded rosbag
float64 final_reward                # Last reward value at episode end
uint32 messages_written             # Total messages recorded
