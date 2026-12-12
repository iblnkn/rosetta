# How a recording ended, published once on the recorder's ~/result topic
# (transient-local), however it was started. Same fields as RecordEpisode's
# result, and the same termination_reason values.
string TERMINATION_STOPPED="stopped"
string TERMINATION_TIMEOUT="timeout"
string TERMINATION_CANCELED="canceled"
string TERMINATION_NODE_DEACTIVATED="node_deactivated"
string TERMINATION_ERROR="error"

string termination_reason        # Why recording ended
string message                   # Detail when something went wrong, or the observation and action topics that recorded nothing; empty otherwise
string bag_path                  # Path to the recorded rosbag
uint32 messages_written          # Total messages captured
