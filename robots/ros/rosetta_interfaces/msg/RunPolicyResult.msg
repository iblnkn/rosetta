# How a policy run ended, published once on the runner's ~/result topic
# (transient-local), however it was started. Same fields as RunPolicy's result;
# the same termination_reason values.
string TERMINATION_COMPLETED="completed"
string TERMINATION_TIMEOUT="timeout"
string TERMINATION_CANCELED="canceled"
string TERMINATION_NODE_DEACTIVATED="node_deactivated"
string TERMINATION_ERROR="error"

string termination_reason        # Why the run ended
string message                   # Detail when something went wrong; empty otherwise
uint32 published_actions         # Actions the run published, 0 when it published none
