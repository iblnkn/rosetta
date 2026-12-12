# Progress of an episode, published on the manager's ~/status topic while it
# runs, however it was started. Same fields and values as ManageHILEpisode feedback.
string CONTROL_POLICY="policy"
string CONTROL_TELEOP="teleop"
string OUTCOME_SUCCESS="success"
string OUTCOME_FAILURE="failure"
string OUTCOME_UNLABELED="unlabeled"

float64 elapsed_s                   # Seconds since episode start
float64 current_reward              # Latest reward value
string control_source               # Who drives the robot (one of the CONTROL_* constants)
string outcome                      # Task verdict so far (one of the OUTCOME_* constants)
uint32 messages_written             # Messages recorded so far
