# What the model an inference node loaded is and takes, published once on its
# ~/capabilities topic when it configures (reliable, transient-local, depth 1),
# so a policy runner that starts later still reads it.
string framework                    # The rosetta.policy_models name the node loaded the model with
string checkpoint                   # The checkpoint it loaded: a local path or a Hub repo id
string description                  # One line for a log: inputs, outputs, chunk size
uint32 observation_frames           # Frames each request should carry, the current one included
uint32 prediction_steps             # Rows of each chunk (0: unknown)
uint32 execution_steps              # Rows of each chunk to play (0: unknown)
string contract                     # The contract it was trained on, as YAML; empty without one
