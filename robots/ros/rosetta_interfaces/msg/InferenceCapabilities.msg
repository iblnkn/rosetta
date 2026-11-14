# What the model an inference node loaded is and takes, published once on its
# ~/capabilities topic when it configures (reliable, transient-local, depth 1),
# so a policy runner that starts later still reads it.
string description                  # One line for a log: framework, checkpoint, inputs, outputs, chunk size
uint32 observation_frames           # Frames each request should carry, the current one included
uint32 execution_steps              # Rows of each chunk to play (0: unknown)
bool language                       # The model predicts text beside its actions
string[] query_kinds                # The questions it answers (InferenceRequest QUERY_* values)
string contract                     # The contract it was trained on, as YAML; empty without one
