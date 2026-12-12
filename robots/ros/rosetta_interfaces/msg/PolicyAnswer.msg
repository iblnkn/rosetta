# The answer to a PolicyQuery, published on the runner's ~/answer topic.
string query_id                  # The query_id of the question this answers
string answer                    # The model's answer; empty when error is set
string error                     # Why there is no answer (no run in progress, a newer question took its place, the model can't answer); empty otherwise
