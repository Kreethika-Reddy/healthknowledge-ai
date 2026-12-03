"""Central settings for HealthKnowledge AI."""

# Retrieval
TOP_K = 4              # passages sent to the LLM
N_CANDIDATES = 20      # candidates fetched before filtering
MAX_PER_TOPIC = 2      # max passages from one MedlinePlus topic
MIN_SCORE = 0.70       # provisional; calibrated on a small sample, re-checked in Phase 10
DROP_MISATTRIBUTED = True   # drop cited sentences that a different retrieved page supports better
# Generation
TEMPERATURE = 0.2
NUM_CTX = 4096
MAX_ANSWER_TOKENS = 250
REQUIRE_CITATIONS = True   # answers with no valid [n] citation are not shown
APPEND_URGENT = True   # add the cited page's emergency sentence if the answer drops it
DISCLAIMER = (
    "This is general educational information from MedlinePlus, not medical advice "
    "or a diagnosis. Please talk to a doctor or other healthcare professional about "
    "your own situation."
)