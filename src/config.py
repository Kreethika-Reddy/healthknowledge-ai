"""Central settings for HealthKnowledge AI."""

# Retrieval
TOP_K = 4              # passages sent to the LLM
N_CANDIDATES = 20      # candidates fetched before filtering
MAX_PER_TOPIC = 2      # max passages from one MedlinePlus topic
MIN_SCORE = 0.60       # provisional; calibrated on a small sample, re-checked in Phase 10

# Generation
TEMPERATURE = 0.2
NUM_CTX = 4096
MAX_ANSWER_TOKENS = 400

DISCLAIMER = (
    "This is general educational information from MedlinePlus, not medical advice "
    "or a diagnosis. Please talk to a doctor or other healthcare professional about "
    "your own situation."
)