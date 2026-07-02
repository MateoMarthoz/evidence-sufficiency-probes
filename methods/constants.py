LLAMA_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
CLASSIFIER_MODEL_ID = "answerdotai/ModernBERT-base"

MAX_TOKENS = 8192
LLAMA_HIDDEN_DIM = 4096
NUM_LLAMA_LAYERS = 32

LABEL_TO_ID = {"insufficient": 0, "sufficient": 1}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}
