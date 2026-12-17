
# drl/config.py

# Environment
LAYOUT = "smallClassic"
MAX_STEPS = 1000
SEED = 42

# Learning
LEARNING_RATE = 0.0001
GAMMA = 0.99
BATCH_SIZE = 64

# DQN variants (rewards are scaled only in the Bellman target)
DOUBLE_DQN = True
REWARD_SCALE = 0.01

# Experience Replay
BUFFER_SIZE = 50000
WARMUP_STEPS = 1000

# Exploration
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 50000

# Training
EPISODES = 2000
TRAIN_FREQUENCY = 4
TARGET_UPDATE_INTERVAL = 1000  # Optimizer updates

# Logging
LOG_INTERVAL = 10
SAVE_INTERVAL = 100
LATEST_SAVE_INTERVAL = 25  # Full replay-buffer checkpoint
CHECKPOINT_DIR = "checkpoints"

# Hardware
DEVICE = None

# Validation
VALIDATION_INTERVAL = 100
VALIDATION_EPISODES = 100
VALIDATION_SEED = 1000000

# State Encoder
ENCODER_VERSION = 2