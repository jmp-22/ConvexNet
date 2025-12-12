"""A module for default settings and hyperparameters."""

# Shape names
DOG = 'dog'
HAND = 'hand'
POT = 'pot'
ROD = 'rod'
SOFA = 'sofa'
BUNNY = 'bunny'
CHAIR = 'chair'
STATUE = 'statue'

MODELS = [DOG, HAND, POT, ROD, SOFA, BUNNY, CHAIR, STATUE]

# Default paths
ORIGNAL_MODELS_DIR = 'original_models'
DATA_DIR = 'preprocessed_data'
CONVEX_MODELS_DIR = 'models'
SPHERENET_MODELS_DIR = 'spherenet_models'

# Default hyperparameters for Convex Primitives model
NUM_CONVEXES = 16  # Number of convex primitives
PLANES_PER_CONVEX = 15  # Number of half-space planes per convex
NUM_ITERATIONS = 2500  # Training iterations
BATCH_SIZE = 8192  # Points per batch
LEARNING_RATE = 3e-3  # Adam optimizer learning rate
PLOT = False  # Whether to plot training curves

# Default hyperparameters for SphereNet model
NUM_SPHERES = 256  # Number of sphere primitives
SPHERENET_LEARNING_RATE = 5e-4  # SphereNet learning rate
SPHERENET_BATCH_SIZE = 32  # SphereNet batch size
SPHERENET_NUM_EPOCHS = 256  # SphereNet training epochs
