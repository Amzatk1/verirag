import random
import numpy as np
import torch

def set_seed(seed: int = 42):
    """
    Sets the random seed for reproducibility across random, numpy, and torch.
    
    Args:
        seed: The seed value to use. Defaults to 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensure deterministic behavior in some operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to: {seed}")
