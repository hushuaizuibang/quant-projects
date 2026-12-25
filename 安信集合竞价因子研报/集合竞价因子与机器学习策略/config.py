"""Fixed parameters for the public reconstruction."""
SEED = 42
DAYS = 242
COST = 0.002
CAPITAL = 10_000_000
PARTICIPATION = 0.10
DELAY_MS = 3
FEATURES = [f"F{i:02d}" for i in range(1, 16) if i != 10]
TOPS = (3, 5, 10)
