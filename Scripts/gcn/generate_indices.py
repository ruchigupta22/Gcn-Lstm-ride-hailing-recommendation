import numpy as np

X = np.load("X_india.npy")

T = len(X)

prior_days = 3
prior_hours = 4

day_indices = []
hour_indices = []
target_indices = []

for t in range(prior_days*24, T):

    # previous same hour of previous days
    day_idx = [
        t-72,
        t-48,
        t-24
    ]

    # previous hours
    hour_idx = [
        t-4,
        t-3,
        t-2,
        t-1
    ]

    day_indices.append(day_idx)
    hour_indices.append(hour_idx)
    target_indices.append(t)

print("Number of samples:", len(day_indices))

print("\nFirst sample:")
print("Day :", day_indices[0])
print("Hour:", hour_indices[0])
print("Target:", target_indices[0])

print("\nLast sample:")
print("Day :", day_indices[-1])
print("Hour:", hour_indices[-1])
print("Target:", target_indices[-1])