import numpy as np
import myutil_india

# Load India tensors
X = np.load("X_India.npy")
Y = np.load("Y_India.npy")


# Generate slices
day_slices, hour_slices = myutil_india.generate_time_slices(
    T=720,
    prior_days=3,
    prior_hours=4,
    interested_clocks=list(range(24)),
    begin=0,
    end=30
)

# Test ONE day sample
ox,  oy = myutil_india.part_data_time_slice(
    day_slices[:1],
    X,
    
    Y
)

print("Day Tensor Shape:", ox.shape)

print("Label Shape:", oy.shape)

# Test ONE hour sample
ox2,  oy2 = myutil_india.part_data_time_slice(
    hour_slices[:1],
    X,
    Y
)

print("\nHour Tensor Shape:", ox2.shape)
print("Label Shape:", oy2.shape)