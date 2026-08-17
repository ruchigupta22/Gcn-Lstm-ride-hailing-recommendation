import numpy as np
import pandas as pd

demand = pd.read_csv("Demand_matrix.csv")
supply = pd.read_csv("Supply_matrix.csv")
pickup = pd.read_csv("PickupProb_matrix.csv")

print("Demand Shape :", demand.shape)
print("Supply Shape :", supply.shape)
print("Pickup Shape :", pickup.shape)

print("\nDemand Columns:")
print(demand.columns[:5])

demand_values = demand.iloc[:, 1:]
supply_values = supply.iloc[:, 1:]
pickup_values = pickup.iloc[:, 1:]

print(demand_values.shape)
print(supply_values.shape)
print(pickup_values.shape)


tensor= np.stack(
    [demand_values.to_numpy(),
     supply_values.to_numpy(),
     pickup_values.to_numpy()],

     axis =-1
)

print("Tensor Shape:", tensor.shape)

np.save("Sample_input_India.npy",tensor)
print ("Saved Successfully!!")