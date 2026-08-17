import numpy as np

#load tensor
india_tensor = np.load("Sample_input_india.npy")
print ("Original Tensor: ", india_tensor.shape)

# input
x= india_tensor[:-1]

#target: next timestep pickup probability
y= india_tensor[1:,:,2]


print("Input Shape :", x.shape)
print("Target Shape :", y.shape)


print("="*70)
print("PROOF OF X AND Y")
print("="*70)
for region in [0,1]:
    print("\nRegion", region+1)

    print("x:")
    print(x[0,region,:])

    print("y:")
    print(y[0,region])

    print()

    print("Verification")
    print("Tensor[t]   :", india_tensor[0,region,:])
    print("Tensor[t+1] :", india_tensor[1,region,:])


#save
np.save("X_India.npy", x)
np.save ("Y_India.npy", y)

print("Saved succesfully !")