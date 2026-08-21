import numpy as np


inputs = np.array([[0,0],
                   [1,0],
                   [0,1],
                   [1,1]])
outputs = np.array([[0],
                    [1],
                    [1],
                    [0]])

def sigmoid(x):
    return 1/(1+np.exp(-x))

def sigmoid_derivative(x):
    return x*(1-x)


cycles = 100000

W1 = np.array([[0.3, 0.1, -0.3, 0.9],          # 2x4
              [0.2, 0.5, 0.3, -0.5]])
B1 = np.array([[0.4,0.2, 0.1, -0.8]])          # 1x4


W2 = np.array([[0.1], [0.2], [-0.9], [0.8]])   # 4x1

B2 = np.array([[0.2]])                         # 1x1

print("Current Weight matrices: ",end="\n")

print("W1: ",end="")
print(*W1)

print("W2: ",end="")
print(*W2)

print("Current Bias matrices B1: ",end="\n")

print("B1: ",end="")
print(*B1)

print("B2: ",end="")
print(*B2)

learning_rate = 0.1

for i in range(cycles):
    #forwards pass
    
    out_L1 = sigmoid(np.dot(inputs,W1)+B1)

    out_L2 = sigmoid(np.dot(out_L1, W2)+B2)


    #computing the Loss

    loss = 0.5*(outputs - out_L2)**2
    avg_loss = np.mean(loss)

    #Calculating the Gradient

    dL_dx5 = out_L2 - outputs

    dx5_dz5 = sigmoid_derivative(out_L2)

    
    
    dL_dz5 = dL_dx5 * dx5_dz5 

    dB2 = np.mean(dL_dz5, axis=0, keepdims=True)
    dW2 = np.dot(out_L1.T,dL_dz5)/4

    dL_doutL1 = np.dot(dL_dz5, W2.T)
    dL_dzoutL1 = dL_doutL1 * sigmoid_derivative(out_L1)

    dW1 = np.dot(inputs.T, dL_dzoutL1) / 4
    dB1 = np.mean(dL_dzoutL1, axis=0, keepdims=True)

    # Adjusting the weights and biases

    W2 -= learning_rate * dW2
    B2 -= learning_rate * dB2
    W1 -= learning_rate * dW1
    B1 -= learning_rate * dB1

    if i%10000 == 0:
        print("_"*80+f"Cycle {i}"+"_"*80)
        print(f"Layer 0 Output: ")
        print(*out_L1)
        print("Layer 1 Output: ")
        print(*out_L2)
        print("Updated weight matrices: ")
        print("W1: ",end="")
        print(*W1)
        print("W2: ",end="")
        print(*W2)
        print("Updated Bias matrices B1: ",end="\n")
        print("B1: ",end="")
        print(*B1)
        print("B2: ",end="")
        print(*B2)
        print(f"Loss : {avg_loss}")


print(f"final predictions: {out_L2}")
print("Final Weight matrices: ",end="\n")
print("W1: ",end="")
print(*W1)
print("W2: ",end="")
print(*W2)
print("Final Bias matrices B1: ",end="\n")
print("B1: ",end="")
print(*B1)
print("B2: ",end="")
print(*B2)