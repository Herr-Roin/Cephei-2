import numpy as np
import convolution
import activations_misc
import perceptron
import userinput
data=np.load("data/paramsMSE0.0017254926987086618.npz")
trd=np.load("data/mnist_test.npz")
A=trd["X"]
A=A.reshape(-1,1,28,28)
B=trd["Y"]
paralayers=3
paras=[]
for i in range(paralayers):
    paras.append((data[f"W{i}"],data[f"b{i}"]))

batch_size=None
Network = [
            convolution.Convolution((1,28,28),3,5,activations_misc.Inits().He(3*3*1),True,paras[0],batch_size),
            activations_misc.ReLU(),
            #activations_misc.Dropout(dropoutconv),
            activations_misc.ReShapeTM((5,26,26),(5*26*26,1)),
            perceptron.PerceptronLayer((5*26*26,100),True,paras[1],activations_misc.Inits().He(5*26*26),batch_size),
            activations_misc.ReLU(),
            #activations_misc.Dropout(dropoutperceptron),
            perceptron.PerceptronLayer((100,10),True,paras[2],activations_misc.Inits().Xavier(100),batch_size),
            activations_misc.Softmax()
          ]

def acctest():
    
    correct = 0

    total_loss = 0

    for i in range(len(A)):
        forward = A[i]
        for layer in range(len(Network)):
            forward = Network[layer].forwards(forward)
        
        # Loss
        sample_loss = np.sum((forward - B[i])**2) / 2
        total_loss += sample_loss
        
        # Accuracy
        pred_class = np.argmax(forward)
        true_class = np.argmax(B[i])
        if pred_class == true_class:
            correct += 1
        
        # Print first 10 samples
        if i < 10:
            print(f"Sample {i}: Pred={pred_class}, True={true_class}, Prob sum={np.sum(forward):.4f}")

    validation_mse = total_loss / len(A)
    accuracy = correct / len(A) * 100

    print(f"Validation MSE: {validation_mse:.6f}")
    print(f"Validation Accuracy: {accuracy:.2f}%")
n=2
def main():
    contin=""
    while contin=="":
        contin=input("Press enter to continue ")
        forward=userinput.take_input()
        # forward=A[n]
        # print(np.argmax(B[n]))
        for layer in range(len(Network)): 
                        forward=Network[layer].forwards(forward)
        print(forward)
        print(np.argmax(forward))
acctest()                 
main()