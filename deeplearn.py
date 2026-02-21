import numpy as np
import convolution
import activations_misc
import perceptron

data=np.load("data/mnist_train.npz")
valdata=np.load("data/mnist_test.npz")

#These need to be manually modified for changes in network structure
parameter_indices=(0,3,5) #which layers have parameters?
Dropout_indices=(90,91) #Set to False if there are none
#Constants
dropoutconv=0.9
dropoutperceptron=1
epochs=30
learning_rate=0.1
batch_size=10

Network = [
            convolution.Convolution((1,28,28),3,5,activations_misc.Inits().He(3*3*1),False,None,batch_size),
            activations_misc.ReLU(),
            #activations_misc.Dropout(dropoutconv),
            activations_misc.ReShapeTM((5,26,26),(5*26*26,1)),
            perceptron.PerceptronLayer((5*26*26,100),False,None,activations_misc.Inits().He(5*26*26),batch_size),
            activations_misc.ReLU(),
            #activations_misc.Dropout(dropoutperceptron),
            perceptron.PerceptronLayer((100,10),False,None,activations_misc.Inits().Xavier(100),batch_size),
            activations_misc.Softmax()
          ]


def training(epochs,learning_rate,data,valdata,safe):
    X=data["X"]
    X=X
    Y=data["Y"]
    Y=Y
    A=valdata["X"]
    B=valdata["Y"]
    X=X.reshape(-1,1,28,28)
    A=A.reshape(-1,1,28,28)
    n=0
    validations=[]
    parameter=[]
    for epoch in range(epochs):
        temp=[]
        total=0
        print(f"--Epoch {epoch} initialize--")
        perm=np.random.permutation(len(X))
        X=X[perm]
        Y=Y[perm]
        perm=np.random.permutation(len(A))
        A=A[perm]
        B=B[perm]
        
        for i in range(len(X)): #training loop
            n+=1
            forward=X[i]
            for layer in range(len(Network)): # one forward pass
                forward=Network[layer].forwards(forward)
                #print(forward.shape)
                
            error=forward-Y[i] #initial error
            total+=(error**2)/2
            for layer in reversed(range(len(Network))):
                error=Network[layer].backwards(error,learning_rate,n)
            if n==batch_size: n=0
            
        print(f"TrainingMSE: {np.mean(total/len(X))}")        
        total=0
        for i in range(len(A)): #validation loop
            forward=A[i]
            for layer in range(len(Network)):
                if layer in Dropout_indices : continue
                forward=Network[layer].forwards(forward)
            total+=((forward-B[i])**2)/2
        MMse=np.mean(total/len(A))
        print(f"ValidationMSE: {MMse}")
        
        validations.append(MMse)
        for index in parameter_indices:
            temp.append((Network[index].w,Network[index].b))
        parameter.append(tuple(temp))
        
        print(f"--Epoch {epoch} end--")
        print("-------------------------")
        
    minimum=min(validations)
    index=validations.index(minimum)
    parameter=parameter[index]
    print(f"The lowest MSE of {validations[index]} been found at epoch {index}")
    savedict={}
    for i, (W,b) in enumerate(parameter):
        savedict[f"W{i}"] = W
        savedict[f"b{i}"] = b
    if safe:
        np.savez(f"data/paramsMSE{validations[index]}",**savedict)
    
        
        
training(epochs,learning_rate,data,valdata,True)
