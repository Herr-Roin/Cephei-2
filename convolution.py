import numpy as np
from scipy import signal
#w refers to kernels
class Convolution():
    def __init__(self, input_shape, kernel_size,kernel_depth,activation,use_para,data,batch_size): 
        input_depth,input_height,input_width = input_shape
        self.kernel_depth=kernel_depth
        self.input_shape=input_shape
        self.input_depth=input_depth
        self.depth = kernel_depth
        self.batchb=[]
        self.batchw=[]
        self.batch_size=batch_size
        self.output_shape = (kernel_depth , input_height - kernel_size + 1, input_width - kernel_size + 1)
        self.kernel_shape = (kernel_depth, input_depth, kernel_size, kernel_size)
        self.w = np.random.randn(*self.kernel_shape)*activation
        self.b = np.random.randn(*self.output_shape)*activation
        if use_para:
            self.w = data[0]
            self.b = data[1]
            
            
    def forwards(self,input):
        self.input=input
        self.output=np.copy(self.b)
        for i in range(self.kernel_depth):
            for j in range(self.input_depth):
                self.output[i]+=signal.correlate2d(self.input[j],self.w[i,j],"valid")
        return self.output
                
    def backwards(self,output_error, learning_rate,n):
        kernel_gradients=np.zeros(self.kernel_shape)
        input_gradient=np.zeros(self.input_shape)
        for i in range(self.kernel_depth):
            for j in range(self.input_depth):
                kernel_gradients[i,j]=signal.correlate2d(self.input[j],output_error[i],"valid")
                input_gradient[j]+=signal.convolve2d(output_error[i],self.w[i,j],"full")
        self.batchb.append(output_error)
        self.batchw.append(kernel_gradients)
        if n==self.batch_size:
            self.w-=learning_rate*np.mean(np.array(self.batchw),axis=0)
            self.b-=learning_rate*np.mean(np.array(self.batchb),axis=0)
            self.batchb=[]
            self.batchw=[]
        return input_gradient