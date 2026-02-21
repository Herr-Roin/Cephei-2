import numpy as np
import scipy
class ReLU(): #Instantiate only once per layer!
    def __init__(self):
        self.input=None
        
    def forwards(self,input):
        self.input=input
        return np.maximum(input,0)
    
    def backwards(self,output,learnrate,n):
        mask=(self.input > 0)
        return output*mask
    
class Sigmoid():
    def __init__(self):
        self.input=None
        
    def forwards(self,input):
        self.input=input
        return 1/(1+np.exp(-input))
    
    def backwards(self,output_err,learnrate,n):
        return output_err*(self.forwards(self.input)*(1-self.forwards(self.input)))

class Softmax():
    def __init__(self):
        self.none=None
        
    def forwards(self,input):
        shifted = input - np.max(input)
        exponents=np.exp(shifted)
        return exponents/exponents.sum()
    
    def backwards(self,output,learning,n):
        return output

class Dropout():
    def __init__(self,rate):
        self.rate=rate
        
    def forwards(self,input):
        self.mask = np.random.binomial(1, self.rate, size=input.shape) / self.rate
        return input * self.mask
    def backwards(self,out,learningrate,n):
        return out*self.mask
    
class SpatialDropout():
    def __init__(self,rate):
        self.rate=rate
        
    def forwards(self,input):
        self.mask = np.random.binomial(1, self.rate, size=(input.shape[0], 1, 1))
        self.mask = self.mask / self.rate
        return input * self.mask
    def backwards(self,out,learningrate,n):
        return out*self.mask
    
class ReShapeTM():
    def __init__(self,input_shape,output_shape):
        self.input_shape=input_shape
        self.output_shape=output_shape
    
    def forwards(self,input):
        return np.reshape(input,self.output_shape)
    
    def backwards(self,output_err,learning_rate,n):
        return np.reshape(output_err,self.input_shape)
    
        
class Inits(): # inputdepth for kernels is kernel size**2 * input depth (channels)
    def __init__(self):
        self.none=None
    
    def Xavier(self,inputneurons): #for softmax
        return np.sqrt(1/inputneurons)
    
    def He(self,inputneurons):
        return np.sqrt(2/inputneurons)
        
class MaxPool:
    def __init__(self, pool_size, stride):
        self.pool_size = pool_size
        self.stride = stride
        self.cache = None
    
    def forwards(self, x):
        c, h, w = x.shape
        ps = self.pool_size
        s = self.stride
        
        out_h = (h - ps) // s + 1
        out_w = (w - ps) // s + 1
        
        out = np.zeros((c, out_h, out_w))
        indices = np.zeros((c, out_h, out_w, 2), dtype=int)  
        

        for chan in range(c):
            for i in range(out_h):
                for j in range(out_w):

                    window = x[chan, 
                                i*s:i*s+ps,
                                j*s:j*s+ps]
                    
                    max_val = np.max(window)
                    max_pos = np.unravel_index(np.argmax(window), window.shape)
                    
                    out[chan, i, j] = max_val
                    indices[chan, i, j] = [max_pos[0], max_pos[1]]
        
        self.cache = (x.shape, out_h, out_w, indices)
        
        return out
    
    def backwards(self, d_out,learningrate,n):
        x_shape, out_h, out_w, indices = self.cache
        c, h, w = x_shape
        ps = self.pool_size
        s = self.stride
        
        d_x = np.zeros(x_shape)
        
        for chan in range(c):
            for i in range(out_h):
                for j in range(out_w):

                    y_offset, x_offset = indices[chan, i, j]
                    
                    abs_y = i * s + y_offset
                    abs_x = j * s + x_offset
                    
                    d_x[chan, abs_y, abs_x] += d_out[chan, i, j]
    
        return d_x
