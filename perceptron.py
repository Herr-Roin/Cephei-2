import numpy as np

class PerceptronLayer(): #One layer pass
    def __init__(self,parameters,use_para,data,initfunction,batch_size):
        self.parameters=parameters
        self.input_len=parameters[0]
        self.output_len=parameters[-1]
        self.batchb=[]
        self.batchw=[]
        self.batch_size=batch_size
        self.w=np.random.randn(*reversed(parameters))*initfunction
        
        self.b=np.random.randn(*(parameters[-1],1))*initfunction
        
        if use_para:
            self.w = data[0]
            self.b = data[1]

            
    def forwards(self,input):
        self.input=input
        self.output=(self.w @ self.input) + self.b
        return self.output
        
    def backwards(self,output_error,learning_rate,n):
        w_grad=output_error.reshape(-1,1)*self.input.T
        input_error=self.w.T @ output_error
        b_grad = output_error
        self.batchb.append(b_grad)
        self.batchw.append(w_grad)
        if n == self.batch_size:
            self.b-=learning_rate*np.mean(np.array(self.batchb),axis=0)
            self.w-=learning_rate*np.mean(np.array(self.batchw),axis=0)
            self.batchb=[]
            self.batchw=[]
        
        return input_error

