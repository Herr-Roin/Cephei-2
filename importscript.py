import pickle
import numpy as np
import matplotlib.pyplot as plt
all_data=[]
all_label=[]
for i in range(1):
    with open(f"data/test_batch", "rb") as f:
        batch = pickle.load(f, encoding="bytes")
        
    batch_label=np.array(batch[b'batch_label'])
    label=np.array(batch[b'labels'])
    data=np.array(batch[b'data'])
    all_data.append(data.reshape(-1,3,32,32))
    all_label.append(label)
    
    
X=np.concatenate(all_data, axis=0)
Y=np.concatenate(all_label)
np.savez("data/validationdata.npz",X=X,Y=Y)





# plt.imshow(np.transpose(X[900],(1,2,0)))
# plt.show()
