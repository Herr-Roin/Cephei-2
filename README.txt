Cephei 2 is a convolutional neural network. It is trained on the MNIST dataset but has full modularity for any other image set.
While the structure is inspired by pytorch, it doesnt merely approach its efficiency but rather demonstrates knowledge about what
a CNN does under the hood.

While training, the validation MSE was found to be 0.00173 and sampling multiple tests resulted in:
Validation accuracy: 97.9%
This an immense improvement over Cephei 1, which could merely detect features in MNIST

Cephei 2 has integrated dropout, pooling (although pooling is very slow) and stochastic gradient descent.
To test it, go to main and call main() to manually write data or use acctest() to do an automated test given testing data.