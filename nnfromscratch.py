import numpy as np 
import tensorflow as tf


(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X, X_test = X_train.reshape(-1, 784) / 255.0, X_test.reshape(-1, 784) / 255.0
    



class nn_from_scratch:
    
    def __init__(self):
        self.params = np.load('/Users/cameronkruger/nn_from_scratch/weights.npy', allow_pickle=True).item()
        self.W_1 = self.params['W1']
        self.b_1 = self.params['b1']
        self.W_2 = self.params['W2']
        self.b_2 = self.params['b2']
        self.W_3 = self.params['W3']
        self.b_3 = self.params['b3']
        
        self.num_epochs = 25
        self.learning_rate = 0.00001
       
    def ReLU(self, x):
        return np.maximum(0.01*x,x)
    
    def softmax(self,x): #For output layer
        x = x - np.max(x)
        return np.exp(x) / np.sum(np.exp(x))
    #negative log rewards correct predictions, penalizes wrong ones
    def cross_entropy_loss(self, outputs, y_true):
        return -np.log(np.clip(outputs[y_true], 1e-12, 1.0)) #negative log of probability of true class 
    
    def forward(self, X):
        X = X.reshape(-1, 1)
        layer1 = (self.W_1 @ X).flatten() + self.b_1
        l1_ReLU = self.ReLU(layer1)
        layer2 = (self.W_2 @ l1_ReLU).flatten() + self.b_2
        l2_ReLU = self.ReLU(layer2)
        layer3 = (self.W_3 @ l2_ReLU).flatten() + self.b_3
        outputs = self.softmax(layer3)
        return outputs, layer1, l1_ReLU, layer2, l2_ReLU
    
    def backprop(self, 
                 X,y_true, loss, W_1,W_2,W_3,outputs,l2_ReLU, l1_ReLU,layer2,layer1, lr=0.0001, alpha=0.01):
        d_loss_d_y_pred = -1 / np.clip(outputs[y_true], 1e-12, 1.0)
        d_ypred_d_ouputs = 1
        d_outputs_d_layer3 = np.diag(outputs) - np.outer(outputs,outputs) #derivative of softmax
        d_layer3_d_W_3 = l2_ReLU
        d_layer3_d_layer_2 = W_3.T * np.where(layer2 > 0, 1, alpha).reshape(-1, 1) #with leaky ReLU
        d_layer_2_d_W_2 = l1_ReLU
        d_layer_2_d_layer_1 = W_2.T * np.where(layer1 > 0, 1, alpha).reshape(-1, 1)
        d_layer1_d_W_1 = X.flatten()
        #derivatives with respect to layers
        
        d_loss_d_layer_3 = d_outputs_d_layer3[:, y_true] * d_loss_d_y_pred
        d_loss_d_layer_2 = d_layer3_d_layer_2 @ d_loss_d_layer_3
        d_loss_d_layer_1 = d_layer_2_d_layer_1 @ d_loss_d_layer_2
        #final gradients
        
        d_loss_d_W_3 = np.outer(d_loss_d_layer_3 ,d_layer3_d_W_3) #for 2d weight matrices
        d_loss_d_W_2 = np.outer(d_loss_d_layer_2,d_layer_2_d_W_2)
        d_loss_d_W_1 = np.outer(d_loss_d_layer_1,d_layer1_d_W_1)
        #gradients of bias vectors
        
        d_loss_d_b3 = d_loss_d_layer_3
        d_loss_d_b2 = d_loss_d_layer_2
        d_loss_d_b1 = d_loss_d_layer_1
        return d_loss_d_W_3, d_loss_d_W_2, d_loss_d_W_1, d_loss_d_b3, d_loss_d_b2, d_loss_d_b1
    
    def step(self, X,y_true,lr=0.0001, alpha=0.01) :
        outputs,layer1, l1_ReLU, layer2, l2_ReLU = self.forward(X,W_1,W_2,W_3,b_1,b_2,b_3)
        loss = self.cross_entropy_loss(outputs,y_true) #calculating loss
        d_loss_d_W_3, d_loss_d_W_2, d_loss_d_W_1, d_loss_d_b_3, d_loss_d_b_2, d_loss_d_b_1 = self.backprop(X,y_true, loss, W_1,W_2,W_3,outputs,l2_ReLU, l1_ReLU,layer2,layer1)      
        #calculate + apply gradients
        
        W_1 -=lr*d_loss_d_W_1
        W_2 -= lr*d_loss_d_W_2
        W_3 -= lr*d_loss_d_W_3
        b_1 -= lr*d_loss_d_b_1
        b_2 -= lr*d_loss_d_b_2
        b_3 -= lr*d_loss_d_b_3
        return W_1, W_2, W_3, b_1, b_2, b_3, loss

    def train(self, X, y, num_epochs, ):
        for epoch in range(num_epochs):
            indices = np.random.permutation(len(X))
            total_loss = 0
            for i in indices:
                W_1, W_2, W_3, b_1, b_2, b_3, loss = self.step(X[i], W_1, W_2, W_3, b_1, b_2, b_3, y[i], self.learning_rate)
                total_loss += loss
            print(f"Epoch {epoch+1}/{num_epochs} | Avg Loss: {total_loss/len(X):.4f}")
            np.save('/content/drive/MyDrive/weights.npy', {
            'W1': W_1, 'b1': b_1,
            'W2': W_2, 'b2': b_2,
            'W3': W_3, 'b3': b_3
        })


    def test(self, X_test, y_test):
        
        total_pred = 0
        for i in range(len(X_test)):
            outputs = self.forward(X_test[i])
            pred = np.argmax(outputs)
            if y_test[i] ==pred:
                total_pred +=1
            
        accuracy = total_pred / len(X_test)
        print(f'Accuracy:{accuracy:.4f} ')
        return accuracy


