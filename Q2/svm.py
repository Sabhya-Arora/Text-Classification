import cvxopt
import numpy as np

class SupportVectorMachine:
    '''
    Binary Classifier using Support Vector Machine
    '''
    def __init__(self):
        pass
        
    def fit(self, X, y, kernel = 'linear', C = 1.0, gamma = 0.001):
        '''
        Learn the parameters from the given training data
        Classes are 0 or 1
        
        Args:
            X: np.array of shape (N, D) 
                where N is the number of samples and D is the flattened dimension of each image
                
            y: np.array of shape (N,)
                where N is the number of samples and y[i] is the class of the ith sample
                
            kernel: str
                The kernel to be used. Can be 'linear' or 'gaussian'
                
            C: float
                The regularization parameter
                
            gamma: float
                The gamma parameter for gaussian kernel, ignored for linear kernel
        '''
        y = np.where(y == 0, -1, 1).astype(float)
        N, D = X.shape
        if kernel == 'linear':
            K = np.dot(X, X.T)
        elif kernel == 'gaussian':
            sum_sq = np.sum(X**2, axis=1)
            sq_dists = sum_sq.reshape(-1, 1) + sum_sq - 2 * np.dot(X, X.T)
            K = np.exp(-gamma * sq_dists)
        P = cvxopt.matrix(np.outer(y, y) * K)
        q = cvxopt.matrix(-np.ones(N))
        A = cvxopt.matrix(y, (1,N), 'd') # equality constraint
        b = cvxopt.matrix(0.0)
        G = cvxopt.matrix(np.vstack((-np.eye(N), np.eye(N)))) # inequality constraint
        h = cvxopt.matrix(np.hstack((np.zeros(N), C * np.ones(N))))
        sol = cvxopt.solvers.qp(P, q, G, h, A, b) # returns dict with alphas, primal objective, status, iterations, etc.
        alphas = np.ravel(sol['x'])
        sv = alphas > 1e-5
        self.alphas = alphas[sv]
        self.sv_X = X[sv]
        self.sv_y = y[sv]
        self.w = np.sum(self.alphas[:, None] * self.sv_y[:, None] * self.sv_X, axis=0)
        # Identify margin support vectors: 0 < α < C
        margin_sv = (alphas > 1e-5) & (alphas < C - 1e-5)
        self.b = np.mean([
            y_k - np.sum(self.alphas * self.sv_y * K[sv_idx, sv])
            for sv_idx, y_k in zip(np.where(margin_sv)[0], y[margin_sv])
        ]) # mean of bs of the margin support vectors
        self.kernel = kernel
        self.gamma = gamma

    def predict(self, X):
        '''
        Predict the class of the input data
        
        Args:
            X: np.array of shape (N, D) 
                where N is the number of samples and D is the flattened dimension of each image
                
        Returns:
            np.array of shape (N,)
                where N is the number of samples and y[i] is the class of the
                ith sample (0 or 1)
        '''
        
        N, D = X.shape
        if self.kernel == 'linear':
            scores = X @ self.w + self.b
        else:  # Gaussian kernel
            X_sq = np.sum(X**2, axis=1)[:, None]
            SV_sq = np.sum(self.sv_X**2, axis=1)[None, :]
            sq_dists = X_sq + SV_sq - 2 * X @ self.sv_X.T
            K = np.exp(-self.gamma * sq_dists)
            scores = K @ (self.alphas * self.sv_y) + self.b

        return np.where(scores >= 0, 1, 0)

    