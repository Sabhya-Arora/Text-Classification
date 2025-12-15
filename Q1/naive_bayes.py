import numpy as np
import pandas as pd
from math import log



class NaiveBayes:
    def __init__(self):
        self.priors = [0 for i in range(14)]
        self.means = [{} for i in range(14)]
        self.dictionary_size = 0
        
    def fit(self, df, smoothening, class_col = "Class Index", text_col = "Tokenized Description"):
        """Learn the parameters of the model from the training data.
        Classes are 1-indexed

        Args:
            df (pd.DataFrame): The training data containing columns class_col and text_col.
                each entry of text_col is a list of tokens.
            smoothening (float): The Laplace smoothening parameter.
        """
        m = len(df)
        total_count = [0 for i in range(14)]
        self.dictionary = df[text_col].explode().unique()
        self.dictionary_size = len(self.dictionary)
        for i in range(14):
            # print(len(df[df[class_col] == i+1]))
            self.priors[i] = (len(df[df[class_col] == i]) + smoothening) / (m + 14 * smoothening)
        for i in range(14):
            # total_count[i] = len(df[df[class_col] == i+1]) # docs with class i
            exploded = df[df[class_col] == i][text_col].explode()
            total_count[i] = exploded.shape[0] # total tokens in docs with class i
            self.means[i] = exploded.value_counts().to_dict()
            self.means[i] = {k: (v + smoothening) / (total_count[i] + smoothening * len(self.dictionary)) for k, v in self.means[i].items()}
        for word in self.dictionary:
            for i in range(14):
                if word not in self.means[i]:
                    self.means[i][word] = smoothening / (total_count[i] + smoothening * len(self.dictionary))


    def predict(self, df, text_col = "Tokenized Description", predicted_col = "Predicted"):
        """
        Predict the class of the input data by filling up column predicted_col in the input dataframe.

        Args:
            df (pd.DataFrame): The testing data containing column text_col.
                each entry of text_col is a list of tokens.
        """
        m = len(df)
        df[predicted_col] = 0
        for index, row in df.iterrows():
            prob = [0 for i in range(14)]
            for i in range(14):
                prob[i] = log(self.priors[i])
                for token in row[text_col]:
                    if token in self.means[i]:
                        prob[i] += log(self.means[i][token])
                    else:
                        prob[i] += log(1 / self.dictionary_size)
            df.at[index, predicted_col] = np.argmax(prob)