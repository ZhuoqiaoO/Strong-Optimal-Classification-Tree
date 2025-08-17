import math
import pandas as pd
import numpy as np
import requests
from io import StringIO
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
from gurobipy import *
import gurobipy as gp
from gurobipy import GRB
from graphviz import Digraph

from ucimlrepo import fetch_ucirepo as fetc

from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

class flow_oct_tts:
    '''
    A class to handle the import and preprocessing of UCI datasets for optimal classification tree.
    '''
    def __init__(self, data_id, k_folds):
        '''
        data_id: str, the ID of the dataset to be used
        k_folds: int, number of folds for cross-validation
        n_observations: int, number of observations in the dataset
        '''
        self.data_id = data_id
        self.k_folds = k_folds
        self.df = self.import_data_uci(self.data_id)
        self.df_size = self.df.shape
        self.cvs = self.cross_valid_set(self.df, self.k_folds)
        self.df_train = []
        self.df_test = []
        self.df_cal = []
        for i in range(self.k_folds):
            self.df_train.append(self.cvs[0][i])
            self.df_cal.append(self.cvs[1][i])
            self.df_test.append(self.cvs[2][i])
    
    def is_numeric_like(self,series):
        try:
            pd.to_numeric(series.dropna().astype(str), errors='raise')
            return True
        except:
            return False

    def encoder(self,df):
        ''' 
        Encode categorical and integer columns in the DataFrame.
        df: pd.DataFrame, input DataFrame
        Returns:
        df_transformed: pd.DataFrame, transformed DataFrame with encoded features
        '''
        df_transformed = df.copy()
        df_transformed = df_transformed.dropna()

        for col in df.drop(['target'], axis=1).columns:
            if df[col].dtype == 'object' or pd.api.types.is_categorical_dtype(df[col]):# One-hot encode categorical column
                dummies = pd.get_dummies(df_transformed[col], prefix=col)
                df_transformed = pd.concat([dummies,df_transformed.drop(columns=[col])], axis=1)

            elif pd.api.types.is_integer_dtype(df[col]):# Binary encoding (use enough bits to cover max value)
                max_value = df[col].max()
                num_bits = max(1, int(max_value).bit_length())  # Auto-adjust the number of bits

                col_binary = df[col].apply(lambda x: list(map(int, bin(x)[2:].zfill(num_bits))))
                col_binary_df = pd.DataFrame(col_binary.tolist(),columns=[f"{col}_bit{i+1}" for i in range(num_bits)])
                df_transformed = pd.concat([col_binary_df,df_transformed.drop(columns=[col])], axis=1)

        df_transformed[:] = df_transformed.astype(int)
        return df_transformed
    
    def import_data_uci(self, data_id):
        '''
        Import data from UCI repository and preprocess it.
        data_id: str, the ID of the dataset to be used
        Returns:
        df: pd.DataFrame, preprocessed DataFrame with features and target variable
        '''
        dt = fetc(id=data_id)
        X = dt.data.features
        y = dt.data.targets
        df = pd.DataFrame(X, columns=dt.data.feature_names)
        df = df.dropna()
        target_name = 'target'
        df[target_name] = y
        df = df.reset_index(drop=True)
        le = LabelEncoder()
        df[target_name] = le.fit_transform(df[target_name])
        return df
    
    def clean(self,df_part):
        df2 = df_part.copy().reset_index(drop=True)
        for col in df2.columns:
                # strip non‐numeric chars from object‐dtype cols
            if df2[col].dtype == "object" and self.is_numeric_like(df2[col]):
                df2[col] = (df2[col].astype(str).str.replace(r"[^\d\.\-]", "", regex=True).pipe(pd.to_numeric, errors="coerce"))
                # cast floats that are all‐integers to int
            if col != "target" and pd.api.types.is_float_dtype(df2[col]):
                if (df2[col] % 1 == 0).all():
                    df2[col] = df2[col].astype(int)
        return df2
        
    def cross_valid_set(self, df, k):
        """
        Produce k random 50/25/25 splits of df.
        Returns three lists (length k): 
        - s_train: encoded train DataFrames
        - s_cal:   encoded calibration DataFrames
        - s_test:  encoded test DataFrames
        """
        train_frac, cal_frac, test_frac = 0.5, 0.25, 0.25
        train_rel = train_frac / (train_frac + cal_frac)  # = 0.5 / 0.75 = 2/3

        s_train, s_cal, s_test = [], [], []
        
        df = self.clean(df)
        df = self.encoder(df)

        for i in range(k):
            df_shuf = df.sample(frac=1, random_state=42 + i).reset_index(drop=True)
            df_train_cal, df_test_split = train_test_split(df_shuf, test_size=test_frac, random_state=42 + i)
            df_train_split, df_cal_split = train_test_split(df_train_cal, train_size=train_rel, random_state=42 + i)
            
            s_train.append(df_train_split)
            s_cal.append(df_cal_split)
            s_test.append(df_test_split)

        return s_train, s_cal, s_test


class Flow_Main:
    def __init__(self, train, test, D, l, timelim=None):
        self.train = train.reset_index(drop=True)
        self.test = test.reset_index(drop=True)
        self.X = self.train.drop(['target'], axis=1)
        self.y = self.train['target'].astype(int)
        self.X_test = self.test.drop(['target'], axis=1)
        self.y_test = self.test['target'].astype(int)

        self.I = self.X.shape[0]
        self.F = self.X.shape[1]
        self.K = len(np.unique(self.y))
        self.D = D
        self.l = l

        self.B = list(range(1, 2**D))
        self.T = list(range(2**D, 2**(D + 1)))
        self.A = list(range(1, 2**(D + 1)))
        
        self.A_index = {val: idx for idx, val in enumerate(self.A)}
        self.B_index = {val: idx for idx, val in enumerate(self.B)}

        self.indices_an = [(i, math.floor(n/2), n) for i in range(self.I) for n in self.A]
        self.indices_A = [(i, n, int(2**(D+1))) for i in range(self.I) for n in self.A]

        self.model = gp.Model('flow_OCT')

        self.z_an = self.model.addVars(self.indices_an, vtype=GRB.BINARY, name='z_an')
        self.z_nt = self.model.addVars(self.indices_A, vtype=GRB.BINARY, name='z_nt')
        self.b = self.model.addVars(self.B, self.F, vtype=GRB.BINARY, name='b')
        self.w = self.model.addVars(self.A, self.K, vtype=GRB.BINARY, name='w')
        self.p = self.model.addVars(self.A, vtype=GRB.BINARY, name='p')

        self.add_constraints()

        if timelim is not None:
            self.model.Params.TimeLimit = timelim

        self.model.update()
        total_class_pt = gp.quicksum(gp.quicksum(self.z_nt[i, n, 2**(self.D+1)] for i in range(self.I)) for n in self.A)
        total_split = gp.quicksum(gp.quicksum(self.b[n, f] for f in range(self.F)) for n in self.B)
        self.model.setObjective((1 - self.l) * total_class_pt - self.l * total_split, GRB.MAXIMIZE)
        self.model.optimize()
        
        self.b_matrix = np.zeros((len(self.B), self.F))  # b matrix
        for i in range(len(self.B)):
            for j in range(self.F):
                self.b_matrix[i,j] = self.b[self.B[i],j].X
        
        self.w_matrix = np.zeros((len(self.A), self.K))  # b matrix
        for i in range(len(self.A)):
            for j in range(self.K):
                self.w_matrix[i,j] = self.w[self.A[i],j].X
        
        self.p_matrix = np.zeros((len(self.A)))  # p matrix
        for i in range(len(self.A)):
            self.p_matrix[i] = self.p[self.A[i]].X
        
        self.accuracy_test = self.compute_accuracy(self.X_test, self.y_test)
        self.accuracy_train = self.compute_accuracy(self.X, self.y)
        
    def ancestor(self, n):
        anc = []
        while n > 1:
            n = math.floor(n / 2)
            anc.append(n)
        return anc[::-1]

    def add_constraints(self):
        for n in self.B:
            sum_p = self.p[n] if n == 1 else gp.quicksum(self.p[m] for m in self.ancestor(n)) + self.p[n]
            self.model.addConstr(self.b.sum(n, '*') + sum_p == 1, name=f'b_p_sum_{n}')

        for n in self.T:
            self.model.addConstr(self.p[n] + gp.quicksum(self.p[m] for m in self.ancestor(n)) == 1, name=f'p_sum_{n}')

        for n in self.B:
            for i in range(self.I):
                self.model.addConstr(
                    self.z_an[i, math.floor(n/2), n] == 
                    self.z_an[i, n, 2*n+1] + self.z_an[i, n, 2*n] + self.z_nt[i, n, 2**(self.D+1)],
                    name=f'z_an_sum_{i}_{n}'
                )

        for n in self.T:
            for i in range(self.I):
                self.model.addConstr(
                    self.z_an[i, math.floor(n/2), n] == self.z_nt[i, n, 2**(self.D+1)],
                    name=f'z_nt_sum_{i}_{n}'
                )

        for i in range(self.I):
            self.model.addConstr(self.z_an[i, 0, 1] <= 1, name=f'z_an_root_{i}')

        for n in self.B:
            for i in range(self.I):
                b_sum_l = 0
                b_sum_r = 0
                for f in range(self.F):
                    if self.X.iloc[i, f] == 0:
                        b_sum_l += self.b[n, f]
                    else:
                        b_sum_r += self.b[n, f]
                self.model.addConstr(self.z_an[i, n, 2*n] <= b_sum_l, name=f'z_an_left_{i}_{n}')
                self.model.addConstr(self.z_an[i, n, 2*n+1] <= b_sum_r, name=f'z_an_right_{i}_{n}')

        for n in self.A:
            for i in range(self.I):
                k = self.y.iloc[i]
                self.model.addConstr(self.z_nt[i, n, 2**(self.D+1)] <= self.w[n, k], name=f'z_nt_class_{i}_{n}_{k}')

        for n in self.A:
            self.model.addConstr(self.w.sum(n, '*') == self.p[n], name=f'w_sum_{n}')

    def compute_accuracy(self, X_eval, y_eval):
        correct = 0
        for i in range(X_eval.shape[0]):
            x_i = X_eval.iloc[i].to_numpy()
            n = 1  # Start at root
            while True:
                if n not in self.A_index:
                    break
                idx = self.A_index[n]
                if round(self.p_matrix[idx]) == 1:
                # It's a leaf node
                    predicted = np.argmax(self.w_matrix[idx])
                    if predicted == y_eval.iloc[i]:
                        correct += 1
                    break
                else:
                # Continue traversal using feature from b_matrix
                    if n not in self.B_index:
                        break  # if node not in split node list, exit
                    f_row = self.b_matrix[self.B_index[n]][:self.F]
                    if np.all(f_row == 0):
                        break  # or continue / assign default
                    f_idx = np.argmax(f_row)
                    if x_i[f_idx] == 0:
                        n = 2 * n
                    else:
                        n = 2 * n + 1
        return correct / X_eval.shape[0]


class Benders_Main:
    def __init__(self, train, test, D, l=None):
        self.train = train.reset_index(drop=True)
        self.test = test.reset_index(drop=True)
        self.X = self.train.drop(['target'], axis=1)
        self.y = self.train['target'].astype(int)
        self.X_test = self.test.drop(['target'], axis=1)
        self.y_test = self.test['target'].astype(int)

        self.I = self.X.shape[0]
        self.F = self.X.shape[1]
        self.K = len(np.unique(self.y))
        self.D = D
        if l is None:
            self.l = 0
        else:
            self.l = l

        self.B = list(range(1, 2**D))
        self.T = list(range(2**D, 2**(D + 1)))
        self.A = self.B + self.T
        
        self.A_index = {val: idx for idx, val in enumerate(self.A)}
        self.B_index = {val: idx for idx, val in enumerate(self.B)}

        self.model = gp.Model('Benders_Main')
        self.model.Params.LazyConstraints = 1
        
        self.g = self.model.addVars(self.I, lb=0, ub=1.0, name='g')
        self.b = self.model.addVars(self.B,self.F, vtype=GRB.BINARY, name='b')
        self.p = self.model.addVars(self.A,vtype=GRB.BINARY, name='p')
        self.w = self.model.addVars(self.A,self.K, vtype=GRB.BINARY, name='w')
        
        self.add_constraints()
        
        self.total_class_pt = gp.quicksum(self.g[i] for i in range(self.I))
        self.total_split = gp.quicksum(gp.quicksum(self.b[n, f] for f in range(self.F)) for n in self.B)

        self.model.setObjective((1 - self.l) * self.total_class_pt - self.l * self.total_split, GRB.MAXIMIZE) 
        
        self.model._b,self.model._p,self.model._w,self.model._g = self.b, self.p, self.w, self.g
        
        self.model.optimize(self.callback)
        
        self.b_matrix = np.zeros((len(self.B), self.F))  # b matrix
        for i in range(len(self.B)):
            for j in range(self.F):
                self.b_matrix[i,j] = self.b[self.B[i],j].X
        
        self.w_matrix = np.zeros((len(self.A), self.K))  # b matrix
        for i in range(len(self.A)):
            for j in range(self.K):
                self.w_matrix[i,j] = self.w[self.A[i],j].X
        
        self.p_matrix = np.zeros((len(self.A)))  # p matrix
        for i in range(len(self.A)):
            self.p_matrix[i] = self.p[self.A[i]].X
            
        self.accuracy_test = self.compute_accuracy(self.X_test, self.y_test)
        self.accuracy_train = self.compute_accuracy(self.X, self.y)

    def ancestor(self, n):
        anc = []
        while n > 1:
            n = math.floor(n / 2)
            anc.append(n)
        return anc[::-1]
    
    def add_constraints(self):
        for n in self.B:
            sum_p = self.p[n] if n == 1 else gp.quicksum(self.p[m] for m in self.ancestor(n)) + self.p[n]
            self.model.addConstr(self.b.sum(n, '*') + sum_p == 1, name=f'b_p_sum_{n}')
        for n in self.T:
            self.model.addConstr(self.p[n] + gp.quicksum(self.p[m] for m in self.ancestor(n)) == 1, name=f'p_sum_{n}')
        for n in self.A:
            self.model.addConstr(gp.quicksum(self.w[n,k] for k in list(range(self.K))) == self.p[n], name=f'w_sum_{n}')
            
    def c_expr(self, i, n1, n2, b, w):
        if n1 == 0 and n2 == 1:
            return gp.LinExpr(1.0)
        if n1 in self.B and n2 == 2*n1:
            return gp.quicksum(b[n1, f] for f in range(self.F) if self.X.iloc[i, f] == 0)
        if n1 in self.B and n2 == 2*n1 + 1:
            return gp.quicksum(b[n1, f] for f in range(self.F) if self.X.iloc[i, f] == 1)
        if n1 in self.A:
            return w[n1, int(self.y.iloc[i])]
        return gp.LinExpr(0.0)

    def c_val(self, i, n1, n2, b_val, w_val):
        if n1 == 0 and n2 == 1:
            return 1.0
        if n1 in self.B and n2 == 2*n1:
            return sum(b_val[n1, f] for f in range(self.F) if self.X.iloc[i, f] == 0)
        if n1 in self.B and n2 == 2*n1 + 1:
            return sum(b_val[n1, f] for f in range(self.F) if self.X.iloc[i, f] == 1)
        if n1 in self.A:
            return w_val[n1, int(self.y.iloc[i])]
        return 0.0

    def callback(self, model, where):
        if where != GRB.Callback.MIPSOL:
            return

        EPS   = 1e-8
        b_val = model.cbGetSolution(model._b)
        p_val = model.cbGetSolution(model._p)
        w_val = model.cbGetSolution(model._w)
        g_val = model.cbGetSolution(model._g)

        for i in model._g.keys():
            if g_val[i] <= EPS:
                continue

            n = 1                  # root
            path, went = [], {}    # record nodes + direction
            # descend only while at a BRANCH node and not a leaf (p_n == 0)
            while (n in self.B) and (p_val[n] <= EPS):
                path.append(n)
                lcap = self.c_val(i, n, 2*n,  b_val, w_val)
                rcap = self.c_val(i, n, 2*n+1, b_val, w_val)

                if lcap > 0.5 and rcap <= 0.5:
                    went[n] = 'L'
                    n = 2*n
                elif rcap > 0.5 and lcap <= 0.5:
                    went[n] = 'R'
                    n = 2*n+1
                else:
                    # ambiguous fractional routing—skip this i for this incumbent
                    went[n] = 'X'
                    break

            # violation test: g^i > c^i_{n,t}(b,w)  (leaf→sink)
            if g_val[i] > self.c_val(i, n, None, b_val, w_val) + EPS:
                cut_terms = []
                for u in path:
                    d = went.get(u)
                    if d == 'L':
                        cut_terms.append(self.c_expr(i, u, 2*u+1, model._b, model._w)) 
                    elif d == 'R':
                        cut_terms.append(self.c_expr(i, u, 2*u,  model._b, model._w))
                cut_terms.append(self.c_expr(i, n, None, model._b, model._w))   # leaf→sink

                rhs = gp.LinExpr()
                for t in cut_terms:
                    rhs += t
                model.cbLazy(model._g[i] <= rhs)
    
    def compute_accuracy(self, X_eval, y_eval):
        correct = 0
        for i in range(X_eval.shape[0]):
            x_i = X_eval.iloc[i].to_numpy()
            n = 1  # Start at root
            while True:
                if n not in self.A_index:
                    break
                idx = self.A_index[n]
                if round(self.p_matrix[idx]) == 1:
                # It's a leaf node
                    predicted = np.argmax(self.w_matrix[idx])
                    if predicted == y_eval.iloc[i]:
                        correct += 1
                    break
                else:
                # Continue traversal using feature from b_matrix
                    if n not in self.B_index:
                        break  # if node not in split node list, exit
                    f_row = self.b_matrix[self.B_index[n]][:self.F]
                    if np.all(f_row == 0):
                        break  # or continue / assign default
                    f_idx = np.argmax(f_row)
                    if x_i[f_idx] == 0:
                        n = 2 * n
                    else:
                        n = 2 * n + 1
        return correct / X_eval.shape[0]


def Flow_OCT(data_id,D,k_folds):
    dt = flow_oct_tts(data_id, k_folds)
    df_train = dt.df_train
    df_cal = dt.df_cal
    df_test = dt.df_test
    _lambda = list(np.arange(0, 1.1, 0.1))
    cal_acc= []
    for l in _lambda:
        acc = []
        for i in range(k_folds):
            model = Flow_Main(df_train[i],df_cal[i],D,l)
            acc.append(model.accuracy_test)
        cal_acc.append(np.mean(acc))
    lambda_opt = _lambda[np.argmax(cal_acc)]
    
    acc_in = 0
    acc_out = 0
    for i in range(k_folds):
        train = pd.concat([df_train[i], df_cal[i]], axis=0).reset_index(drop=True)
        test = df_test[i]
        model = Flow_Main(train, test, D, lambda_opt)
        acc_in += model.accuracy_train
        acc_out += model.accuracy_test
    accuracy_in = acc_in / k_folds
    accuracy_out = acc_out / k_folds
    results = {
        'lambda_opt': float(lambda_opt),
        'train_accuracy': accuracy_in,
        'test_accuracy': accuracy_out}
    
    return results


def Benders_OCT(data_id,D,k_folds):
    dt = flow_oct_tts(data_id, k_folds)
    df_train = dt.df_train
    df_cal = dt.df_cal
    df_test = dt.df_test
    _lambda = list(np.arange(0, 1.1, 0.1))
    cal_acc= []
    for l in _lambda:
        acc = []
        for i in range(k_folds):
            model = Benders_Main(df_train[i],df_cal[i],D,l)
            acc.append(model.accuracy_test)
        cal_acc.append(np.mean(acc))
    lambda_opt = _lambda[np.argmax(cal_acc)]
    
    acc_in = 0
    acc_out = 0
    for i in range(k_folds):
        train = pd.concat([df_train[i], df_cal[i]], axis=0).reset_index(drop=True)
        test = df_test[i]
        model = Benders_Main(train, test, D, lambda_opt)
        acc_in += model.accuracy_train
        acc_out += model.accuracy_test
    accuracy_in = acc_in / k_folds
    accuracy_out = acc_out / k_folds
    results = {
        'lambda_opt': float(lambda_opt),
        'train_accuracy': accuracy_in,
        'test_accuracy': accuracy_out}
    
    return results