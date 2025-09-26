"""
tritnet.py
Implements the Trit-Bit neural net:
 - Weights in {-1,0,1}
 - Per-neuron activation code:  1 = AND, 0 = XOR, -1 = OR
 - Inputs are binary vectors
 - Hamming loss
 - Simple greedy discrete update with mini-batching
"""
import numpy as np
import random
from collections import Counter, defaultdict

class TritNet:
    def __init__(self, n_input, n_output, activation_codes=None):
        self.n_input = n_input
        self.n_output = n_output
        # random ternary weights
        self.weights = np.random.choice([-1,0,1], size=(n_output, n_input))
        # activation for each output neuron
        if activation_codes is None:
            self.activation = np.random.choice([-1,0,1], size=n_output)
        else:
            self.activation = np.array(activation_codes, dtype=int)

    # ---------- forward pass ----------
    def forward(self, x):
        """
        x: 1-D binary array of length n_input
        """
        x = np.array(x, dtype=int)
        out = np.zeros(self.n_output, dtype=int)
        for j in range(self.n_output):
            w = self.weights[j]
            act = self.activation[j]
            considered = []
            for i, wi in enumerate(w):
                if wi == 1:   # normal input
                    considered.append(int(x[i]))
                elif wi == -1:  # NOT input
                    considered.append(int(1 - x[i]))
                # wi == 0 => ignore
            if len(considered) == 0:
                out[j] = 0
            else:
                s = sum(considered)
                if act == 1:       # AND
                    out[j] = 1 if s == len(considered) else 0
                elif act == -1:    # OR
                    out[j] = 1 if s >= 1 else 0
                elif act == 0:     # XOR (odd parity)
                    out[j] = 1 if (s % 2 == 1) else 0
                else:
                    raise ValueError("Invalid activation code")
        return out

    # ---------- loss ----------
    def loss_hamming(self, X, Y):
        total = 0
        for x, y in zip(X, Y):
            total += np.sum(np.abs(self.forward(x) - np.array(y)))
        return total, total / len(X)

    # ---------- training ----------
    def greedy_update_sample(self, x, y):
        """
        Try individual weight flips to reduce single-sample error.
        Return dict of proposed weight changes {(j,i): new_value}.
        """
        proposals = {}
        x = np.array(x, dtype=int)
        y = np.array(y, dtype=int)
        pred = self.forward(x)
        for j in range(self.n_output):
            if pred[j] == y[j]:
                continue
            for i in range(self.n_input):
                current = self.weights[j,i]
                best = current
                best_err = 1
                for cand in (-1,0,1):
                    if cand == current: continue
                    saved = self.weights[j,i]
                    self.weights[j,i] = cand
                    err = int(self.forward(x)[j] != y[j])
                    self.weights[j,i] = saved
                    if err < best_err:
                        best_err, best = err, cand
                if best != current:
                    proposals[(j,i)] = best
        return proposals

    def apply_majority(self, proposals_list):
        votes = defaultdict(list)
        for prop in proposals_list:
            for key,val in prop.items():
                votes[key].append(val)
        for (j,i),vals in votes.items():
            c = Counter(vals).most_common()
            if c and self.weights[j,i] != c[0][0]:
                self.weights[j,i] = c[0][0]

    def train_epoch(self, X, Y, batch_size=1, shuffle=True):
        """
        X, Y: lists of binary vectors
        Returns average Hamming loss after the epoch.
        """
        idx = list(range(len(X)))
        if shuffle:
            random.shuffle(idx)
        for start in range(0, len(X), batch_size):
            batch_idx = idx[start:start+batch_size]
            proposals = []
            for k in batch_idx:
                proposals.append(self.greedy_update_sample(X[k], Y[k]))
            self.apply_majority(proposals)
        total, avg = self.loss_hamming(X, Y)
        return avg
