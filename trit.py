#!/usr/bin/env python3
"""
training.py
Train a Trit-Bit network for next-character prediction.
Usage:
    python training.py --data corpus.txt --epochs 20
"""
import argparse, os, numpy as np
from collections import Counter
from tritnet import TritNet   # put your TritNet class in tritnet.py

# 2-bit encodings for each weight
TRIT_TO_BITS = { -1: b'\x02', 0: b'\x00', 1: b'\x01' }
BITS_TO_TRIT = { 2: -1, 0: 0, 1: 1 }

def save_trits_binary(weights, path):
    flat = weights.flatten()
    with open(path, 'wb') as f:
        for w in flat: f.write(TRIT_TO_BITS[w])

def load_trits_binary(path, shape):
    raw = open(path, 'rb').read()
    return np.array([BITS_TO_TRIT[b] for b in raw], dtype=int).reshape(shape)

def text_to_ids(text):
    return np.frombuffer(text.encode('utf8'), dtype=np.uint8)

def batches(tokens, seq_len):
    for i in range(len(tokens)-seq_len):
        yield tokens[i:i+seq_len], tokens[i+1:i+seq_len+1]

def main(args):
    text = open(args.data, 'r', encoding='utf8').read().lower()
    text += '<EOF>'                        # end-of-file token once
    tokens = text_to_ids(text)              # each char is 0-255 int

    # Trit-Bit net: input = seq_len * 8 bits, output = 8 bits (next char)
    n_input  = args.seq_len * 8
    n_output = 8
    net = TritNet(n_input=n_input, n_output=n_output,
                  activation_codes=[0]*n_output)  # XOR gates by default

    if args.resume and os.path.exists(args.resume):
        net.weights = load_trits_binary(args.resume, net.weights.shape)

    for epoch in range(args.epochs):
        loss_sum = 0
        for xseq, yseq in batches(tokens, args.seq_len):
            # Convert each char to its 8-bit binary representation
            xbits = np.unpackbits(np.array(xseq, dtype=np.uint8)).reshape(-1)
            ybits = np.unpackbits(np.array(yseq[-1:], dtype=np.uint8)).reshape(-1)
            loss_sum += net.train_epoch([xbits], [ybits], batch_size=1, shuffle=False)
        print(f"Epoch {epoch+1}: avg Hamming loss {loss_sum/len(tokens):.4f}")
        save_trits_binary(net.weights, args.save)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Local text file (UTF-8).")
    p.add_argument("--seq_len", type=int, default=8, help="Characters per input sequence.")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--save", default="weights.bin", help="Where to save weights.")
    p.add_argument("--resume", help="Resume from existing weights.bin")
    args = p.parse_args()
    main(args)
