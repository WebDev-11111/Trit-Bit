#!/usr/bin/env python3
"""
trit_alt.py
Train a Trit-Bit network for next-character prediction using
the TritNetAlt class (full 0→1→-1→0 cyclic error flip).

Usage:
    python trit_alt.py --data corpus.txt --epochs 20
"""
import argparse, os, numpy as np
from collections import Counter
from tritnet_alt import TritNetAlt as TritNet   # <-- use the new Alt version

# 2-bit encodings for each weight value (-1,0,1)
TRIT_TO_BITS = { -1: b'\x02', 0: b'\x00', 1: b'\x01' }
BITS_TO_TRIT = { 2: -1, 0: 0, 1: 1 }

def save_trits_binary(weights, path):
    """Store weights as 1 byte per weight (2 bits used)."""
    flat = weights.flatten()
    with open(path, 'wb') as f:
        for w in flat:
            f.write(TRIT_TO_BITS[w])

def load_trits_binary(path, shape):
    raw = open(path, 'rb').read()
    return np.array([BITS_TO_TRIT[b] for b in raw], dtype=int).reshape(shape)

def text_to_ids(text):
    """Convert UTF-8 text to array of byte values (0-255)."""
    return np.frombuffer(text.encode('utf8'), dtype=np.uint8)

def batches(tokens, seq_len):
    """Yield overlapping (input, target) pairs of given length."""
    for i in range(len(tokens) - seq_len):
        yield tokens[i:i+seq_len], tokens[i+1:i+seq_len+1]

def main(args):
    # Load and prepare data
    text = open(args.data, 'r', encoding='utf8').read().lower()
    text += '<EOF>'                         # mark dataset end
    tokens = text_to_ids(text)

    # Trit-Bit net: input = seq_len * 8 bits, output = 8 bits (next char)
    n_input  = args.seq_len * 8
    n_output = 8
    net = TritNet(n_input=n_input,
                  n_output=n_output,
                  activation_codes=[0]*n_output)  # XOR activations by default

    # Resume from existing weights if provided
    if args.resume and os.path.exists(args.resume):
        net.weights = load_trits_binary(args.resume, net.weights.shape)
        print(f"Resumed from {args.resume}")

    # Training loop
    for epoch in range(args.epochs):
        loss_sum = 0.0
        for xseq, yseq in batches(tokens, args.seq_len):
            # Convert each char to its 8-bit binary representation
            xbits = np.unpackbits(np.array(xseq, dtype=np.uint8)).reshape(-1)
            ybits = np.unpackbits(np.array(yseq[-1:], dtype=np.uint8)).reshape(-1)
            loss_sum += net.train_epoch([xbits], [ybits],
                                        batch_size=1, shuffle=False)
        avg_loss = loss_sum / len(tokens)
        print(f"Epoch {epoch+1}: avg Hamming loss {avg_loss:.4f}")
        save_trits_binary(net.weights, args.save)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Local text file (UTF-8).")
    p.add_argument("--seq_len", type=int, default=8,
                   help="Characters per input sequence.")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--save", default="weights.bin",
                   help="Where to save weights.")
    p.add_argument("--resume",
                   help="Resume from existing weights.bin")
    args = p.parse_args()
    main(args)
