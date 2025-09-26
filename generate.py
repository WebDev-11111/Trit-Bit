#!/usr/bin/env python3
import numpy as np
from tritnet import TritNet
from training import load_trits_binary     # re-use the loader

def text_to_bits(s):
    return np.unpackbits(np.frombuffer(s.encode("utf8"), dtype=np.uint8))

def bits_to_char(bits8):
    return bytes([np.packbits(bits8)[0]]).decode('utf8', errors='ignore')

# Load network with the same architecture you trained
SEQ_LEN = 16      # must match what you trained with
net = TritNet(n_input=SEQ_LEN*8, n_output=8, activation_codes=[0]*8)
net.weights = load_trits_binary("weights.bin", net.weights.shape)

def generate(seed_text, length=200):
    context = seed_text
    for _ in range(length):
        # convert last SEQ_LEN chars to bits
        ctx = context[-SEQ_LEN:]
        # pad if shorter
        ctx = ctx.rjust(SEQ_LEN, "\0")
        xbits = text_to_bits(ctx)
        ybits = net.forward(xbits)
        next_char = bits_to_char(ybits)
        context += next_char
    return context

if __name__ == "__main__":
    print(generate("hello world ", length=100))
