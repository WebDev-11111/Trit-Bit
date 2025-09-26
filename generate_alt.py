#!/usr/bin/env python3
"""
generate_alt.py
Generate text from a trained TritNetAlt model.
Make sure the SEQ_LEN and weights path match the training run.
"""
import numpy as np
from tritnet_alt import TritNetAlt as TritNet          # use the Alt version
from trit_alt import load_trits_binary                 # reuse the binary loader

def text_to_bits(s: str) -> np.ndarray:
    """Convert a string to a flat array of 0/1 bits (8 bits per char)."""
    return np.unpackbits(np.frombuffer(s.encode("utf8"), dtype=np.uint8))

def bits_to_char(bits8: np.ndarray) -> str:
    """Convert an 8-element array of bits to a single UTF-8 character."""
    return bytes([np.packbits(bits8)[0]]).decode('utf8', errors='ignore')

# ==== configure to match your training run ====
SEQ_LEN = 16            # must match --seq_len used in training
WEIGHTS_PATH = "weights.bin"

# Load the trained network
net = TritNet(n_input=SEQ_LEN * 8,
              n_output=8,
              activation_codes=[0] * 8)    # XOR activations
net.weights = load_trits_binary(WEIGHTS_PATH, net.weights.shape)

def generate(seed_text: str, length: int = 200) -> str:
    """
    Generate `length` new characters, seeded with seed_text.
    """
    context = seed_text
    for _ in range(length):
        # Take the last SEQ_LEN characters of context, left-pad with NULs if needed
        ctx = context[-SEQ_LEN:]
        ctx = ctx.rjust(SEQ_LEN, "\0")
        xbits = text_to_bits(ctx)
        ybits = net.forward(xbits)
        next_char = bits_to_char(ybits)
        context += next_char
    return context

if __name__ == "__main__":
    # Example: generate 100 chars starting with "hello world "
    print(generate("hello world ", length=100))
