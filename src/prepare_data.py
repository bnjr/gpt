# prepare_data.py
import torch

# Load the dataset
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print(f"Length of dataset in characters: {len(text)}")

# Look at the first 200 characters
print("First 200 characters of the dataset:")
print(text[:200])

# All the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Unique characters: {''.join(chars)}")
print(f"Vocabulary size: {vocab_size}")

# Create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Let's test it
test_string = "hello world"
encoded = encode(test_string)
decoded = decode(encoded)
print(f"Test string: '{test_string}'")
print(f"Encoded: {encoded}")
print(f"Decoded: '{decoded}'")

# Encode the entire dataset and store it into a torch.Tensor
data = torch.tensor(encode(text), dtype=torch.long)
print(f"Data shape: {data.shape}, dtype: {data.dtype}")
print(f"First 100 encoded tokens: {data[:100]}")

# Split up the data into train and validation sets
n = int(0.9 * len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

print(f"Train data size: {len(train_data)}")
print(f"Val data size: {len(val_data)}")
