import torch
import os
from src.models.architectures import BigramModel, AttentionModel, MultiHeadModel, FFNModel, BlockModel, FinalGPT

# Hyperparameters
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

# Load data
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
decode = lambda l: ''.join([itos[i] for i in l])

# Load Models
models_to_compare = {}

print("Loading Models...")

# 1. Bigram
if os.path.exists('models/bigram.pth'):
    m = BigramModel(vocab_size).to(device)
    m.load_state_dict(torch.load('models/bigram.pth', map_location=device))
    models_to_compare['Bigram'] = m

# 2. V1 Attention
if os.path.exists('models/v1_attention.pth'):
    m = AttentionModel(vocab_size, 32, 8, device=device).to(device)
    m.load_state_dict(torch.load('models/v1_attention.pth', map_location=device))
    models_to_compare['V1 (1 Head)'] = m

# 3. V2 Multi-Head
if os.path.exists('models/v2_multihead.pth'):
    m = MultiHeadModel(vocab_size, 32, 4, 8, device=device).to(device)
    m.load_state_dict(torch.load('models/v2_multihead.pth', map_location=device))
    models_to_compare['V2 (4 Heads)'] = m

# 4. V3 FFN
if os.path.exists('models/v3_ffn.pth'):
    m = FFNModel(vocab_size, 32, 4, 8, device=device).to(device)
    m.load_state_dict(torch.load('models/v3_ffn.pth', map_location=device))
    models_to_compare['V3 (FFN)'] = m

# 5. V4 Block
if os.path.exists('models/v4_block.pth'):
    m = BlockModel(vocab_size, 32, 4, 8, device=device).to(device)
    m.load_state_dict(torch.load('models/v4_block.pth', map_location=device))
    models_to_compare['V4 (1 Block)'] = m

# 6. Final GPT
if os.path.exists('models/gpt_final.pth'):
    m = FinalGPT(vocab_size, 384, 6, 6, 256, device=device).to(device)
    m.load_state_dict(torch.load('models/gpt_final.pth', map_location=device))
    models_to_compare['Full GPT'] = m

# Compare
print("\n" + "="*50)
print("GPT COMPARISON TOOL")
print("="*50 + "\n")

context = torch.zeros((1, 1), dtype=torch.long, device=device)
for name, model in models_to_compare.items():
    print(f"--- MODEL: {name} ---")
    model.eval()
    with torch.no_grad():
        gen_text = decode(model.generate(context, max_new_tokens=400)[0].tolist())
        print(gen_text)
    print("\n" + "-"*30 + "\n")
