from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import torch
import os
from src.models.architectures import BigramModel, AttentionModel, MultiHeadModel, FFNModel, BlockModel, FinalGPT

# --- 1. INITIALIZATION ---

app = FastAPI(title="GPT Model API", description="Serves various iterations of the GPT model.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = 'mps' if torch.backends.mps.is_available() else 'cpu'

# --- 2. TOKENIZATION & DATA ---

with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
decode = lambda l: ''.join([itos[i] for i in l])

# --- 3. API SERVER LOGIC ---

models = {}

@app.on_event("startup")
def load_models():
    # 1. Load the Bigram baseline
    if os.path.exists('models/bigram.pth'):
        m = BigramModel(vocab_size).to(device)
        m.load_state_dict(torch.load('models/bigram.pth', map_location=device))
        models['bigram'] = m
    
    # 2. Load the Single-Head Attention model (Iteration 1)
    if os.path.exists('models/v1_attention.pth'):
        m = AttentionModel(vocab_size, 32, 8, device=device).to(device)
        m.load_state_dict(torch.load('models/v1_attention.pth', map_location=device))
        models['v1_attention'] = m
    
    # 3. Load the Multi-Head Attention model (Iteration 2)
    if os.path.exists('models/v2_multihead.pth'):
        m = MultiHeadModel(vocab_size, 32, 4, 8, device=device).to(device)
        m.load_state_dict(torch.load('models/v2_multihead.pth', map_location=device))
        models['v2_multihead'] = m

    # 4. Load the FFN model (Iteration 3)
    if os.path.exists('models/v3_ffn.pth'):
        m = FFNModel(vocab_size, 32, 4, 8, device=device).to(device)
        m.load_state_dict(torch.load('models/v3_ffn.pth', map_location=device))
        models['v3_ffn'] = m

    # 5. Load the Single Block model (Iteration 4)
    if os.path.exists('models/v4_block.pth'):
        m = BlockModel(vocab_size, 32, 4, 8, device=device).to(device)
        m.load_state_dict(torch.load('models/v4_block.pth', map_location=device))
        models['v4_block'] = m
    
    # 6. Load the Full GPT Model (Final Iteration)
    if os.path.exists('models/gpt_final.pth'):
        m = FinalGPT(vocab_size, 384, 6, 6, 256, device=device).to(device)
        m.load_state_dict(torch.load('models/gpt_final.pth', map_location=device))
        models['gpt'] = m

@app.get("/generate")
def generate(model_name: str, length: int = 200, prompt: str = ""):
    if model_name not in models:
        return {"error": f"Model '{model_name}' not found. Available: {list(models.keys())}"}
    
    m = models[model_name]
    m.eval()
    
    # Process prompt: encode only characters that exist in our vocabulary
    if prompt:
        context_ids = [stoi[c] for c in prompt if c in stoi]
        if not context_ids:
            # If no characters matched, fall back to zeros
            context = torch.zeros((1, 1), dtype=torch.long, device=device)
        else:
            context = torch.tensor([context_ids], dtype=torch.long, device=device)
    else:
        context = torch.zeros((1, 1), dtype=torch.long, device=device)
    
    with torch.no_grad():
        gen_ids = m.generate(context, max_new_tokens=length)[0].tolist()
        return {"text": decode(gen_ids)}

@app.get("/models")
def get_available_models():
    return [
        {"id": name, **model.get_metadata()}
        for name, model in models.items()
    ]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
