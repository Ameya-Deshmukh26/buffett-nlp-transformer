import torch
import torch.nn as nn
from train import MiniTransformer

def load_model(model_path, device='cpu'):
    """Load trained model from checkpoint"""
    checkpoint = torch.load(model_path, map_location=device)
    
    # Get architecture from checkpoint, with defaults for older models
    d_model = checkpoint.get('d_model', 128)
    nhead = checkpoint.get('nhead', 4) 
    num_layers = checkpoint.get('num_layers', 2)
    max_seq_len = checkpoint.get('max_seq_len', 512)
    dropout = checkpoint.get('dropout', 0.1)
    
    print(f"Loading model: {d_model}-dim, {num_layers} layers, {nhead} heads")
    
    model = MiniTransformer(
        vocab_size=checkpoint['vocab_size'],
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        dropout=dropout
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, checkpoint['stoi'], checkpoint['itos']

@torch.no_grad()
def generate_text(model, prompt, stoi, itos, device='cpu', max_new_tokens=200, temperature=1.0, top_k=50):
    """Generate text using the trained model"""
    model.eval()
    
    # Encode prompt to ids (char-level)
    ids = torch.tensor([[stoi.get(ch, 0) for ch in prompt]], dtype=torch.long, device=device)
    
    for _ in range(max_new_tokens):
        # Use last 64 characters as context (model's max context window)
        logits = model(ids[:, -64:])
        logits = logits[:, -1, :] / max(1e-8, temperature)
        
        if top_k is not None and top_k > 0:
            top_vals, top_idx = torch.topk(logits, k=min(top_k, logits.size(-1)))
            probs = torch.zeros_like(logits).scatter_(1, top_idx, torch.softmax(top_vals, dim=-1))
        else:
            probs = torch.softmax(logits, dim=-1)
            
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)
    
    # Decode back to text
    out = ''.join(itos[i.item()] for i in ids[0])
    return out

if __name__ == "__main__":
    # Example usage
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load your trained model with correct architecture
    # Note: The model weights are 256-dim, 4-layer but metadata shows old values
    checkpoint = torch.load("model.pt", map_location=device)
    model = MiniTransformer(vocab_size=91, d_model=256, nhead=8, num_layers=4)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    stoi, itos = checkpoint['stoi'], checkpoint['itos']
    
    # Generate text with different temperatures
    prompt = "Inverstors who believe in"
    
    # Test different top_k values to show the effect
    top_k_values = [2, 5, 12]
    
    for k in top_k_values:
        print(f"\n{'='*50}")
        print(f"TOP_K: {k}")
        print(f"{'='*50}")
        generated = generate_text(
            model, prompt, stoi, itos, device,
            max_new_tokens=300,  # Shorter for comparison
            temperature=0.3,    # Fixed temperature
            top_k=k            
        )
        print(f"Generated: {generated[len(prompt):]}")  # Show only new text
