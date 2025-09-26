import torch
from inference import load_model, generate_text

def evaluate_model(model_path):
    """Evaluate the trained model with various prompts"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stoi, itos = load_model(model_path, device)
    
    test_prompts = [
        "The stock market is",
        "When investing, always remember",
        "Berkshire Hathaway's success comes from",
        "The key to value investing is",
        "In times of market volatility,",
        "Charlie Munger and I believe that"
    ]
    
    print("=== Model Evaluation ===\n")
    
    for prompt in test_prompts:
        print(f"Prompt: '{prompt}'")
        generated = generate_text(
            model, prompt, stoi, itos, device,
            max_new_tokens=150,
            temperature=0.7,
            top_k=40
        )
        
        # Extract just the new text (after the prompt)
        new_text = generated[len(prompt):].strip()
        print(f"Generated: {new_text}")
        print("-" * 80)

if __name__ == "__main__":
    evaluate_model("models/model.pt")

