import os, io, math, torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from torch.cuda.amp import autocast, GradScaler

# No SageMaker SDK required inside the training script

# ---------- Dataset ----------
class BuffettDataset(Dataset):
    def __init__(self, local_dir):
        self.text = ""

        print(f"Loading training data from directory: {local_dir}")
        num_files = 0
        for root, _, files in os.walk(local_dir):
            for fname in files:
                if fname.endswith('.txt'):
                    path = os.path.join(root, fname)
                    try:
                        with open(path, 'r', encoding='utf-8') as f:
                            self.text += f.read() + "\n"
                            num_files += 1
                    except Exception as e:
                        print(f"Warning: failed to read {path}: {e}")
        print(f"Loaded {num_files} text files. Total chars: {len(self.text)}")

        if not self.text:
            raise ValueError("No text data loaded. Ensure your channel contains .txt files or your S3 prefix has .txt objects.")

        chars = sorted(set(self.text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.data = torch.tensor([self.stoi[c] for c in self.text], dtype=torch.long)

    def __len__(self):
        return len(self.data) - 64
    def __getitem__(self, idx):
        return (self.data[idx:idx+64], self.data[idx+1:idx+65])

# ---------- Model ----------
class MiniTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=2, max_seq_len=512, dropout=0.1):
        super().__init__()
        print(f"Initializing MiniTransformer with vocab_size={vocab_size}, d_model={d_model}")
        self.embed = nn.Embedding(vocab_size, d_model)
        print("Created embedding layer")
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        print("Created positional embedding layer")
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dropout=dropout)
        print("Created transformer encoder layer")
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        print("Created transformer encoder")
        self.ln_f = nn.LayerNorm(d_model)
        print("Created layer norm")
        self.fc = nn.Linear(d_model, vocab_size, bias=False)
        print("Created final linear layer")
        # Weight tying improves quality and reduces params
        self.fc.weight = self.embed.weight
        print("Applied weight tying")

    def forward(self, x):
        # x: (batch, seq)
        bsz, seqlen = x.size()
        pos = torch.arange(0, seqlen, device=x.device).unsqueeze(0).expand(bsz, seqlen)
        x = self.embed(x) + self.pos_embed(pos)
        # causal mask shape expected by TransformerEncoder: (seq, seq)
        causal_mask = torch.triu(torch.ones(seqlen, seqlen, device=x.device), diagonal=1).bool()
        x = self.encoder(x, mask=causal_mask)
        x = self.ln_f(x)
        return self.fc(x)

# ---------- Train ----------
def main():
    # Enhanced SageMaker environment detection
    is_sagemaker = (
        os.environ.get("SM_MODEL_DIR") is not None or
        os.environ.get("SM_TRAINING_ENV") is not None or
        os.path.exists("/opt/ml/input") or
        any(k.startswith("SM_") for k in os.environ.keys())
    )
    
    print(f"Running in SageMaker: {is_sagemaker}")
    print(f"Environment variables: {[k for k in os.environ.keys() if k.startswith('SM_')]}")
    
    # Determine data directory
    data_dir = None
    # 1) In SageMaker, require an input channel
    if is_sagemaker:
        # Prefer explicitly named TRAIN channel if present
        train_chan = os.environ.get("SM_CHANNEL_TRAIN")
        if train_chan and os.path.isdir(train_chan):
            data_dir = train_chan
            print(f"Using SM_CHANNEL_TRAIN: {data_dir}")
        # Otherwise accept any SM_CHANNEL_*
        if data_dir is None:
            for k, v in os.environ.items():
                if k.startswith("SM_CHANNEL_") and os.path.isdir(v):
                    data_dir = v
                    print(f"Using channel {k}: {data_dir}")
                    break
        # Fallback to standard SageMaker input paths
        if data_dir is None:
            base = "/opt/ml/input/data"
            print(f"Checking base directory: {base}")
            if os.path.isdir(base):
                subs = [os.path.join(base, d) for d in os.listdir(base)]
                subs = [d for d in subs if os.path.isdir(d)]
                print(f"Found subdirectories: {subs}")
                if subs:
                    data_dir = subs[0]
                    print(f"Using first subdirectory: {data_dir}")
        # If still no data directory found, provide more helpful error
        if not data_dir:
            print("Available environment variables:")
            for k, v in os.environ.items():
                if k.startswith("SM_"):
                    print(f"  {k} = {v}")
            print("Checking for /opt/ml/input/data structure...")
            if os.path.exists("/opt/ml/input"):
                for root, dirs, files in os.walk("/opt/ml/input"):
                    print(f"  {root}: dirs={dirs}, files={files[:5]}")  # Limit file listing
            raise ValueError("No SageMaker input channel found. Add a channel (e.g., 'train') pointing to your S3 data with Input mode=File.")
    # 2) Locally, require a path as first CLI arg
    else:
        if len(os.sys.argv) > 1:
            data_dir = os.sys.argv[1]
        if not data_dir or not os.path.isdir(data_dir):
            raise ValueError("Provide a local data directory as the first CLI argument, containing .txt files.")

    print(f"Using data directory: {data_dir}")
    ds = BuffettDataset(local_dir=data_dir)
    print(f"Dataset created with {len(ds)} samples")
    
    # train/val split
    val_frac = float(os.environ.get("VAL_FRAC", 0.1))
    val_size = int(len(ds) * val_frac)
    train_size = len(ds) - val_size
    train_ds, val_ds = random_split(ds, [train_size, val_size])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Optimized for CPU training - balance speed and performance  
    if is_sagemaker:
        batch_size = int(os.environ.get("BATCH_SIZE", 256))  # Larger batch for more vCPUs
        num_workers = int(os.environ.get("NUM_WORKERS", 16))  # Utilize all cores (m6i.4xlarge has 16 vCPUs)
        epochs = int(os.environ.get("EPOCHS", 10))  # More epochs since training will be faster
    else:
        batch_size = int(os.environ.get("BATCH_SIZE", 16))  # Smaller for local testing
        num_workers = int(os.environ.get("NUM_WORKERS", 1))  # 1 worker for local
        epochs = int(os.environ.get("EPOCHS", 2))  # Fewer epochs for local testing
    
    pin_memory = device.type == "cuda"
    print(f"Device: {device}, Batch size: {batch_size}, Workers: {num_workers}, Epochs: {epochs}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    print("MiniTransformer model creation")
    print(f"Creating model with vocab_size={len(ds.stoi)}")
    
    # Model architecture hyperparameters - balanced for CPU training
    d_model = int(os.environ.get("D_MODEL", 256))  # Balanced for CPU efficiency
    nhead = int(os.environ.get("NHEAD", 8))       # Keep 8 heads for quality
    num_layers = int(os.environ.get("NUM_LAYERS", 4))  # Moderate depth for CPU
    dropout = float(os.environ.get("DROPOUT", 0.1))
    max_seq_len = int(os.environ.get("MAX_SEQ_LEN", 512))
    
    print(f"Model config: d_model={d_model}, nhead={nhead}, num_layers={num_layers}")
    model = MiniTransformer(
        vocab_size=len(ds.stoi),
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        dropout=dropout
    )
    print("Model created, moving to device")
    model.to(device)
    print("Model moved to device")
    loss_fn = nn.CrossEntropyLoss()
    # Optimized learning rate for CPU training with moderate epochs
    opt = torch.optim.AdamW(model.parameters(), lr=float(os.environ.get("LR", 5e-4)), weight_decay=0.1)
    print("Optimizer created")
    # Scheduler: linear warmup then cosine decay
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(os.environ.get("WARMUP_STEPS", max(10, 0.05 * total_steps)))
    print(f"Total steps: {total_steps}, Warmup steps: {warmup_steps}")

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    use_amp = device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)
    grad_clip_norm = float(os.environ.get("GRAD_CLIP", 1.0))
    print(f"Using AMP: {use_amp}, Device: {device}")
    
    # Set CPU threading for better performance
    if device.type == "cpu":
        # Default to 16 threads for ml.m6i.4xlarge, allow override via env var
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 16)))
        print(f"Set CPU threads to: {torch.get_num_threads()}")

    global_step = 0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
            
            if use_amp:
                scaler.scale(loss).backward()
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                opt.step()
            scheduler.step()
            running_loss += loss.item()
            global_step += 1

        avg_train_loss = running_loss / max(1, len(train_loader))

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with autocast(enabled=use_amp):
                    logits = model(x)
                    loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
                val_loss += loss.item()
        avg_val_loss = val_loss / max(1, len(val_loader))

        print(f"epoch {epoch} train_loss {avg_train_loss:.4f} val_loss {avg_val_loss:.4f} lr {scheduler.get_last_lr()[0]:.2e}")

    # Save model - use SageMaker path if available, otherwise local
    if is_sagemaker:
        model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
        model_path = os.path.join(model_dir, "model.pt")
    else:
        model_dir = "models"  # Local directory for non-SageMaker runs
        model_path = os.path.join(model_dir, "model.pt")
    
    os.makedirs(model_dir, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "stoi": ds.stoi,
        "itos": ds.itos,
        "vocab_size": len(ds.stoi),
        "d_model": 128,
        "nhead": 4,
        "num_layers": 2
    }, model_path)
    print(f"Model saved to: {model_path}")

    # Simple generation demo (optional): uses ENV PROMPT if provided
    prompt = os.environ.get("PROMPT")
    if prompt:
        print(generate_text(model, prompt, stoi=ds.stoi, itos=ds.itos, device=device))


@torch.no_grad()
def generate_text(model, prompt, stoi, itos, device, max_new_tokens=200, temperature=1.0, top_k=50):
    model.eval()
    # encode prompt to ids (char-level)
    ids = torch.tensor([[stoi.get(ch, 0) for ch in prompt]], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        logits = model(ids[:, -64:])  # use last context window
        logits = logits[:, -1, :] / max(1e-8, temperature)
        if top_k is not None and top_k > 0:
            top_vals, top_idx = torch.topk(logits, k=min(top_k, logits.size(-1)))
            probs = torch.zeros_like(logits).scatter_(1, top_idx, torch.softmax(top_vals, dim=-1))
        else:
            probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)
    out = ''.join(itos[i.item()] for i in ids[0])
    return out

# Removed create_sagemaker_training_job for simplicity

if __name__ == "__main__":
    main()
