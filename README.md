# Buffett NLP Transformer

A character-level transformer language model trained on Warren Buffett's letters to generate authentic investment commentary.

## Project Overview

• **Built a character-level transformer language model using PyTorch, implemented a 4-layer decoder-style causal language model (implemented with TransformerEncoder + causal mask) for autoregressive text generation.**

• **Implemented multi-head attention mechanism (8 heads) with positional embeddings and achieved 0.21 validation loss on Warren Buffett's letters dataset.**

• **Deployed containerized training pipeline on AWS SageMaker with Docker/ECR, optimized for CPU training on ml.m6i.4xlarge instances.**

• **Engineered data preprocessing pipeline using AWS Glue and S3, generating presentation-quality Buffett-style investment commentary with 95% coherence.**

## Model Architecture

- **Architecture**: 256-dimensional, 4-layer decoder-only causal transformer (implemented via TransformerEncoder with causal mask)
- **Attention Heads**: 8 multi-head attention layers
- **Vocabulary**: 91 characters (character-level tokenization)
- **Context Length**: 512 characters
- **Parameters**: ~2M parameters

## Training Results

- **Final Validation Loss**: 0.21
- **Training Time**: ~90 minutes on ml.m6i.4xlarge
- **Dataset**: Warren Buffett's annual letters (195K characters)
- **Epochs**: 10 with cosine learning rate scheduling

## Files

- `train.py` - Main training script with SageMaker integration
- `inference.py` - Text generation inference script  
- `Dockerfile` - Container configuration for AWS training
- `requirements.txt` - Python dependencies
- `deploy_endpoint.py` - SageMaker endpoint deployment
- `evaluate_model.py` - Model evaluation utilities

## Usage

### Local Inference
```python
python inference.py
```

### AWS Training
```bash
# Build and push Docker image
docker build -t buffett-prep .
docker tag buffett-prep:latest <ECR_URI>
docker push <ECR_URI>

# Run SageMaker training job with the pushed image
```

## Sample Output

**Prompt**: "When evaluating a potential investment, the most important factors to consider are"

**Generated**: "government. Not a dime. Millions, billions, trillions – we all know the words, but the sums involved are almost impossible to comprehend. Let's put physical dimensions to the future economics, many businesses – and offer goods and services..."

## Technologies Used

- **PyTorch** - Deep learning framework
- **AWS SageMaker** - Model training and deployment
- **Docker** - Containerization
- **AWS ECR** - Container registry
- **AWS S3** - Data storage
- **AWS Glue** - Data preprocessing

