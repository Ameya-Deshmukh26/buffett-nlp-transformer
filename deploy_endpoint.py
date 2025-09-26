import boto3
import sagemaker
from sagemaker.pytorch import PyTorchModel

def deploy_model(model_data_url, role_arn, instance_type='ml.t2.medium'):
    """Deploy trained model as SageMaker endpoint"""
    
    # Create PyTorch model
    pytorch_model = PyTorchModel(
        model_data=model_data_url,  # S3 path to your model.tar.gz
        role=role_arn,
        framework_version='2.4.1',
        py_version='py310',
        entry_point='inference.py',  # Your inference script
        source_dir='.',
    )
    
    # Deploy to endpoint
    predictor = pytorch_model.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name='buffett-text-generator'
    )
    
    return predictor

# Usage example:
# predictor = deploy_model(
#     model_data_url='s3://your-bucket/model.tar.gz',
#     role_arn='arn:aws:iam::992382561705:role/Sagemaker'
# )
# 
# # Generate text
# result = predictor.predict({
#     'prompt': 'The best investment strategy is',
#     'max_tokens': 200,
#     'temperature': 0.8
# })

