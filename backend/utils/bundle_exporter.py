import torch
import yaml
import os
import pickle
from typing import Dict, Any, Optional

def export_to_bundle(
    model: torch.nn.Module, 
    vocab: Any, 
    config: Dict[str, Any], 
    target_dir: str, 
    use_torchscript: bool = True
):
    """
    Exports a model and its vocabulary into a standardized Bundle folder.
    
    Args:
        model: The PyTorch model instance.
        vocab: The Vocabulary instance (or a dict with stoi/itos).
        config: Metadata like name, description, and hyperparameters.
        target_dir: Where to create the bundle (e.g., 'backend/models/my-model').
        use_torchscript: If True, saves as a universal model.pt (recommended).
    """
    os.makedirs(target_dir, exist_ok=True)
    
    # 1. Save Config
    config_path = os.path.join(target_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)
        
    # 2. Save Vocabulary (Pickle is default for Python-to-Python)
    vocab_path = os.path.join(target_dir, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
        
    # 3. Save Model
    if use_torchscript:
        model.eval()
        # Create a dummy input for tracing (assumes [batch, seq])
        # Note: If tracing fails, students can use scripting instead.
        try:
            example_input = torch.zeros((1, 1), dtype=torch.long)
            traced_model = torch.jit.trace(model.cpu(), example_input)
            traced_model.save(os.path.join(target_dir, "model.pt"))
            print(f"Exported TorchScript model to {target_dir}/model.pt")
        except Exception as e:
            print(f"Tracing failed, attempting to script instead: {e}")
            scripted_model = torch.jit.script(model.cpu())
            scripted_model.save(os.path.join(target_dir, "model.pt"))
            print(f"Exported Scripted model to {target_dir}/model.pt")
    else:
        # Save state dict only
        weights_path = os.path.join(target_dir, "weights.pth")
        state_dict = model.state_dict()
        torch.save(state_dict, weights_path)
        print(f"Exported weights to {target_dir}/weights.pth")

if __name__ == "__main__":
    print("This utility is meant to be imported into your training script.")
    print("Example usage:")
    print("from bundle_exporter import export_to_bundle")
    print("export_to_bundle(model, vocab, {'name': 'My Model'}, 'models/my-bundle')")
