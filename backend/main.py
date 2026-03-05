import torch
import os
import json
import yaml
import glob
import sys
import traceback
import importlib.util
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model import RNNModel
from vocab import Vocabulary
from typing import List, Optional, Dict, Any

# Pickle compatibility hack:
import vocab
sys.modules['vocabulary'] = vocab

app = FastAPI()

# Enable CORS for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
model = None
vocab_inst = None # Renamed to avoid 'vocab' module collision
current_config = {}
MODELS_DIR = "models"

def get_available_models():
    """
    Scans for Model Bundles (subfolders in MODELS_DIR).
    """
    models = []
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR, exist_ok=True)
        return models

    # Scan for directories
    for entry in os.scandir(MODELS_DIR):
        if entry.is_dir():
            config_path = os.path.join(entry.path, "config.yaml")
            if os.path.exists(config_path):
                try:
                    with open(config_path, "r") as f:
                        conf = yaml.safe_load(f)
                        models.append({
                            "id": entry.name,
                            "name": conf.get("name", entry.name),
                            "description": conf.get("description", "")
                        })
                except Exception as e:
                    print(f"Error loading bundle {entry.name}: {e}")
    
    # Backward compatibility: loose .yaml/.yml files
    for file in glob.glob(os.path.join(MODELS_DIR, "*.yaml")) + glob.glob(os.path.join(MODELS_DIR, "*.yml")):
        model_id = os.path.splitext(os.path.basename(file))[0]
        # Skip if already added via directory
        if any(m["id"] == model_id for m in models):
            continue
            
        with open(file, "r") as f:
            try:
                conf = yaml.safe_load(f)
                models.append({
                    "id": model_id,
                    "name": conf.get("name", model_id),
                    "description": conf.get("description", "")
                })
            except Exception as e:
                print(f"Error loading {file}: {e}")
                
    return models

def load_tokenizer_plugin(bundle_path: str):
    """
    Loads a custom tokenizer from tokenizer.py if it exists.
    """
    plugin_path = os.path.join(bundle_path, "tokenizer.py")
    if os.path.exists(plugin_path):
        try:
            spec = importlib.util.spec_from_file_location("custom_tokenizer", plugin_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if hasattr(module, "tokenize"):
                return module.tokenize
        except Exception as e:
            print(f"Error loading tokenizer plugin from {plugin_path}: {e}")
    return None

def load_resources(model_id: str = "default"):
    global model, vocab_inst, current_config
    
    bundle_path = os.path.join(MODELS_DIR, model_id)
    config_path = os.path.join(bundle_path, "config.yaml")
    
    # Backward compatibility fallback
    is_bundle = os.path.isdir(bundle_path) and os.path.exists(config_path)
    if not is_bundle:
        # Fallback to loose file
        config_path = os.path.join(MODELS_DIR, f"{model_id}.yaml")
        if not os.path.exists(config_path):
            config_path = os.path.join(MODELS_DIR, f"{model_id}.yml")
        
        if not os.path.exists(config_path):
            # Absolute fallback to 'default' bundle or file
            model_id = "default"
            bundle_path = os.path.join(MODELS_DIR, "default")
            config_path = os.path.join(bundle_path, "config.yaml")
            if not os.path.exists(config_path):
                config_path = os.path.join(MODELS_DIR, "default.yaml")

    with open(config_path, "r") as f:
        current_config = yaml.safe_load(f)
    
    # 1. Load Vocabulary
    # Bundle expects vocab.json/vocab.pkl inside, loose file uses relative paths
    v_path = os.path.join(bundle_path, "") if is_bundle else current_config.get("vocab_path", "vocab.json")
    
    # Handle custom tokenizer plugin
    custom_tokenizer = load_tokenizer_plugin(bundle_path) if is_bundle else None
    
    print(f"Loading vocabulary from {v_path}...")
    vocab_inst = Vocabulary.load(v_path, tokenizer=custom_tokenizer)

    # 2. Load Model
    # Preference: TorchScript (model.pt) -> Weights (weights.pth) -> loose model_path
    ts_path = os.path.join(bundle_path, "model.pt")
    weights_path = os.path.join(bundle_path, "weights.pth")
    legacy_path = current_config.get("model_path", "model.pth")
    
    if is_bundle and os.path.exists(ts_path):
        print(f"Loading TorchScript model from {ts_path}...")
        model = torch.jit.load(ts_path, map_location=torch.device('cpu'))
    else:
        # Load via RNNModel
        vocab_size = len(vocab_inst)
        model = RNNModel(
            vocab_size, 
            current_config.get("embed_dim", 128), 
            current_config.get("hidden_dim", 256), 
            current_config.get("num_layers", 1), 
            current_config.get("rnn_type", 'RNN')
        )
        
        target_weights = weights_path if (is_bundle and os.path.exists(weights_path)) else legacy_path
        
        if os.path.exists(target_weights):
            state_dict = torch.load(target_weights, map_location=torch.device('cpu'))
            if isinstance(state_dict, dict):
                if "model_state_dict" in state_dict:
                    state_dict = state_dict["model_state_dict"]
                elif "state_dict" in state_dict:
                    state_dict = state_dict["state_dict"]
            model.load_state_dict(state_dict)
            print(f"Loaded model weights from {target_weights}.")
        else:
            print(f"Model weights not found. Using random weights.")
    
    if torch.cuda.is_available():
        model = model.cuda()
        print("Moved model to GPU.")
        
    model.eval()
    current_config["id"] = model_id

@app.on_event("startup")
async def startup_event():
    load_resources()

@app.get("/models")
def list_models():
    return get_available_models()

@app.get("/config")
def get_config():
    return current_config

@app.post("/switch-model/{model_id}")
def switch_model(model_id: str):
    try:
        load_resources(model_id)
        return {"status": "switched", "model": current_config}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

class PredictRequest(BaseModel):
    text: str
    current_word: str = ""
    length: int = 1

class PredictResponse(BaseModel):
    suggestions: list[str]

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    if not model or not vocab_inst:
        raise HTTPException(status_code=500, detail="Model or Vocabulary not loaded")
    
    try:
        context_tokens = vocab_inst.encode(request.text)
        max_len = current_config.get("max_context_length", 512)
        if len(context_tokens) > max_len:
            context_tokens = context_tokens[-max_len:]
            
        input_tensor = torch.tensor([context_tokens])
        if torch.cuda.is_available():
            input_tensor = input_tensor.cuda()

        generated_words = []
        curr_input = input_tensor
        curr_hidden = None

        with torch.no_grad():
            for i in range(request.length):
                logits, curr_hidden = model(curr_input, curr_hidden)
                last_logits = logits[0, -1, :]
                
                if i == 0 and request.current_word:
                    mask = torch.full_like(last_logits, float('-inf'))
                    found_any = False
                    # Use vocab_inst.stoi
                    for word, idx in vocab_inst.stoi.items():
                        if word.startswith(request.current_word) and word not in vocab_inst.specials:
                            mask[idx] = 0
                            found_any = True
                    if not found_any: return PredictResponse(suggestions=[])
                    last_logits = last_logits + mask

                probs = torch.softmax(last_logits, dim=0)
                next_token_id = torch.argmax(probs).item()
                next_word = vocab_inst.id_to_token(next_token_id)
                
                if next_word in vocab_inst.specials: break
                generated_words.append(next_word)
                curr_input = torch.tensor([[next_token_id]])
                if torch.cuda.is_available(): curr_input = curr_input.cuda()

            # For TorchScript compatibility, we might need a more robust way to handle 'hidden' 
            # if the model doesn't return exactly (logits, hidden). 
            # But for now, we assume it adheres to the interface.

            full_suggestion = " ".join(generated_words)
            return PredictResponse(suggestions=[full_suggestion] if full_suggestion else [])
            
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

class TokenizeRequest(BaseModel):
    text: str

@app.post("/tokenize")
def tokenize_api(request: TokenizeRequest):
    if not vocab_inst: return {"tokens": []}
    return {"tokens": vocab_inst.tokenizer(request.text)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
