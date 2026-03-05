import torch
import os
import json
import yaml
import glob
import sys
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model import RNNModel
from vocab import Vocabulary
from typing import List, Optional

# Pickle compatibility hack:
# If the user saved their vocab as 'vocabulary.Vocabulary', we need to tell
# pickle that it's now in 'vocab'.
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
vocab = None
current_config = {}
MODELS_DIR = "models"

def get_available_models():
    models = []
    # Support both .yaml and .yml
    patterns = [os.path.join(MODELS_DIR, "*.yaml"), os.path.join(MODELS_DIR, "*.yml")]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))
    
    for file in files:
        with open(file, "r") as f:
            try:
                conf = yaml.safe_load(f)
                filename = os.path.basename(file)
                model_id = os.path.splitext(filename)[0]
                models.append({
                    "id": model_id,
                    "name": conf.get("name", model_id),
                    "description": conf.get("description", "")
                })
            except Exception as e:
                print(f"Error loading {file}: {e}")
    return models

def load_resources(model_id: str = "default"):
    global model, vocab, current_config
    
    # Try .yaml then .yml
    config_path = os.path.join(MODELS_DIR, f"{model_id}.yaml")
    if not os.path.exists(config_path):
        config_path = os.path.join(MODELS_DIR, f"{model_id}.yml")
        
    if not os.path.exists(config_path):
        # Fallback to default
        model_id = "default"
        config_path = os.path.join(MODELS_DIR, "default.yaml")

    with open(config_path, "r") as f:
        current_config = yaml.safe_load(f)
    
    vocab_path = current_config.get("vocab_path", "vocab.json")
    model_path = current_config.get("model_path", "model.pth")

    if not os.path.exists(vocab_path):
        print(f"Vocab file {vocab_path} not found. Creating a default JSON one.")
        vocab = Vocabulary(specials=["<PAD>", "<SOS>", "<EOS>"])
        vocab.build(["this is a test", "the quick brown fox", "jumps over the lazy dog"])
        vocab.save(vocab_path)
    else:
        print(f"Loading vocabulary from {vocab_path}...")
        vocab = Vocabulary.load(vocab_path)

    vocab_size = len(vocab)
    model = RNNModel(
        vocab_size, 
        current_config.get("embed_dim", 128), 
        current_config.get("hidden_dim", 256), 
        current_config.get("num_layers", 1), 
        current_config.get("rnn_type", 'RNN')
    )
    
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=torch.device('cpu'))
        
        # Handle wrapped checkpoints (student models often save optimizer/epoch too)
        if isinstance(state_dict, dict):
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            elif "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
                
        model.load_state_dict(state_dict)
        print(f"Loaded model weights from {model_path}.")
    else:
        print(f"Model weights not found at {model_path}. Using random weights.")
    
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
        import traceback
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
    if not model or not vocab:
        raise HTTPException(status_code=500, detail="Model or Vocabulary not loaded")
    
    try:
        context_tokens = vocab.encode(request.text)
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
                    for word, idx in vocab.stoi.items():
                        if word.startswith(request.current_word) and word not in vocab.specials:
                            mask[idx] = 0
                            found_any = True
                    if not found_any: return PredictResponse(suggestions=[])
                    last_logits = last_logits + mask

                probs = torch.softmax(last_logits, dim=0)
                next_token_id = torch.argmax(probs).item()
                next_word = vocab.id_to_token(next_token_id)
                
                if next_word in vocab.specials: break
                generated_words.append(next_word)
                curr_input = torch.tensor([[next_token_id]])
                if torch.cuda.is_available(): curr_input = curr_input.cuda()

            full_suggestion = " ".join(generated_words)
            return PredictResponse(suggestions=[full_suggestion] if full_suggestion else [])
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

class TokenizeRequest(BaseModel):
    text: str

@app.post("/tokenize")
def tokenize(request: TokenizeRequest):
    if not vocab: return {"tokens": []}
    return {"tokens": vocab.tokenizer(request.text)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
