# RNN Autocomplete Demo

A real-time, interactive language prediction web application designed for exploring and testing RNN, LSTM, and GRU models. This project was built to provide a "mobile keyboard" style experience for language models trained on datasets like WikiText.

![RNN Autocomplete Preview](/C:/Users/NullStuff/.gemini/antigravity/brain/31030c09-7e04-4bfc-8853-91d2275b84ac/autocomplete_full_page_1772682061856.png)

## 🚀 Key Features

- **Real-time Next-Token Prediction**: Suggestions appear instantly as you type.
- **Multi-Model Selector**: Switch between students' or colleagues' models in real-time via the UI.
- **Advanced Token Highlighting**: Visual underlining of tokens using the model's actual tokenizer (supports JSON and Pickle vocabularies).
- **Pixel-Perfect Monospace Editor**: A custom-built editor using monospace typography to ensure perfect alignment between input text and ghost-text suggestions.
- **Context Management**: Live tracking of token usage against the model's maximum context window.
- **Multi-word Generation**: Generate up to 10 words ahead with a simple slider.

---

## 🛠️ Tech Stack

- **Frontend**: React, Vite, Vanilla CSS (Premium Dark Theme).
- **Backend**: Python, FastAPI, Uvicorn.
- **Deep Learning**: PyTorch (supports CUDA acceleration).
- **Configuration**: YAML-based model profiles.

---

## 📦 Setup & Installation

### Prerequisites
- **Node.js**: Version 18 or higher.
- **Python**: Version 3.8 or higher.
- **PyTorch**: Recommended with CUDA support if available.

### Installation
1. Clone or download the repository.
2. Run the all-in-one installation script:
   ```bash
   npm run install:all
   ```
   *Note: This installs Node dependencies for both root and frontend, and sets up Python requirements in the backend.*

---

## 🏃 Running the Application

To start both the frontend and backend simultaneously, run:
```bash
npm run dev
```

- **Web App**: [http://localhost:3000](http://localhost:3000)
- **API Server**: [http://localhost:8000](http://localhost:8000)

*Individual services can be started via:*
- `npm run start:frontend`
- `npm run start:backend`
 
 ---
 
## 🐳 Docker Deployment (Recommended)

The easiest way to run the entire application is using Docker. This containersies the frontend and backend into a single image.

### 1. Simple Startup (CPU)
```bash
docker-compose up --build
```
The app will be available at [http://localhost:8000](http://localhost:8000).

### 2. CUDA Acceleration
If you have an NVIDIA GPU, you can build with-CUDA support:
1. Ensure you have the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed.
2. Edit `docker-compose.yml` to use the CUDA index URL and uncomment the `deploy` section.
3. Run `docker-compose up --build`.

### 3. Adding Models Dynamically
Your local `./models` folder is mounted as a volume. Any folders you drop into `./models` while the container is running will be detected and become selectable in the UI instantly.

---

## 🧠 Adding Your Own Models (Standardized)

The platform now uses a **Model Bundle** format. This makes it easier to share models without worrying about file names or specific hyperparameters.

### Option 1: Using the Exporter (Recommended)
You can use the built-in `bundle_exporter.py` in your training project to package everything automatically:

```python
import sys
sys.path.append('path/to/auto-complete-demo/backend/utils')
from bundle_exporter import export_to_bundle

# Your trained model and vocabulary
export_to_bundle(
    model=my_model, 
    vocab=my_vocab, 
    config={
        'name': 'My Cool Model',
        'description': 'Trained for 10 epochs on WikiText'
    },
    target_dir='backend/models/my-bundle'
)
```

### Option 2: Manual Bundle Creation
Create a folder in `backend/models/{model-name}/` with the following files:

1. **`config.yaml`**: Contains metadata and (if not using TorchScript) architecture info.
2. **`model.pt`**: (Recommended) Your model exported via `torch.jit`. This works regardless of your architecture.
3. **`vocab.json`** or **`vocab.pkl`**: Your vocabulary mapping.

### Advanced Tokenization
If your model requires custom tokenization (e.g., BPE or character-level), you can: 
- Set `"tokenizer": {"type": "char"}` in your `vocab.json`.
- Or include a `tokenizer.py` in your bundle folder with a `tokenize(text)` function.

---

## ⌨️ Controls
- **TAB**: Accept the current suggestion.
- **Slider**: Adjust the number of predicted words.
- **Highlight Checkbox**: Toggle the tokenization view.

---

## 📁 Project Structure
- `/backend`: FastAPI server and model logic.
- `/models`: Shared directory for model bundles (mounted as a volume in Docker).
- `/frontend`: React source code and design assets.
- `package.json`: Root scripts for easy orchestration.
