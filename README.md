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

## 🧠 Adding Your Own Models

The platform is designed to be plug-and-play for custom RNN models.

1. **Upload Files**: Place your model weights (`.pth` or `.pt`) and your vocabulary file (`.json` or `.pkl`) into the `backend/` directory.
2. **Handle Checkpoints**: The loader automatically detects if your `.pth` is a standard weights file or a full training checkpoint containing `model_state_dict`.
3. **Register the Model**: Create a new `.yaml` or `.yml` file in `backend/models/`.
   
   **Example `student_model.yaml`**:
   ```yaml
   name: "My Custom LSTM"
   description: "Trained on WikiText-103 for 5 epochs."
   model_path: "my_model.pth"
   vocab_path: "my_vocab.pkl"
   rnn_type: "LSTM"    # Support: RNN, LSTM, GRU
   hidden_dim: 256
   embed_dim: 128
   num_layers: 2
   max_context_length: 512
   ```

4. **Live Update**: Refresh the UI, and your model will appear in the **Current Model** dropdown.

---

## ⌨️ Controls
- **TAB**: Accept the current suggestion.
- **Slider**: Adjust the number of predicted words.
- **Highlight Checkbox**: Toggle the tokenization view.

---

## 📁 Project Structure
- `/backend`: FastAPI server, model logic, and model weight storage.
- `/backend/models`: YAML configuration files for each model.
- `/frontend`: React source code and design assets.
- `package.json`: Root scripts for easy orchestration.
