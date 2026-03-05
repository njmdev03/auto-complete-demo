# RNN Autocomplete Demo

A real-time language prediction web application using a PyTorch RNN model.

## Features
- **Real-time Autocomplete**: Suggestions appear as you type.
- **Multi-model Support**: Easily switch between different model weights and configurations.
- **Token Highlighting**: Visualize how the model's tokenizer sees your input.
- **Context Management**: Displays current token count vs. maximum context window.

## Quick Start

1. **Install Dependencies**:
   ```bash
   npm run install:all
   ```

2. **Run the Application**:
   ```bash
   npm run dev
   ```
   - Frontend: `http://localhost:3000`
   - Backend: `http://localhost:8000`

## How to Add Your Own Model

To test your own student models in this interface:

1. **Prepare Files**: Copy your model weights (`.pth`) and vocabulary (`.json`) into the `backend/` directory.
2. **Create a Config**: Create a new `.yaml` file in `backend/models/`. Use the following template:
   ```yaml
   name: "My Student Model"
   model_path: "student_model.pth"
   vocab_path: "student_vocab.json"
   hidden_dim: 256
   embed_dim: 128
   num_layers: 1
   rnn_type: "RNN" # Or LSTM, GRU
   max_context_length: 512
   description: "My custom WikiText experiment."
   ```
3. **Switch in UI**: Refresh the web app, and your model will appear in the **Current Model** dropdown!

## Controls
- **Tab**: Accept the current suggestion.
- **Prediction Length Slider**: Generate up to 10 words at once.
- **Highlight Toggle**: Underline active tokens using the model's actual tokenizer.
