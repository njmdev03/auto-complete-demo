import React, { useState, useEffect, useRef } from 'react';

const AutocompleteEditor = () => {
    const [text, setText] = useState('');
    const [suggestion, setSuggestion] = useState('');
    const [predictionLength, setPredictionLength] = useState(1);
    const [highlightTokens, setHighlightTokens] = useState(false);
    const [config, setConfig] = useState({ max_context_length: 512, id: 'default' });
    const [availableModels, setAvailableModels] = useState([]);
    const [tokens, setTokens] = useState([]);
    const textareaRef = useRef(null);

    // Fetch initial state
    useEffect(() => {
        fetch('/api/models').then(r => r.json()).then(setAvailableModels);
        fetch('/api/config').then(r => r.json()).then(setConfig);
    }, []);

    const fetchPrediction = async (currentText) => {
        if (!currentText && !text) {
            setSuggestion('');
            return;
        }

        const lastSpaceIndex = currentText.lastIndexOf(' ');
        const endsWithSpace = currentText.endsWith(' ');

        let context = "";
        let currentWord = "";

        if (endsWithSpace) {
            context = currentText;
            currentWord = "";
        } else {
            context = lastSpaceIndex === -1 ? "" : currentText.substring(0, lastSpaceIndex + 1);
            currentWord = lastSpaceIndex === -1 ? currentText : currentText.substring(lastSpaceIndex + 1);
        }

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    text: context || " ",
                    current_word: currentWord,
                    length: predictionLength
                }),
            });
            const data = await response.json();
            if (data.suggestions && data.suggestions.length > 0) {
                let predicted = data.suggestions[0];
                if (currentWord && predicted.startsWith(currentWord)) {
                    setSuggestion(predicted.substring(currentWord.length));
                } else {
                    setSuggestion(predicted);
                }
            } else {
                setSuggestion('');
            }
        } catch (error) {
            console.error('Fetch error:', error);
        }
    };

    // Advanced tokenization for highlighting
    useEffect(() => {
        if (!highlightTokens || !text.trim()) {
            setTokens([]);
            return;
        }

        const timer = setTimeout(async () => {
            try {
                const res = await fetch('/api/tokenize', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text })
                });
                const data = await res.json();
                setTokens(data.tokens || []);
            } catch (e) { console.error(e); }
        }, 100);
        return () => clearTimeout(timer);
    }, [text, highlightTokens]);

    useEffect(() => {
        const timer = setTimeout(() => {
            fetchPrediction(text);
        }, 200);
        return () => clearTimeout(timer);
    }, [text, predictionLength]);

    const handleKeyDown = (e) => {
        if (e.key === 'Tab' && suggestion) {
            e.preventDefault();
            const newText = text + suggestion + ' ';
            setText(newText);
            setSuggestion('');
        }
    };

    const handleSwitchModel = async (modelId) => {
        try {
            const res = await fetch(`/api/switch-model/${modelId}`, { method: 'POST' });
            const data = await res.json();
            if (data.status === 'switched') {
                setConfig(data.model);
                setSuggestion('');
            }
        } catch (e) {
            console.error(e);
        }
    };

    // To prevent the offset bug, we need a smarter way to render tokens while maintaining whitespace parity.
    // The previous implementation used a simple regex which misaligned with the textarea's rendering.
    // We'll use a hidden overlay that matches EXACTLY.
    const renderOverlayContent = () => {
        if (!highlightTokens || tokens.length === 0) {
            return (
                <>
                    {text}
                    <span className="suggestion-hint">{suggestion}</span>
                </>
            );
        }

        // We reconstructed the string from tokens to find where they are
        // But the simplest way is to just use tokens if we can match them back.
        // For advanced tokenizers, mapping tokens back to positions is hard.
        // Let's use a simpler heuristic for now: underline the words but keep original spacing.
        let result = [];
        let remaining = text;

        tokens.forEach((token, idx) => {
            const pos = remaining.toLowerCase().indexOf(token.toLowerCase());
            if (pos !== -1) {
                // Add prefix (whitespace/symbols)
                result.push(remaining.substring(0, pos));
                // Add highlighted token
                result.push(<span key={idx} className="token-highlight">{remaining.substring(pos, pos + token.length)}</span>);
                remaining = remaining.substring(pos + token.length);
            }
        });
        result.push(remaining);

        return (
            <>
                {result}
                <span className="suggestion-hint">{suggestion}</span>
            </>
        );
    };

    return (
        <div className="editor-container">
            <div className="header-row">
                <div>
                    <h1>RNN Autocomplete</h1>
                    <p className="subtitle">Real-time wiki-trained language model features.</p>
                </div>
                <div className="controls-group">
                    <div className="controls">
                        <label>Current Model</label>
                        <select
                            value={config.id}
                            onChange={(e) => handleSwitchModel(e.target.value)}
                            className="model-select"
                        >
                            {availableModels.map(m => (
                                <option key={m.id} value={m.id}>{m.name}</option>
                            ))}
                        </select>
                    </div>
                    <div className="controls">
                        <label>Prediction Length: {predictionLength}</label>
                        <input
                            type="range"
                            min="1"
                            max="10"
                            value={predictionLength}
                            onChange={(e) => setPredictionLength(parseInt(e.target.value))}
                        />
                    </div>
                    <div className="controls toggle-control">
                        <label>Highlight</label>
                        <input
                            type="checkbox"
                            checked={highlightTokens}
                            onChange={(e) => setHighlightTokens(e.target.checked)}
                        />
                    </div>
                </div>
            </div>

            <div className="editor-wrapper">
                <div className="ghost-overlay" aria-hidden="true">
                    {renderOverlayContent()}
                </div>
                <textarea
                    ref={textareaRef}
                    className="editor-textarea"
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder="Start typing..."
                    spellCheck="false"
                />
            </div>

            <div className="footer">
                Context: {tokens.length} / {config.max_context_length} tokens | Press <kbd>Tab</kbd> to accept
            </div>
        </div>
    );
};

export default AutocompleteEditor;
