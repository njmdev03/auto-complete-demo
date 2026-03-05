import React, { useState, useEffect, useRef, useMemo } from 'react';

const CATPPUCCIN_ACCENTS = [
    { name: 'Rosewater', color: 'var(--ctp-rosewater)' },
    { name: 'Flamingo', color: 'var(--ctp-flamingo)' },
    { name: 'Pink', color: 'var(--ctp-pink)' },
    { name: 'Mauve', color: 'var(--ctp-mauve)' },
    { name: 'Red', color: 'var(--ctp-red)' },
    { name: 'Maroon', color: 'var(--ctp-maroon)' },
    { name: 'Peach', color: 'var(--ctp-peach)' },
    { name: 'Yellow', color: 'var(--ctp-yellow)' },
    { name: 'Green', color: 'var(--ctp-green)' },
    { name: 'Teal', color: 'var(--ctp-teal)' },
    { name: 'Sky', color: 'var(--ctp-sky)' },
    { name: 'Sapphire', color: 'var(--ctp-sapphire)' },
    { name: 'Blue', color: 'var(--ctp-blue)' },
    { name: 'Lavender', color: 'var(--ctp-lavender)' },
];

const AutocompleteEditor = () => {
    // Core State
    const [text, setText] = useState('');
    const [suggestion, setSuggestion] = useState('');
    const [tokens, setTokens] = useState([]);
    const [availableModels, setAvailableModels] = useState([]);
    const [config, setConfig] = useState({ max_context_length: 512, id: 'default' });

    // UI Settings (with localStorage persistence)
    const [theme, setTheme] = useState(() => localStorage.getItem('ac-theme') || 'mocha');
    const [accentColor, setAccentColor] = useState(() => localStorage.getItem('ac-accent') || 'Mauve');
    const [highlightTokens, setHighlightTokens] = useState(() => {
        const saved = localStorage.getItem('ac-highlight');
        return saved !== null ? JSON.parse(saved) : true;
    });
    const [predictionLength, setPredictionLength] = useState(() => {
        const saved = localStorage.getItem('ac-length');
        return saved !== null ? parseInt(saved) : 1;
    });
    const [highlightPalette, setHighlightPalette] = useState(() => {
        const saved = localStorage.getItem('ac-palette');
        return saved !== null ? JSON.parse(saved) : ['Mauve', 'Sapphire', 'Peach', 'Teal'];
    });

    const textareaRef = useRef(null);

    // Initial Load
    useEffect(() => {
        fetch('/api/models').then(r => r.json()).then(setAvailableModels);
        fetch('/api/config').then(r => r.json()).then(setConfig);
    }, []);

    // Persistence Effects
    useEffect(() => {
        localStorage.setItem('ac-theme', theme);
        document.documentElement.setAttribute('data-theme', theme);
    }, [theme]);

    useEffect(() => {
        localStorage.setItem('ac-accent', accentColor);
        const accent = CATPPUCCIN_ACCENTS.find(a => a.name === accentColor);
        if (accent) {
            document.documentElement.style.setProperty('--active-accent', accent.color);
        }
    }, [accentColor]);

    useEffect(() => localStorage.setItem('ac-highlight', JSON.stringify(highlightTokens)), [highlightTokens]);
    useEffect(() => localStorage.setItem('ac-length', predictionLength), [predictionLength]);
    useEffect(() => localStorage.setItem('ac-palette', JSON.stringify(highlightPalette)), [highlightPalette]);

    const acceptSuggestion = () => {
        if (!suggestion) return;
        const newText = text + suggestion + ' ';
        setText(newText);
        setSuggestion('');

        // Refocus and move cursor to end
        if (textareaRef.current) {
            textareaRef.current.focus();
            // We use setTimeout to ensure the DOM has updated with newText before moving the cursor
            setTimeout(() => {
                const len = newText.length;
                textareaRef.current.setSelectionRange(len, len);
            }, 0);
        }
    };

    // Textarea interaction
    const handleKeyDown = (e) => {
        if (e.key === 'Tab' && suggestion) {
            e.preventDefault();
            acceptSuggestion();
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

    // Auto-grow textarea
    useEffect(() => {
        const textarea = textareaRef.current;
        if (textarea) {
            textarea.style.height = 'px'; // Reset height
            const newHeight = Math.max(140, textarea.scrollHeight); // 140px is approx 5 lines
            textarea.style.height = `${newHeight}px`;
        }
    }, [text]);

    // Prediction Logic
    useEffect(() => {
        if (!text.trim()) {
            setSuggestion('');
            return;
        }

        const timer = setTimeout(async () => {
            const lastSpaceIndex = text.lastIndexOf(' ');
            const endsWithSpace = text.endsWith(' ');
            let context = endsWithSpace ? text : text.substring(0, lastSpaceIndex + 1);
            let currentWord = endsWithSpace ? "" : text.substring(lastSpaceIndex + 1);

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
                if (data.suggestions?.length > 0) {
                    let predicted = data.suggestions[0];
                    setSuggestion(currentWord && predicted.startsWith(currentWord)
                        ? predicted.substring(currentWord.length)
                        : predicted);
                } else {
                    setSuggestion('');
                }
            } catch (error) { console.error(error); }
        }, 200);
        return () => clearTimeout(timer);
    }, [text, predictionLength]);

    // Tokenization logic (always-on for context counter)
    useEffect(() => {
        if (!text.trim()) {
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
        }, 150);
        return () => clearTimeout(timer);
    }, [text]);

    const activeColors = useMemo(() => {
        return highlightPalette.map(name =>
            CATPPUCCIN_ACCENTS.find(a => a.name === name)?.color || 'var(--active-accent)'
        );
    }, [highlightPalette]);

    const renderOverlayContent = () => {
        if (!highlightTokens || tokens.length === 0) {
            return (
                <div>
                    {text}
                    <span className="suggestion-hint" onClick={acceptSuggestion}>
                        {suggestion}
                    </span>
                </div>
            );
        }

        let result = [];
        let remaining = text;
        let colorIdx = 0;

        tokens.forEach((token, idx) => {
            const pos = remaining.toLowerCase().indexOf(token.toLowerCase());
            if (pos !== -1) {
                result.push(remaining.substring(0, pos));
                const tokenColor = activeColors[colorIdx % activeColors.length];
                result.push(
                    <span
                        key={idx}
                        className="token-highlight"
                        style={{ '--token-color': tokenColor }}
                    >
                        {remaining.substring(pos, pos + token.length)}
                    </span>
                );
                remaining = remaining.substring(pos + token.length);
                colorIdx++;
            }
        });
        result.push(remaining);

        return (
            <div>
                {result}
                <span className="suggestion-hint" onClick={acceptSuggestion}>
                    {suggestion}
                </span>
            </div>
        );
    };

    return (
        <div className="app-container">
            {/* Left Sidebar: Models */}
            <aside className="sidebar">
                <div className="sidebar-title">Available Models</div>
                {availableModels.map(m => (
                    <div
                        key={m.id}
                        className={`model-card ${config.id === m.id ? 'active' : ''}`}
                        onClick={() => handleSwitchModel(m.id)}
                    >
                        <div className="model-card-name">{m.name}</div>
                        <div className="model-card-desc">{m.description}</div>
                    </div>
                ))}
            </aside>

            {/* Main Editor */}
            <main className="main-content">
                <header className="app-header">
                    <h1>Autocomplete</h1>
                    <div className="app-header-actions">
                        <select
                            value={theme}
                            onChange={(e) => setTheme(e.target.value)}
                            className="theme-select"
                        >
                            <option value="mocha">Mocha (Dark)</option>
                            <option value="latte">Latte (Light)</option>
                        </select>
                    </div>
                </header>

                <section className="app-description">
                    <p>This platform serves as a standardized testing ground for Character and Word-level Recurrent Neural Networks.
                        It supports seamless integration of student models via the <strong>Model Bundle</strong> system,
                        enabling real-time performance evaluation on text generation tasks.</p>
                </section>

                <hr className="header-divider" />

                <section className="editor-section">
                    <div className="editor-header">
                        <div className="status-item">
                            Context Window: <b>{tokens.length}</b> / {config.max_context_length}
                        </div>
                        <div className="status-item ghost">
                            Accept: <kbd>Tab</kbd> or <kbd>Tap</kbd>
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
                            placeholder="Start typing your story..."
                            spellCheck="false"
                        />
                    </div>
                </section>
            </main>

            {/* Right Sidebar: Settings */}
            <aside className="sidebar right">
                <div className="sidebar-title">Settings</div>

                <div className="setting-item">
                    <div className="setting-label">Accent Color</div>
                    <select
                        className="accent-dropdown"
                        value={accentColor}
                        onChange={(e) => setAccentColor(e.target.value)}
                    >
                        {CATPPUCCIN_ACCENTS.map(a => (
                            <option key={a.name} value={a.name}>{a.name}</option>
                        ))}
                    </select>
                </div>

                <div className="setting-item">
                    <div className="setting-label">
                        Prediction Length
                        <span>{predictionLength}</span>
                    </div>
                    <input
                        type="range" min="1" max="10"
                        value={predictionLength}
                        onChange={(e) => setPredictionLength(parseInt(e.target.value))}
                    />
                </div>

                <div className="setting-item">
                    <div className="setting-label">Token Highlighting</div>
                    <label className="toggle-switch">
                        <input
                            type="checkbox"
                            checked={highlightTokens}
                            onChange={(e) => setHighlightTokens(e.target.checked)}
                        />
                        <span className="slider"></span>
                    </label>
                </div>

                {highlightTokens && (
                    <div className="setting-item">
                        <div className="sidebar-title" style={{ marginTop: '1rem' }}>Highlight Palette</div>
                        <div className="token-palette-grid">
                            {CATPPUCCIN_ACCENTS.map(a => (
                                <button
                                    key={a.name}
                                    className={`palette-color-btn ${highlightPalette.includes(a.name) ? 'selected' : ''}`}
                                    style={{ backgroundColor: a.color }}
                                    title={a.name}
                                    onClick={() => {
                                        setHighlightPalette(prev =>
                                            prev.includes(a.name)
                                                ? (prev.length > 1 ? prev.filter(p => p !== a.name) : prev)
                                                : [...prev, a.name]
                                        );
                                    }}
                                />
                            ))}
                        </div>
                    </div>
                )}
            </aside>
        </div>
    );
};

export default AutocompleteEditor;
