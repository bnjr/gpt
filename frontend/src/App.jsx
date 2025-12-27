import React, { useState, useEffect } from 'react';

const API_BASE = 'http://localhost:8000';

function App() {
  const [models, setModels] = useState([]);
  const [results, setResults] = useState({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [selectedModels, setSelectedModels] = useState([]);
  const [prompt, setPrompt] = useState("ROMEO:\n");

  useEffect(() => {
    fetch(`${API_BASE}/models`)
      .then(res => res.json())
      .then(data => {
        setModels(data);
        // Default to all models selected initially
        setSelectedModels(data.map(m => m.id));
      })
      .catch(err => {
        console.error("Failed to fetch models:", err);
        setError("Backend (FastAPI) is not reachable. Make sure main.py is running.");
      });
  }, []);

  const toggleModel = (id) => {
    setSelectedModels(prev =>
      prev.includes(id) ? prev.filter(mId => mId !== id) : [...prev, id]
    );
  };

  const selectAll = () => setSelectedModels(models.map(m => m.id));
  const clearAll = () => setSelectedModels([]);

  const generate = async (modelId = null) => {
    setLoading(true);
    setError(null);
    const newResults = { ...results };

    const modelsToRun = modelId
      ? models.filter(m => m.id === modelId)
      : models.filter(m => selectedModels.includes(m.id));

    try {
      const promises = modelsToRun.map(async (m) => {
        const response = await fetch(`${API_BASE}/generate?model_name=${m.id}&length=300&prompt=${encodeURIComponent(prompt)}`);
        const data = await response.json();
        newResults[m.id] = data.text;
      });

      await Promise.all(promises);
      setResults(newResults);
    } catch (err) {
      setError("Error generating text. Check console.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header>
        <h1>GPT Evolution</h1>
        <p className="subtitle">Witness the "Intelligence Jump" of a character-level Shakespeare model</p>
      </header>

      {error && <div className="error-message">{error}</div>}

      <div className="controls">
        <div className="input-group">
          <label htmlFor="context-input">Initial Context (Prompt):</label>
          <textarea
            id="context-input"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Enter starting text for models..."
            rows={3}
          />
        </div>

        <div className="selection-area">
          <div className="selection-header">
            <label>Select Models to Compare:</label>
            <div className="selection-toggles">
              <button className="text-link" onClick={selectAll} disabled={loading}>Select All</button>
              <span className="divider">|</span>
              <button className="text-link" onClick={clearAll} disabled={loading}>Clear All</button>
            </div>
          </div>
          <div className="model-chips">
            {models.map(m => (
              <button
                key={m.id}
                className={`chip ${selectedModels.includes(m.id) ? 'active' : ''}`}
                onClick={() => toggleModel(m.id)}
                disabled={loading}
              >
                {m.display_name}
              </button>
            ))}
          </div>
        </div>

        <button
          className="main-button"
          onClick={() => generate()}
          disabled={loading || selectedModels.length === 0}
        >
          {loading ? 'Generative Magic in Progress...' : (selectedModels.length === models.length ? 'Generate All Side-by-Side' : `Generate (${selectedModels.length} selected)`)}
        </button>
      </div>

      <div className="comparison-grid">
        {models.filter(m => selectedModels.includes(m.id)).map((m) => (
          <div key={m.id} className="model-card">
            <div className="model-header">
              <div className="model-title-row">
                <span className="model-name">{m.display_name}</span>
                <span className="model-badge">{m.badge}</span>
              </div>
              <button
                className="mini-button"
                onClick={() => generate(m.id)}
                disabled={loading}
                title="Regenerate this model only"
              >
                {loading && results[m.id] ? '...' : 'Generate'}
              </button>
            </div>
            <p className="model-desc">{m.description}</p>
            <div className="output-area">
              {results[m.id] || (loading ? 'Working...' : 'Ready to generate...')}
            </div>
          </div>
        ))}
        {selectedModels.length === 0 && (
          <div className="empty-state">
            <p>Select models above to compare their outputs</p>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
