import React, { useState, useEffect } from 'react';

const API_BASE = 'http://localhost:8000';

function App() {
  const [models, setModels] = useState([]);
  const [results, setResults] = useState({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [prompt, setPrompt] = useState("ROMEO:\n");

  useEffect(() => {
    fetch(`${API_BASE}/models`)
      .then(res => res.json())
      .then(data => setModels(data))
      .catch(err => {
        console.error("Failed to fetch models:", err);
        setError("Backend (FastAPI) is not reachable. Make sure main.py is running.");
      });
  }, []);

  const generateAll = async () => {
    setLoading(true);
    setError(null);
    const newResults = { ...results };

    try {
      const promises = models.map(async (m) => {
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

      {error && <div style={{ color: '#ef4444', textAlign: 'center', marginBottom: '1rem' }}>{error}</div>}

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
        <button onClick={generateAll} disabled={loading || models.length === 0}>
          {loading ? 'Generative Magic in Progress...' : 'Generate Shakespeare Side-by-Side'}
        </button>
      </div>

      <div className="comparison-grid">
        {models.map((m) => (
          <div key={m.id} className="model-card">
            <div className="model-header">
              <span className="model-name">{m.display_name}</span>
              <span className="model-badge">
                {m.badge}
              </span>
            </div>
            <p style={{ fontSize: '0.85rem', color: '#94a3b8' }}>{m.description}</p>
            <div className="output-area">
              {results[m.id] || (loading ? 'Working...' : 'Click button to generate...')}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;
