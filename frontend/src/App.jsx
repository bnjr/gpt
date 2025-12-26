import React, { useState, useEffect } from 'react';

const API_BASE = 'http://localhost:8000';

function App() {
  const [models, setModels] = useState([]);
  const [results, setResults] = useState({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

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
        const response = await fetch(`${API_BASE}/generate?model_name=${m}&length=300`);
        const data = await response.json();
        newResults[m] = data.text;
      });
      
      await Promise.all(promises);
      setResults(newResults);
    } catch (err) {
      setError("Error generating text. Check console.");
    } finally {
      setLoading(false);
    }
  };

  const modelDisplayNames = {
    'bigram': 'Bigram Baseline',
    'attention': 'Self-Attention (1 Head)',
    'gpt': 'Full GPT (10.8M Params)'
  };

  const modelDescriptions = {
    'bigram': 'Uses a simple lookup table. Can only see the current character.',
    'attention': 'Introduces communication between characters using 1 Head.',
    'gpt': 'The full transformer block stack with Multi-Head Attention and depth.'
  };

  return (
    <div className="container">
      <header>
        <h1>GPT Evolution</h1>
        <p className="subtitle">Witness the "Intelligence Jump" of a character-level Shakespeare model</p>
      </header>

      {error && <div style={{ color: '#ef4444', textAlign: 'center', marginBottom: '1rem' }}>{error}</div>}

      <div className="controls">
        <button onClick={generateAll} disabled={loading || models.length === 0}>
          {loading ? 'Generative Magic in Progress...' : 'Generate Shakespeare Side-by-Side'}
        </button>
      </div>

      <div className="comparison-grid">
        {models.map((m) => (
          <div key={m} className="model-card">
            <div className="model-header">
              <span className="model-name">{modelDisplayNames[m] || m}</span>
              <span className="model-badge">
                {m === 'gpt' ? 'Final' : m === 'bigram' ? 'Base' : 'Step'}
              </span>
            </div>
            <p style={{ fontSize: '0.85rem', color: '#94a3b8' }}>{modelDescriptions[m]}</p>
            <div className="output-area">
              {results[m] || (loading ? 'Working...' : 'Click button to generate...')}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;
