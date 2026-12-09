
import { useState, useEffect } from "react";
import {
  Languages,
  ArrowRight,
  Copy,
  Trash2,
  Sparkles,
  LoaderCircle,
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

function App() {
  const [input, setInput] = useState("");
  const [output, setOutput] = useState("");
  const [copied, setCopied] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [connected, setConnected] = useState(false);
  const [model, setModel] = useState("");
  const [modelLoaded, setModelLoaded] = useState(false);
  const [inferenceTime, setInferenceTime] = useState(null);

  const examples = [
    "mar7aba, kifak?",
    "ana ba7eb lebnen",
    "shou 3am ta3mol lyom?",
  ];

  // Check backend connection every 5 seconds
  useEffect(() => {
    const checkBackend = async () => {
      try {
        const response = await fetch(`${API_URL}/api/health`);

        if (!response.ok) {
          throw new Error("Backend unavailable");
        }

        const data = await response.json();

        setConnected(true);
        setModel(data.model);
        setModelLoaded(data.model_loaded);
      } catch {
        setConnected(false);
        setModelLoaded(false);
      }
    };

    checkBackend();

    const interval = setInterval(checkBackend, 5000);

    return () => clearInterval(interval);
  }, []);

  // Send text to the backend
  const handleTransliterate = async () => {
    if (!input.trim() || loading || !connected) return;

    setLoading(true);
    setError("");
    setOutput("");
    setCopied(false);
    setInferenceTime(null);

    try {
      const response = await fetch(
        `${API_URL}/api/transliterate`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            text: input,
          }),
        }
      );

      if (!response.ok) {
        throw new Error("Transliteration failed");
      }

      const data = await response.json();

      setOutput(data.output);
      setModel(data.model);
      setInferenceTime(data.inference_time_ms);
    } catch {
      setError(
        "Unable to transliterate. Please check that the backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  // Update input and reset previous results
  const handleInputChange = (value) => {
    setInput(value);
    setOutput("");
    setCopied(false);
    setError("");
    setInferenceTime(null);
  };

  // Clear input and output
  const handleClear = () => {
    handleInputChange("");
  };

  // Copy Arabic output
  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(output);
      setCopied(true);
    } catch {
      setError("Unable to copy the output.");
    }
  };

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <div className="logo">
            <Languages size={28} />
          </div>

          <div>
            <h2>Arabizi AI</h2>
            <p>Lebanese Transliteration System</p>
          </div>
        </div>

        <span className="course">CMPS 364</span>
      </header>

      <main className="main">
        <section className="hero">
          <span className="tag">
            <Sparkles size={14} />
            Machine Learning Project
          </span>

          <h1>From Arabizi to Arabic.</h1>

          <p>
            Transliterate Lebanese Arabizi into Arabic script
            while preserving our dialect.
          </p>
        </section>

        <section className="translator">
          <div className="model-info">
            <div>
              <span className="model-label">
                CURRENT MODEL
              </span>

              <h3>
                {connected ? model : "Backend unavailable"}
              </h3>
            </div>

            <span
              className={`status ${
                connected
                  ? modelLoaded
                    ? "online"
                    : "mock"
                  : "offline"
              }`}
            >
              {!connected
                ? "Disconnected"
                : modelLoaded
                  ? "Model ready"
                  : "Connected — Mock mode"}
            </span>
          </div>

          <div className="panels">
            <div className="panel">
              <div className="panel-header">
                <h3>Lebanese Arabizi</h3>

                <button
                  className="icon-button"
                  onClick={handleClear}
                  disabled={loading}
                  title="Clear text"
                  aria-label="Clear text"
                >
                  <Trash2 size={18} />
                </button>
              </div>

              <textarea
                placeholder="Type your Arabizi text here..."
                value={input}
                maxLength={300}
                disabled={loading}
                onChange={(e) =>
                  handleInputChange(e.target.value)
                }
              />

              <div className="panel-footer">
                {input.length}/300 characters
              </div>
            </div>

            <div className="panel output-panel">
              <div className="panel-header">
                <h3>Arabic Script</h3>

                <button
                  className="icon-button"
                  onClick={handleCopy}
                  disabled={!output || loading}
                  title="Copy output"
                  aria-label="Copy output"
                >
                  <Copy size={18} />
                </button>
              </div>

              <div
                className={`output ${
                  !output ? "placeholder" : ""
                }`}
                dir={output ? "rtl" : "ltr"}
                aria-live="polite"
              >
                {loading
                  ? "Transliterating..."
                  : output ||
                    "Your transliteration will appear here..."}
              </div>

              <div className="panel-footer">
                {copied
                  ? "Copied!"
                  : inferenceTime !== null
                    ? `Inference time: ${inferenceTime} ms`
                    : "Transliteration output"}
              </div>
            </div>
          </div>

          <button
            className="translate-button"
            onClick={handleTransliterate}
            disabled={
              !input.trim() || loading || !connected
            }
          >
            {loading ? (
              <>
                <LoaderCircle
                  className="spinner"
                  size={19}
                />
                Transliterating...
              </>
            ) : (
              <>
                Transliterate <ArrowRight size={19} />
              </>
            )}
          </button>

          {error && (
            <div className="error-message" role="alert">
              {error}
            </div>
          )}

          <div className="examples">
            <span>Try an example:</span>

            {examples.map((example) => (
              <button
                key={example}
                disabled={loading}
                onClick={() => handleInputChange(example)}
              >
                {example}
              </button>
            ))}
          </div>
        </section>

        <section className="metrics">
          <div className="metric">
            <span>Exact Match</span>
            <strong>33.45%</strong>
          </div>

          <div className="metric">
            <span>Character Error Rate</span>
            <strong>24.30%</strong>
          </div>

          <div className="metric">
            <span>Model Architecture</span>
            <strong>ByT5-small</strong>
          </div>
        </section>

        <p className="benchmark-note">
          Preliminary ByT5 results on the 281-word Lebanese
          test set — not live demo metrics.
        </p>
      </main>

      <footer>
        <strong>American University of Beirut</strong>
        <p>CMPS 364 — Advanced Machine Learning</p>
        <p>Saad El Hassan & Ayman Kacan</p>
      </footer>
    </div>
  );
}

export default App;
