import { useState, useEffect } from "react";
import FileUploader from "../components/FileUploader";
import ResultCard from "../components/ResultCard";

export default function Home() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [metrics, setMetrics] = useState(null);

  const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

  useEffect(() => {
    // fetch metrics on load
    fetch(`${API_BASE}/metrics`)
      .then(r => r.json())
      .then(setMetrics)
      .catch(() => setMetrics(null));
  }, []);

  const onFile = async (f) => {
    setFile(f);
    setLoading(true);
    setResult(null);

    const form = new FormData();
    form.append("file", f, f.name);

    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: form
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.error || "Prediction failed");
      setResult(data);
    } catch (err) {
      alert("Error: " + err.message);
    } finally {
      setLoading(false);
      // refresh metrics after each predict (optional)
      fetch(`${API_BASE}/metrics`)
        .then(r => r.json())
        .then(setMetrics)
        .catch(() => {});
    }
  };

  return (
    <>
      {/* Floating Musical Notes */}
      <div className="musical-notes">
        <div className="note">♪</div>
        <div className="note">♫</div>
        <div className="note">♪</div>
        <div className="note">♬</div>
        <div className="note">♫</div>
        <div className="note">♪</div>
        <div className="note">♬</div>
        <div className="note">♫</div>
      </div>

      <div className="min-h-screen flex items-start justify-center py-12 px-4 relative z-10">
        <div className="max-w-6xl w-full grid lg:grid-cols-2 gap-8">
          
          {/* Left Panel */}
          <div className="space-y-6">
            
            {/* Header with Vinyl Record */}
            <div className="glass-card p-8 hover-lift">
              <div className="flex items-center gap-4 mb-6">
                <div className="vinyl-record"></div>
                <div>
                  <h1 className="text-4xl font-black gradient-text font-['Orbitron']">
                    MUSIC GENRE CLASSIFIER
                  </h1>
                  <div className="equalizer mt-2">
                    <div className="eq-bar"></div>
                    <div className="eq-bar"></div>
                    <div className="eq-bar"></div>
                    <div className="eq-bar"></div>
                    <div className="eq-bar"></div>
                  </div>
                </div>
              </div>
              
              <p className="text-lg text-cyan-300 font-light leading-relaxed">
                🎵 Upload your track and discover its <span className="neon-text text-pink-400">genre</span>, 
                <span className="neon-text text-yellow-400"> tempo</span>, 
                <span className="neon-text text-green-400"> mood</span>, 
                <span className="neon-text text-blue-400"> key</span>, and more!
              </p>
            </div>

            {/* File Uploader */}
            <div className="glass-card p-6 hover-lift">
              <FileUploader onFile={onFile} loading={loading} />
            </div>

            {/* Model Metrics */}
            <div className="glass-card p-6 hover-lift">
              <div className="flex items-center gap-3 mb-4">
                <div className="w-8 h-8 bg-gradient-to-r from-cyan-400 to-pink-400 rounded-lg flex items-center justify-center">
                  <span className="text-black font-bold">📊</span>
                </div>
                <h3 className="text-xl font-bold text-cyan-300 font-['Orbitron']">
                  MODEL ANALYTICS
                </h3>
              </div>
              
              {metrics ? (
                <div className="grid grid-cols-2 gap-4">
                  <div className="glass-card p-4 border border-cyan-400/30 hover-lift">
                    <p className="text-xs text-gray-400 uppercase tracking-wider">Model</p>
                    <p className="font-bold text-cyan-300 text-lg">{metrics.model}</p>
                  </div>
                  <div className="glass-card p-4 border border-pink-400/30 hover-lift">
                    <p className="text-xs text-gray-400 uppercase tracking-wider">Accuracy</p>
                    <p className="font-bold text-pink-300 text-lg neon-text">
                      {(metrics.accuracy*100).toFixed(2)}%
                    </p>
                  </div>
                  <div className="glass-card p-4 border border-yellow-400/30 hover-lift">
                    <p className="text-xs text-gray-400 uppercase tracking-wider">Precision</p>
                    <p className="font-bold text-yellow-300 text-lg neon-text">
                      {(metrics.precision*100).toFixed(2)}%
                    </p>
                  </div>
                  <div className="glass-card p-4 border border-green-400/30 hover-lift">
                    <p className="text-xs text-gray-400 uppercase tracking-wider">F1 Score</p>
                    <p className="font-bold text-green-300 text-lg neon-text">
                      {(metrics.f1_score*100).toFixed(2)}%
                    </p>
                  </div>
                </div>
              ) : (
                <div className="text-center py-8">
                  <div className="music-loader mx-auto mb-4"></div>
                  <p className="text-gray-400">No metrics available. Train model first.</p>
                </div>
              )}
            </div>
          </div>

          {/* Right Panel - Results */}
          <div className="space-y-6">
            <div className="glass-card p-6 hover-lift">
              <div className="flex items-center gap-3 mb-6">
                <div className="w-8 h-8 bg-gradient-to-r from-pink-400 to-yellow-400 rounded-lg flex items-center justify-center pulse-glow">
                  <span className="text-black font-bold">🎯</span>
                </div>
                <h2 className="text-2xl font-bold gradient-text font-['Orbitron']">
                  ANALYSIS RESULTS
                </h2>
              </div>

              {loading && (
                <div className="text-center py-12">
                  <div className="music-loader mx-auto mb-6"></div>
                  <div className="equalizer mx-auto mb-4">
                    <div className="eq-bar"></div>
                    <div className="eq-bar"></div>
                    <div className="eq-bar"></div>
                    <div className="eq-bar"></div>
                    <div className="eq-bar"></div>
                  </div>
                  <p className="text-xl font-bold text-cyan-300 neon-text">
                    🎵 ANALYZING YOUR TRACK...
                  </p>
                  <p className="text-gray-400 mt-2">Processing audio features...</p>
                </div>
              )}

              {!loading && result && (
                <div className="animate-fade-in">
                  <ResultCard data={result} />
                </div>
              )}

              {!loading && !result && (
                <div className="text-center py-12 border-2 border-dashed border-gray-600 rounded-xl">
                  <div className="text-6xl mb-4">🎧</div>
                  <p className="text-xl text-gray-400 mb-2">Ready to analyze your music!</p>
                  <p className="text-gray-500">Upload an audio file to start the magic ✨</p>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </>
  );
}