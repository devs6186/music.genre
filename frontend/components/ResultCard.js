// components/ResultCard.js
import { Bar } from "react-chartjs-2";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Tooltip,
  Legend
} from "chart.js";

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend);

export default function ResultCard({ data }) {
  if (!data) return null;

  const spectral = data.spectral_summary || {};
  const specKeys = Object.keys(spectral);
  const specValues = specKeys.map(k => spectral[k]);

  return (
    <div className="p-6 bg-gray-800 rounded-lg shadow-md space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-semibold">{data.genre}</h2>
          <p className="text-sm text-gray-400">Confidence: {(data.confidence*100||0).toFixed(1)}%</p>
        </div>
        <div className="text-right">
          <p className="text-sm text-gray-400">Tempo: {data.tempo || 'N/A'} BPM</p>
          <p className="text-sm text-gray-400">Key: {data.key || 'N/A'}</p>
          <p className="text-sm text-gray-400">Mood: {data.mood || 'N/A'}</p>
          <p className="text-sm text-gray-400">Vocals: {data.vocals ? 'Yes' : 'No'}</p>
        </div>
      </div>

      {specKeys.length > 0 && (
        <div>
          <h3 className="text-sm text-gray-300 mb-2">Spectral Summary</h3>
          <Bar
            data={{
              labels: specKeys,
              datasets: [
                { label: "Value", data: specValues, backgroundColor: 'rgba(99,102,241,0.8)' }
              ]
            }}
            options={{ responsive: true, plugins: { legend: { display: false } } }}
          />
        </div>
      )}
    </div>
  );
}
