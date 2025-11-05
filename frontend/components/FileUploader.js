// components/FileUploader.js
import { useRef } from "react";

export default function FileUploader({ onFile, loading }) {
  const ref = useRef();

  const handleFile = (e) => {
    const file = e.target.files?.[0];
    if (file) onFile(file);
  };

  return (
    <div className="p-6 bg-gray-800 rounded-lg shadow-md">
      <input
        ref={ref}
        type="file"
        accept="audio/*"
        onChange={handleFile}
        className="hidden"
      />
      <div
        onClick={() => ref.current.click()}
        className="border-2 border-dashed border-gray-600 rounded-md p-8 text-center cursor-pointer hover:bg-gray-700 transition"
      >
        <p className="text-xl mb-2">Drag & drop or click to upload</p>
        <p className="text-sm text-gray-400">Supported: WAV, MP3</p>
        <button
          disabled={loading}
          className="mt-4 px-4 py-2 bg-indigo-600 hover:bg-indigo-500 rounded text-white"
        >
          {loading ? "Analyzing..." : "Choose file"}
        </button>
      </div>
    </div>
  );
}
