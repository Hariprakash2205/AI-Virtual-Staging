import React, { useState } from "react";
import axios from "axios";

function App() {
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("blurry, low quality, distorted, text, watermark");
  const [steps, setSteps] = useState(30);
  const [guidance, setGuidance] = useState(8.0);
  const [image, setImage] = useState(null);
  const [generated, setGenerated] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleGenerate = async () => {
    setLoading(true);
    const formData = new FormData();
    formData.append("prompt", prompt);
    formData.append("negative", negative);
    formData.append("steps", steps);
    formData.append("guidance", guidance);
    if (image) formData.append("file", image);

    const res = await axios.post("http://127.0.0.1:8000/generate", formData);
    setGenerated(`data:image/png;base64,${res.data.image}`);
    setLoading(false);
  };

  return (
    <div style={{ padding: "20px" }}>
      <h1>🖼 AI Virtual Staging</h1>
      <textarea
        placeholder="Enter your prompt"
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        rows="3"
        style={{ width: "100%" }}
      />
      <br />
      <input type="file" onChange={(e) => setImage(e.target.files[0])} />
      <br />
      <button onClick={handleGenerate} disabled={loading}>
        {loading ? "Generating..." : "Generate"}
      </button>
      <br />
      {generated && (
        <div>
          <h2>Result:</h2>
          <img src={generated} alt="Generated" style={{ maxWidth: "100%" }} />
          <a href={generated} download="generated.png">Download</a>
        </div>
      )}
    </div>
  );
}

export default App;
