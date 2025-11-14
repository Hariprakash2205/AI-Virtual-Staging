import React, { useState } from "react";
import axios from "axios";

function App() {
  const [prompt, setPrompt] = useState("");
  const [imageUrl, setImageUrl] = useState("");
  const [loading, setLoading] = useState(false);

  const generateImage = async () => {
    if (!prompt) {
      alert("Please enter a prompt!");
      return;
    }

    setLoading(true);
    try {
      const response = await axios.post("http://127.0.0.1:8000/generate", {
        prompt: prompt,
      });

      // backend should return base64 or file path
      setImageUrl("data:image/png;base64," + response.data.image_base64);
    } catch (error) {
      console.error("Error generating image:", error);
      alert("Failed to generate image. Check backend logs.");
    }
    setLoading(false);
  };

  return (
    <div style={{ textAlign: "center", marginTop: "50px" }}>
      <h1>AI Virtual Staging</h1>
      <input
        type="text"
        placeholder="Enter your prompt..."
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        style={{ width: "300px", padding: "10px", marginRight: "10px" }}
      />
      <button onClick={generateImage} style={{ padding: "10px 20px" }}>
        Generate
      </button>

      {loading && <p>Generating image, please wait...</p>}

      {imageUrl && (
        <div style={{ marginTop: "20px" }}>
          <h2>Generated Image:</h2>
          <img
            src={imageUrl}
            alt="Generated"
            style={{ width: "400px", border: "2px solid #333" }}
          />
        </div>
      )}
    </div>
  );
}

export default App;
