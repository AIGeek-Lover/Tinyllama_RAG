import { useState, useRef, useEffect } from "react";
import "./index.css";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

function App() {
  const [prompt, setPrompt] = useState("");
  const [chatHistory, setChatHistory] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const chatEndRef = useRef<HTMLDivElement>(null);

  // Scroll to bottom whenever chatHistory updates
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatHistory]);

  async function sendPrompt(
    prompt: string,
    history: ChatMessage[]
  ): Promise<string> {
    const res = await fetch("http://localhost:8000/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, chatHistory: history }),
    });

    if (!res.ok) throw new Error("Request failed");
    const data = await res.json();
    return data.response;
  }

  const handleSubmit = async () => {
    if (!prompt.trim()) return;

    const newHistory: ChatMessage[] = [
      ...chatHistory,
      { role: "user", content: prompt },
    ];

    setChatHistory(newHistory);
    setLoading(true);
    setError("");
    setPrompt("");

    try {
      const response = await sendPrompt(prompt, newHistory);

      setChatHistory([
        ...newHistory,
        { role: "assistant", content: response },
      ]);
    } catch (err) {
      console.error(err);
      setError("Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <h1 className="header">RAG Chatbot</h1>

      <div className="chatcontainer">
        <div className="messages">
          {chatHistory.map((msg, idx) => (
            <div
              key={idx}
              className={`message ${
                msg.role === "user" ? "user" : "assistant"
              }`}
            >
              <strong>{msg.role === "user" ? "You: " : "Bot: "}</strong>
              <span>{msg.content}</span>
            </div>
          ))}
          <div ref={chatEndRef} />
        </div>

        {error && <p className="error">{error}</p>}

        <div className="inputcontainer">
          <textarea
            placeholder="Ask something..."
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            disabled={loading}
          />
          <button onClick={handleSubmit} disabled={loading}>
            {loading ? "Thinking..." : "Send"}
          </button>
        </div>
      </div>
    </div>
  );
}

export default App;
