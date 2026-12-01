
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useState, useRef, useEffect } from "react";
import {
  ChefHat,
  Send,
  Sparkles,
  User,
  RotateCcw,
  LoaderCircle,
} from "lucide-react";
import "./Chatbot.css";

const API_BASE = "http://127.0.0.1:5000";

const suggestions = [
  "What can I cook with rice and paneer?",
  "Suggest a quick Indian dinner",
  "How can I use leftover vegetables?",
  "Suggest a recipe with 5 ingredients",
];

export default function Chatbot() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, loading]);

  async function sendMessage(text = input) {
    const message = text.trim();

    if (!message || loading) return;

    const updatedMessages = [
      ...messages,
      { role: "user", content: message },
    ];

    setMessages(updatedMessages);
    setInput("");
    setLoading(true);
    setError("");

    try {
      const history = messages.slice(-10).map((item) => ({
        role: item.role,
        content: item.content,
      }));

      const response = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          message,
          history,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.error || data.reply || "Unable to get a response."
        );
      }

      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content: data.reply || "I couldn't generate a response.",
          source: data.source || "",
        },
      ]);
    } catch (err) {
      setError(
        "I couldn't reach the chatbot service. Check that the backend is running and try again."
      );
      console.error("INGREDIA chat error:", err);
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  }

  function clearChat() {
    if (loading) return;
    setMessages([]);
    setError("");
    setInput("");
  }

  return (
    <section className="chatbot-page">
      <header className="chatbot-heading">
        <div>
          <span className="chatbot-eyebrow">
            <Sparkles size={14} />
            YOUR COOKING COMPANION
          </span>
          <h1>Let's make something <em>delicious.</em></h1>
          <p>
            Tell me what is in your kitchen. We'll figure out
            what you can cook.
          </p>
        </div>

        <button
          className="chatbot-clear"
          onClick={clearChat}
          disabled={loading || messages.length === 0}
          title="Start a new conversation"
        >
          <RotateCcw size={16} />
          New chat
        </button>
      </header>

      <div className="chatbot-workspace">
        <main className="chatbot-conversation">
          {messages.length === 0 ? (
            <div className="chatbot-welcome">
              <div className="chatbot-welcome-icon">
                <ChefHat size={32} strokeWidth={1.5} />
              </div>

              <span className="chatbot-eyebrow">
                THE INGREDIA ASSISTANT
              </span>

              <h2>Your ingredients.<br />Your next meal.</h2>

              <p>
                Ask about recipes, cooking methods, ingredient
                substitutions, or what to make with what you have.
              </p>

              <div className="chatbot-suggestions">
                {suggestions.map((suggestion) => (
                  <button
                    key={suggestion}
                    onClick={() => sendMessage(suggestion)}
                    disabled={loading}
                  >
                    <span>{suggestion}</span>
                    <span className="suggestion-arrow">↗</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="chatbot-message-list">
              {messages.map((message, index) => (
                <article
                  className={`chatbot-message ${message.role}`}
                  key={`${index}-${message.role}`}
                >
                  <div className="chatbot-avatar">
                    {message.role === "assistant" ? (
                      <ChefHat size={18} />
                    ) : (
                      <User size={18} />
                    )}
                  </div>

                  <div className="chatbot-message-body">
                    <span className="chatbot-sender">
                      {message.role === "assistant"
                        ? "INGREDIA"
                        : "YOU"}
                    </span>

                    <div className="chatbot-message-text">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
  {message.content}
</ReactMarkdown>
                    </div>

                    {message.source === "dataset_fallback" && (
                      <span className="chatbot-source-note">
                        Recipe dataset results · AI response unavailable
                      </span>
                    )}
                  </div>
                </article>
              ))}

              {loading && (
                <div className="chatbot-thinking">
                  <LoaderCircle size={18} className="chatbot-spinner" />
                  <span>Thinking through your ingredients...</span>
                </div>
              )}

              <div ref={bottomRef} />
            </div>
          )}

          {error && (
            <div className="chatbot-error" role="alert">
              {error}
              <button onClick={() => setError("")}>Dismiss</button>
            </div>
          )}

          <form
            className="chatbot-composer"
            onSubmit={(event) => {
              event.preventDefault();
              sendMessage();
            }}
          >
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Tell me what ingredients you have..."
              rows={2}
              disabled={loading}
              aria-label="Message INGREDIA"
            />

            <div className="chatbot-composer-bottom">
              <span>Enter to send · Shift + Enter for a new line</span>

              <button
                type="submit"
                disabled={!input.trim() || loading}
                aria-label="Send message"
              >
                {loading ? (
                  <LoaderCircle size={18} className="chatbot-spinner" />
                ) : (
                  <Send size={18} />
                )}
              </button>
            </div>
          </form>
        </main>

        <aside className="chatbot-sidebar">
          <span className="chatbot-eyebrow">MADE FOR YOUR KITCHEN</span>

          <div className="chatbot-side-item">
            <span className="chatbot-side-number">01</span>
            <div>
              <strong>Ingredient-aware</strong>
              <p>Start with what you already have.</p>
            </div>
          </div>

          <div className="chatbot-side-item">
            <span className="chatbot-side-number">02</span>
            <div>
              <strong>Recipe-grounded</strong>
              <p>Uses INGREDIA's recipe recommendations.</p>
            </div>
          </div>

          <div className="chatbot-side-item">
            <span className="chatbot-side-number">03</span>
            <div>
              <strong>Flexible cooking</strong>
              <p>Explore substitutions and cooking ideas.</p>
            </div>
          </div>

          <div className="chatbot-sidebar-note">
            <ChefHat size={19} />
            <p>
              Good cooking isn't about having everything.
              It's about making the most of what you have.
            </p>
          </div>
        </aside>
      </div>
    </section>
  );
}
