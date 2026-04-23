"use client";

import { FormEvent, useEffect, useRef, useState, useTransition } from "react";
import {
  askQuestion,
  ChatResponse,
  fetchStatus,
  rebuildIndex,
  SystemStatus,
} from "../lib/api";

type Role = "user" | "assistant";

interface Message {
  id: string;
  role: Role;
  content: string;
  response?: ChatResponse;
}

const STARTER_PROMPTS = [
  "Summarize the PDF.",
  "What major topics are covered in this document?",
  "Explain the main ideas in simple words.",
];

function formatPageReferences(response: ChatResponse): string | null {
  const pages = Array.from(
    new Set(response.citations.map((c) => c.page).filter((p): p is number => p !== null))
  ).sort((a, b) => a - b);

  if (pages.length === 0) return null;
  return pages.length === 1
    ? `Based on page ${pages[0]}`
    : `Based on pages ${pages.join(", ")}`;
}

function MessageBubble({ message }: { message: Message }) {
  const pageReference = message.response ? formatPageReferences(message.response) : null;

  return (
    <article className={`message-bubble ${message.role}`}>
      <span className="message-role">
        {message.role === "assistant" ? "Assistant" : "You"}
      </span>
      <p>{message.content}</p>
      {pageReference && <p className="page-reference">{pageReference}</p>}
    </article>
  );
}

export function ChatShell() {
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [query, setQuery] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [isPending, startTransition] = useTransition();
  const [isRefreshing, setIsRefreshing] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let active = true;
    fetchStatus()
      .then((data) => active && setStatus(data))
      .catch((err: Error) => active && setError(err.message));
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const submitQuestion = (nextQuery: string) => {
    const cleaned = nextQuery.trim();
    if (!cleaned) return;

    setError(null);
    setQuery("");

    const userMessage: Message = {
      id: crypto.randomUUID(),
      role: "user",
      content: cleaned,
    };

    setMessages((current) => [...current, userMessage]);

    startTransition(async () => {
      try {
        const response = await askQuestion(cleaned);
        setMessages((current) => [
          ...current,
          {
            id: crypto.randomUUID(),
            role: "assistant",
            content: response.answer,
            response,
          },
        ]);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Something went wrong.");
      }
    });
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    submitQuestion(query);
  };

  const handleRefresh = async () => {
    setIsRefreshing(true);
    setError(null);
    try {
      await rebuildIndex();
      setStatus(await fetchStatus());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to refresh the document.");
    } finally {
      setIsRefreshing(false);
    }
  };

  return (
    <main className="page-shell">
      <section className="hero-card minimal">
        <div className="hero-copy">
          <span className="eyebrow">Mathematics Chatbot</span>
          <h1>ASK QUESTIONS ABOUT YOUR DOCUMENTS.</h1>
          <p>Get clear answers from the PDF in a simple chat experience.</p>
        </div>

        <div className="status-panel compact">
          <div className="status-copy">
            <strong>
              {status?.index_ready ? "Document is ready" : "Preparing your document"}
            </strong>
            <p>
              {status?.index_ready
                ? "You can start asking questions now."
                : "If you updated the PDF, refresh the document first."}
            </p>
          </div>
          <button
            className="ghost-button"
            onClick={handleRefresh}
            disabled={isRefreshing}
          >
            {isRefreshing ? "Refreshing..." : "Refresh document"}
          </button>
        </div>
        
            {/* Add PDF button here */}
    <div className="upload-panel">
      <label htmlFor="pdf-upload" className="pdf-button">
        ➕ Add PDF
      </label>
      <input
        id="pdf-upload"
        type="file"
        accept="application/pdf"
        style={{ display: "none" }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) {
            // TODO: handle PDF upload logic here
            console.log("Selected PDF:", file.name);
          }
        }}
      />
    </div>
      </section>

      <section className="chat-card simple">
        <div className="starter-row">
          {STARTER_PROMPTS.map((prompt) => (
            <button
              key={prompt}
              className="starter-chip"
              onClick={() => submitQuestion(prompt)}
              type="button"
            >
              {prompt}
            </button>
          ))}
        </div>

        <div className="messages-panel" aria-live="polite">
          {messages.length === 0 ? (
            <div className="empty-state">
              <p>Type a question below and I will answer using the PDF.</p>
            </div>
          ) : (
            messages.map((m) => <MessageBubble key={m.id} message={m} />)
          )}

          {isPending && (
            <article className="message-bubble assistant loading">
              <span className="message-role">Assistant</span>
              <p>Looking through the PDF...</p>
            </article>
          )}
          <div ref={messagesEndRef} />
        </div>

        <form className="composer" onSubmit={handleSubmit}>
          <textarea
            aria-label="Ask a question"
            className="composer-input"
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask a question about the PDF..."
            rows={3}
            value={query}
          />
          <button
            className="primary-button"
            disabled={isPending || !query.trim()}
            type="submit"
          >
            {isPending ? "Thinking..." : "Send"}
          </button>
        </form>

        {error && (
          <article className="message-bubble assistant error">
            <span className="message-role">System</span>
            <p>{error}</p>
          </article>
        )}
      </section>
    </main>
  );
}
