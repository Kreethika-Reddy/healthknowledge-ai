import { useEffect, useRef, useState } from 'react'
import './App.css'

const STARTER_QUESTIONS = [
  'What are the symptoms of asthma?',
  'What does an A1C test measure?',
  'What are the signs of a stroke?',
  'What is acetaminophen used for?',
]

const MAX_CHARS = 1000

async function loadHealth() {
  try {
    const res = await fetch('/api/health')
    if (!res.ok) throw new Error(`Health check failed (${res.status})`)
    return await res.json()
  } catch {
    return { status: 'offline', ollama_ok: false, index_ready: false }
  }
}

export default function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [health, setHealth] = useState(null)
  const bottomRef = useRef(null)

  async function refreshHealth() {
    setHealth(await loadHealth())
  }

  useEffect(() => {
    let active = true
    loadHealth().then((data) => {
      if (active) setHealth(data)
    })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function submitQuestion(textToSend) {
    const question = textToSend.trim()
    if (!question || loading) return

    setError('')
    const history = messages.slice(-6).map((m) => ({
      role: m.role,
      content: m.content,
    }))

    const userMsg = { id: Date.now(), role: 'user', content: question }
    setMessages((prev) => [...prev, userMsg])
    setInput('')
    setLoading(true)

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, history }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `Server error (${res.status})`)
      }

      const botMsg = {
        id: Date.now() + 1,
        role: 'assistant',
        content: data.answer,
        sources: data.sources || [],
        emergency: Boolean(data.emergency),
        insufficient: Boolean(data.insufficient),
        flag: data.flag || null,
        disclaimer: data.disclaimer || '',
        timings: data.timings || {},
      }
      setMessages((prev) => [...prev, botMsg])
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Could not reach the backend API. Make sure FastAPI and Ollama are running.'
      )
    } finally {
      setLoading(false)
    }
  }

  function handleSubmit(e) {
    e.preventDefault()
    submitQuestion(input)
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submitQuestion(input)
    }
  }

  function clearChat() {
    setMessages([])
    setError('')
  }

  const statusText = !health
    ? 'Checking backend...'
    : health.status === 'ok'
      ? `Ready · ${health.model} · ${health.index_count} chunks`
      : health.status === 'offline'
        ? 'Backend offline (start uvicorn on :8000)'
        : !health.ollama_ok
          ? 'Ollama offline (start Ollama app)'
          : 'Index not ready'

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>HealthKnowledge AI</h1>
          <p>Local MedlinePlus RAG Assistant (Educational Only)</p>
        </div>
        <div className="topbar-actions">
          <span
            className={`status-pill ${health?.status === 'ok' ? 'ok' : 'warn'}`}
            onClick={refreshHealth}
            title="Click to refresh backend status"
            style={{ cursor: 'pointer' }}
          >
            {statusText}
          </span>
          <button
            type="button"
            className="clear-btn"
            onClick={clearChat}
            disabled={loading || messages.length === 0}
          >
            New Chat
          </button>
        </div>
      </header>

      <div className="disclaimer-bar" role="note">
        <strong>Educational Notice:</strong> Answers come strictly from MedlinePlus health topics
        running locally on your device. This tool does not diagnose, prescribe, or replace a
        healthcare professional. Conversations are kept in memory only.
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button type="button" onClick={() => setError('')}>
            Dismiss
          </button>
        </div>
      )}

      <main className="chat-panel">
        {messages.length === 0 ? (
          <div className="empty-state">
            <h2>Ask a general health question</h2>
            <p>
              Every answer cites its MedlinePlus source pages, refuses off-topic or drug-dosing
              questions, and flags medical emergencies.
            </p>
            <div className="starter-grid">
              {STARTER_QUESTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  className="starter-chip"
                  onClick={() => submitQuestion(q)}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m) => (
            <article
              key={m.id}
              className={`msg ${m.role}${m.emergency ? ' emergency' : ''}`}
            >
              {m.emergency && (
                <div className="emergency-banner" role="alert">
                  Medical / Crisis Emergency Guidance — Call 112 (India) or 911 (US) or go to the
                  nearest emergency department right away.
                </div>
              )}

              <div className="msg-text">{m.content}</div>

              {m.role === 'assistant' && m.sources.length > 0 && (
                <div className="sources-box">
                  <div className="sources-title">
                    {m.insufficient ? 'Related MedlinePlus pages:' : 'Sources:'}
                  </div>
                  <ul className="sources-list">
                    {m.sources.map((s) => (
                      <li key={`${s.n}-${s.url}`}>
                        <a href={s.url} target="_blank" rel="noopener noreferrer">
                          [{s.n}] {s.title}
                        </a>{' '}
                        <span>({Number(s.score).toFixed(2)})</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {m.role === 'assistant' && (m.disclaimer || m.timings?.generation_s != null) && (
                <div className="msg-footer">
                  <span>{m.disclaimer}</span>
                  {m.timings?.generation_s != null && (
                    <span>
                      {(
                        (m.timings.retrieval_s || 0) + (m.timings.generation_s || 0)
                      ).toFixed(1)}
                      s
                    </span>
                  )}
                </div>
              )}
            </article>
          ))
        )}

        {loading && (
          <div className="loading-box" aria-live="polite">
            <span className="spinner" />
            <span>Searching MedlinePlus and generating a cited answer (~7–25s on CPU)...</span>
          </div>
        )}
        <div ref={bottomRef} />
      </main>

      <form className="composer" onSubmit={handleSubmit}>
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          maxLength={MAX_CHARS}
          placeholder="Ask a health question (Enter to send, Shift+Enter for new line)..."
          disabled={loading}
        />
        <div className="composer-bar">
          <span>
            {input.length}/{MAX_CHARS}
          </span>
          <button type="submit" className="send-btn" disabled={loading || !input.trim()}>
            {loading ? 'Thinking...' : 'Send'}
          </button>
        </div>
      </form>
    </div>
  )
}