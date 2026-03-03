/**
 * Simple Node chatbox server. Serves the chat UI and proxies /api/ask to the RAG agent.
 * Start the Flask API first: python -m flask --app api.app run --port 5000
 */

const express = require('express');
const path = require('path');

const app = express();
const PORT = process.env.PORT || 3000;
const AGENT_URL = process.env.AGENT_URL || 'http://localhost:5000';

app.use(express.json());

// Chat UI
app.use(express.static(path.join(__dirname, 'views')));
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'views', 'chatbox.html'));
});

// Proxy to RAG agent
app.post('/api/ask', async (req, res) => {
  const { question } = req.body || {};
  if (!question || typeof question !== 'string' || !question.trim()) {
    return res.status(400).json({ error: "Missing or empty 'question' in body" });
  }
  try {
    const response = await fetch(`${AGENT_URL}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: question.trim() }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      return res.status(response.status).json(data);
    }
    res.json(data);
  } catch (err) {
    console.error('Agent request failed:', err.message);
    res.status(502).json({
      error: 'Could not reach the RAG agent. Is it running on ' + AGENT_URL + '?',
    });
  }
});

app.listen(PORT, () => {
  console.log('Chatbox at http://localhost:' + PORT);
  console.log('Agent URL: ' + AGENT_URL);
});
