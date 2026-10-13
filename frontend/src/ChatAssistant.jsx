/**
 * TB-OS V2.0 — ARIA AI Chat Assistant Component
 * ================================================
 * Floating AI Knowledge Assistant integrated into the TB-OS system.
 *
 * Features:
 *   - Floating action button (bottom-right)
 *   - Expandable / minimisable chat window
 *   - Full-screen mode toggle
 *   - Medical dark theme matching TB-OS V2.0 aesthetic
 *   - Typing animation (3-dot bounce)
 *   - Markdown rendering (bold, code, tables, lists)
 *   - Conversation history with timestamps
 *   - Auto-scroll to latest message
 *   - Clear chat button
 *   - Context-aware suggested question chips
 *   - Safety disclaimer banner
 *   - Smart navigation commands (routes to app views)
 *   - Prediction explanation (uses live result data)
 *   - Framer Motion smooth animations
 *
 * Safety Contract:
 *   - NEVER provides personalized medical advice
 *   - NEVER calls prediction APIs
 *   - Personalized medical questions → mandatory disclaimer
 */

import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  MessageSquare, X, Minimize2, Maximize2, ChevronDown,
  Send, Trash2, Bot, User, AlertTriangle, Sparkles,
  ChevronRight, RefreshCcw, Shield
} from 'lucide-react';
import { generateResponse, getContextSuggestions } from './services/knowledgeBase';

// ─── Markdown Renderer ────────────────────────────────────────────────────────

const MarkdownText = ({ text }) => {
  const lines = text.split('\n');
  const elements = [];
  let tableBuffer = [];
  let inTable = false;
  let listBuffer = [];
  let inList = false;
  let codeBuffer = [];
  let inCode = false;
  let codeKey = 0;

  const flushList = (key) => {
    if (listBuffer.length === 0) return null;
    const items = [...listBuffer];
    listBuffer = [];
    inList = false;
    return (
      <ul key={`ul-${key}`} style={{ margin: '8px 0 8px 16px', padding: 0 }}>
        {items.map((item, i) => (
          <li key={i} style={{ color: '#94a3b8', fontSize: '13px', lineHeight: '1.7', marginBottom: '3px', listStyle: 'none', display: 'flex', gap: '8px', alignItems: 'flex-start' }}>
            <span style={{ color: '#22d3ee', marginTop: '2px', flexShrink: 0 }}>▸</span>
            <span dangerouslySetInnerHTML={{ __html: renderInline(item) }} />
          </li>
        ))}
      </ul>
    );
  };

  const flushTable = (key) => {
    if (tableBuffer.length === 0) return null;
    const rows = [...tableBuffer];
    tableBuffer = [];
    inTable = false;
    const headers = rows[0].split('|').filter(c => c.trim());
    const dataRows = rows.slice(2); // skip separator row
    return (
      <div key={`tbl-${key}`} style={{ overflowX: 'auto', margin: '10px 0' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px' }}>
          <thead>
            <tr>
              {headers.map((h, i) => (
                <th key={i} style={{ padding: '6px 10px', background: 'rgba(34,211,238,0.1)', borderBottom: '1px solid rgba(34,211,238,0.2)', color: '#22d3ee', textAlign: 'left', fontWeight: 'bold', whiteSpace: 'nowrap' }}>
                  {h.trim()}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {dataRows.map((row, ri) => {
              const cells = row.split('|').filter(c => c.trim());
              return (
                <tr key={ri} style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                  {cells.map((cell, ci) => (
                    <td key={ci} style={{ padding: '5px 10px', color: '#94a3b8', verticalAlign: 'top' }}
                      dangerouslySetInnerHTML={{ __html: renderInline(cell.trim()) }} />
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    );
  };

  const renderInline = (text) => {
    return text
      .replace(/\*\*(.+?)\*\*/g, '<strong style="color:#e2e8f0;font-weight:700">$1</strong>')
      .replace(/\*(.+?)\*/g, '<em style="color:#94a3b8">$1</em>')
      .replace(/`(.+?)`/g, '<code style="background:rgba(34,211,238,0.1);color:#22d3ee;padding:1px 5px;border-radius:3px;font-family:monospace;font-size:11px">$1</code>')
      .replace(/\[(.+?)\]\((.+?)\)/g, '<a href="$2" style="color:#22d3ee;text-decoration:underline">$1</a>');
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    // Code block
    if (line.trim().startsWith('```')) {
      if (inCode) {
        const code = [...codeBuffer];
        codeBuffer = [];
        inCode = false;
        elements.push(
          <pre key={`code-${codeKey++}`} style={{ background: 'rgba(0,0,0,0.6)', border: '1px solid rgba(34,211,238,0.2)', borderRadius: '8px', padding: '10px 14px', overflowX: 'auto', margin: '8px 0', fontFamily: 'monospace', fontSize: '12px', color: '#22d3ee', lineHeight: '1.6', whiteSpace: 'pre-wrap' }}>
            {code.join('\n')}
          </pre>
        );
      } else {
        if (inList) { elements.push(flushList(i)); }
        if (inTable) { elements.push(flushTable(i)); }
        inCode = true;
        codeBuffer = [];
      }
      continue;
    }
    if (inCode) { codeBuffer.push(line); continue; }

    // Table
    if (line.trim().startsWith('|')) {
      if (inList) { elements.push(flushList(i)); }
      inTable = true;
      tableBuffer.push(line);
      continue;
    }
    if (inTable && !line.trim().startsWith('|')) {
      elements.push(flushTable(i));
    }

    // Headings
    if (line.startsWith('## ')) {
      if (inList) { elements.push(flushList(i)); }
      elements.push(<div key={i} style={{ fontSize: '14px', fontWeight: '800', color: '#22d3ee', marginTop: '12px', marginBottom: '6px', letterSpacing: '0.05em', textTransform: 'uppercase' }}>{line.replace('## ', '')}</div>);
      continue;
    }
    if (line.startsWith('### ')) {
      if (inList) { elements.push(flushList(i)); }
      elements.push(<div key={i} style={{ fontSize: '13px', fontWeight: '700', color: '#e2e8f0', marginTop: '10px', marginBottom: '4px' }}>{line.replace('### ', '')}</div>);
      continue;
    }
    if (line.startsWith('#### ')) {
      if (inList) { elements.push(flushList(i)); }
      elements.push(<div key={i} style={{ fontSize: '12px', fontWeight: '700', color: '#94a3b8', marginTop: '8px', marginBottom: '3px', textTransform: 'uppercase', letterSpacing: '0.05em' }}>{line.replace('#### ', '')}</div>);
      continue;
    }

    // List items
    if (line.match(/^[-•*] /) || line.match(/^\d+\. /)) {
      inList = true;
      const clean = line.replace(/^[-•*] /, '').replace(/^\d+\. /, '');
      listBuffer.push(clean);
      continue;
    }

    // Blockquote
    if (line.startsWith('> ')) {
      if (inList) { elements.push(flushList(i)); }
      elements.push(
        <div key={i} style={{ borderLeft: '3px solid rgba(34,211,238,0.4)', paddingLeft: '10px', marginTop: '8px', marginBottom: '8px' }}>
          <span style={{ fontSize: '12px', color: '#64748b', fontStyle: 'italic' }}
            dangerouslySetInnerHTML={{ __html: renderInline(line.replace('> ⚠️', '⚠️').replace('> ', '')) }} />
        </div>
      );
      continue;
    }

    // Horizontal rule
    if (line.trim() === '---' || line.trim() === '___') {
      if (inList) { elements.push(flushList(i)); }
      elements.push(<hr key={i} style={{ border: 'none', borderTop: '1px solid rgba(255,255,255,0.05)', margin: '10px 0' }} />);
      continue;
    }

    // Empty line
    if (line.trim() === '') {
      if (inList) { elements.push(flushList(i)); }
      elements.push(<div key={i} style={{ height: '6px' }} />);
      continue;
    }

    // Paragraph
    if (inList) { elements.push(flushList(i)); }
    elements.push(
      <p key={i} style={{ margin: '3px 0', fontSize: '13px', lineHeight: '1.7', color: '#94a3b8' }}
        dangerouslySetInnerHTML={{ __html: renderInline(line) }} />
    );
  }

  // Flush remaining
  if (inList) elements.push(flushList('end'));
  if (inTable) elements.push(flushTable('end'));
  if (inCode && codeBuffer.length > 0) {
    elements.push(<pre key="code-end" style={{ background: 'rgba(0,0,0,0.6)', padding: '10px', borderRadius: '8px', color: '#22d3ee', fontSize: '12px' }}>{codeBuffer.join('\n')}</pre>);
  }

  return <div>{elements}</div>;
};

// ─── Typing Indicator ─────────────────────────────────────────────────────────

const TypingIndicator = () => (
  <div style={{ display: 'flex', alignItems: 'center', gap: '12px', padding: '12px 16px' }}>
    <div style={{
      width: '28px', height: '28px',
      background: 'linear-gradient(135deg, rgba(34,211,238,0.2), rgba(99,102,241,0.2))',
      border: '1px solid rgba(34,211,238,0.3)',
      borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center',
      flexShrink: 0
    }}>
      <Bot size={14} color="#22d3ee" />
    </div>
    <div style={{ display: 'flex', gap: '4px', alignItems: 'center' }}>
      {[0, 1, 2].map(i => (
        <motion.div
          key={i}
          animate={{ y: [0, -5, 0], opacity: [0.4, 1, 0.4] }}
          transition={{ duration: 0.8, delay: i * 0.15, repeat: Infinity }}
          style={{ width: '6px', height: '6px', background: '#22d3ee', borderRadius: '50%' }}
        />
      ))}
      <span style={{ fontSize: '11px', color: '#475569', marginLeft: '6px', fontWeight: '600', letterSpacing: '0.05em', textTransform: 'uppercase' }}>ARIA is thinking...</span>
    </div>
  </div>
);

// ─── Message Bubble ───────────────────────────────────────────────────────────

const MessageBubble = ({ message, isLatest }) => {
  const isUser = message.role === 'user';
  const isSystem = message.role === 'system';
  const isSafety = message.safetyTriggered;

  if (isSystem) {
    return (
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        style={{
          margin: '8px 16px',
          padding: '10px 14px',
          background: 'rgba(217,119,6,0.08)',
          border: '1px solid rgba(217,119,6,0.25)',
          borderRadius: '12px',
          display: 'flex', gap: '8px', alignItems: 'flex-start'
        }}
      >
        <AlertTriangle size={13} color="#f59e0b" style={{ marginTop: '2px', flexShrink: 0 }} />
        <span style={{ fontSize: '11.5px', color: '#d97706', lineHeight: '1.6' }}>{message.content}</span>
      </motion.div>
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 12, scale: 0.97 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ type: 'spring', damping: 20, stiffness: 200 }}
      style={{
        display: 'flex',
        flexDirection: isUser ? 'row-reverse' : 'row',
        gap: '10px',
        padding: '6px 14px',
        alignItems: 'flex-start',
      }}
    >
      {/* Avatar */}
      <div style={{
        width: '28px', height: '28px',
        borderRadius: '50%',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        flexShrink: 0,
        background: isUser
          ? 'linear-gradient(135deg, rgba(99,102,241,0.3), rgba(139,92,246,0.3))'
          : 'linear-gradient(135deg, rgba(34,211,238,0.2), rgba(99,102,241,0.2))',
        border: isUser
          ? '1px solid rgba(99,102,241,0.4)'
          : '1px solid rgba(34,211,238,0.3)',
        marginTop: '4px',
      }}>
        {isUser
          ? <User size={13} color="#818cf8" />
          : <Bot size={13} color="#22d3ee" />
        }
      </div>

      {/* Bubble */}
      <div style={{
        maxWidth: '82%',
        background: isUser
          ? 'linear-gradient(135deg, rgba(99,102,241,0.2), rgba(139,92,246,0.15))'
          : isSafety
            ? 'rgba(239,68,68,0.06)'
            : 'rgba(255,255,255,0.04)',
        border: isUser
          ? '1px solid rgba(99,102,241,0.35)'
          : isSafety
            ? '1px solid rgba(239,68,68,0.2)'
            : '1px solid rgba(255,255,255,0.08)',
        borderRadius: isUser ? '16px 16px 4px 16px' : '16px 16px 16px 4px',
        padding: '10px 14px',
        boxShadow: isUser
          ? '0 4px 20px rgba(99,102,241,0.1)'
          : '0 4px 20px rgba(0,0,0,0.3)',
      }}>
        {isUser ? (
          <p style={{ margin: 0, fontSize: '13px', color: '#c7d2fe', lineHeight: '1.6' }}>{message.content}</p>
        ) : (
          <MarkdownText text={message.content} />
        )}
        <div style={{
          fontSize: '10px', color: '#334155',
          marginTop: '5px', textAlign: isUser ? 'right' : 'left',
          fontWeight: '600', letterSpacing: '0.05em'
        }}>
          {message.timestamp}
          {!isUser && !isSystem && (
            <span style={{ marginLeft: '6px', color: '#0f766e' }}>• ARIA</span>
          )}
        </div>
      </div>
    </motion.div>
  );
};

// ─── Suggestion Chip ──────────────────────────────────────────────────────────

const SuggestionChip = ({ text, onClick }) => (
  <motion.button
    initial={{ opacity: 0, scale: 0.9 }}
    animate={{ opacity: 1, scale: 1 }}
    whileHover={{ scale: 1.03, background: 'rgba(34,211,238,0.12)' }}
    whileTap={{ scale: 0.97 }}
    onClick={() => onClick(text)}
    style={{
      background: 'rgba(34,211,238,0.06)',
      border: '1px solid rgba(34,211,238,0.2)',
      borderRadius: '20px',
      padding: '5px 12px',
      color: '#22d3ee',
      fontSize: '11px',
      fontWeight: '700',
      cursor: 'pointer',
      display: 'flex', alignItems: 'center', gap: '4px',
      transition: 'all 0.2s',
      whiteSpace: 'nowrap',
      letterSpacing: '0.02em',
    }}
  >
    <ChevronRight size={10} />
    {text}
  </motion.button>
);

// ─── Disclaimer Banner ────────────────────────────────────────────────────────

const DisclaimerBanner = () => (
  <div style={{
    padding: '8px 14px',
    background: 'rgba(217,119,6,0.06)',
    borderBottom: '1px solid rgba(217,119,6,0.15)',
    display: 'flex', gap: '8px', alignItems: 'center'
  }}>
    <Shield size={11} color="#d97706" style={{ flexShrink: 0 }} />
    <span style={{ fontSize: '10.5px', color: '#92400e', lineHeight: '1.4', letterSpacing: '0.02em' }}>
      Educational assistant — does not provide medical diagnosis or personalized treatment.
    </span>
  </div>
);

// ─── Main ChatAssistant Component ─────────────────────────────────────────────

const ChatAssistant = ({ currentView = 'diagnostic', result = null, setCurrentView }) => {
  const [isOpen, setIsOpen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isMinimised, setIsMinimised] = useState(false);
  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [suggestions, setSuggestions] = useState([]);
  const [hasUnread, setHasUnread] = useState(false);
  const [pulseButton, setPulseButton] = useState(true);

  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);
  const prevViewRef = useRef(currentView);

  const getTime = () => new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  // Initial greeting when chat opens for first time
  useEffect(() => {
    if (isOpen && messages.length === 0) {
      setIsTyping(true);
      setTimeout(() => {
        setIsTyping(false);
        const welcomeMsg = {
          role: 'assistant',
          content: `## 👋 Hello! I'm ARIA

**AI Research & Information Assistant** for TB-OS V2.0

I can help you with:
- 🧠 **Understanding AI predictions** — confidence, heatmaps, decision fusion
- 🔬 **Learning about the system** — how the AI works, workflow, architecture  
- 🫁 **Tuberculosis education** — symptoms, diagnosis, prevention
- 🗺️ **Navigating the app** — just say *"Open XAI"* or *"Go to History"*

Select a suggestion below or type anything to get started!`,
          timestamp: getTime(),
          safetyTriggered: false,
          id: Date.now(),
        };
        setMessages([welcomeMsg]);
        setSuggestions(getContextSuggestions(currentView, !!result));
      }, 600);
    }
  }, [isOpen]);

  // Update suggestions when view or result changes
  useEffect(() => {
    setSuggestions(getContextSuggestions(currentView, !!result));

    // Notify user of context change if chat is open and view changed
    if (isOpen && prevViewRef.current !== currentView && messages.length > 0) {
      const viewNames = {
        diagnostic: 'Live Diagnostics',
        validation: 'External Validation',
        xai: 'Explainable AI (XAI)',
        cdss: 'Clinical Guidance (CDSS)',
        history: 'Analysis History',
      };
      const contextMsg = {
        role: 'system',
        content: `📍 You navigated to ${viewNames[currentView] || currentView}. Ask me anything about this section!`,
        timestamp: getTime(),
        id: Date.now(),
      };
      setMessages(prev => [...prev, contextMsg]);
    }
    prevViewRef.current = currentView;
  }, [currentView, result]);

  // Auto-scroll to latest message
  useEffect(() => {
    if (messagesEndRef.current && isOpen && !isMinimised) {
      messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, isTyping, isOpen, isMinimised]);

  // Stop button pulse after 5 seconds
  useEffect(() => {
    const timer = setTimeout(() => setPulseButton(false), 5000);
    return () => clearTimeout(timer);
  }, []);

  // Focus input when opened
  useEffect(() => {
    if (isOpen && !isMinimised && inputRef.current) {
      setTimeout(() => inputRef.current?.focus(), 300);
    }
  }, [isOpen, isMinimised]);

  const sendMessage = useCallback(async (text) => {
    const userInput = (text || inputValue).trim();
    if (!userInput) return;

    setInputValue('');
    setPulseButton(false);

    // Add user message
    const userMsg = {
      role: 'user',
      content: userInput,
      timestamp: getTime(),
      id: Date.now(),
    };
    setMessages(prev => [...prev, userMsg]);
    setSuggestions([]);
    setIsTyping(true);

    // Short delay for realistic typing feel
    const delay = Math.min(300 + userInput.length * 8, 1200);

    setTimeout(() => {
      // Generate response from client-side knowledge base
      const response = generateResponse(userInput, currentView, result);

      setIsTyping(false);

      // Handle navigation
      if (response.navigateTo && setCurrentView) {
        setTimeout(() => setCurrentView(response.navigateTo), 200);
      }

      const assistantMsg = {
        role: 'assistant',
        content: response.response,
        timestamp: getTime(),
        safetyTriggered: response.safetyTriggered,
        id: Date.now() + 1,
      };

      setMessages(prev => [...prev, assistantMsg]);
      setSuggestions(response.suggestions || []);

      // Mark unread if minimised
      if (isMinimised) setHasUnread(true);
    }, delay);
  }, [inputValue, currentView, result, setCurrentView, isMinimised]);

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const clearChat = () => {
    setMessages([]);
    setSuggestions(getContextSuggestions(currentView, !!result));
  };

  const openAndFocus = () => {
    setIsOpen(true);
    setIsMinimised(false);
    setHasUnread(false);
  };

  // ─── Dimensions ───────────────────────────────────────────────────────────

  const chatWidth = isFullscreen ? '100vw' : '420px';
  const chatHeight = isFullscreen ? '100vh' : (isMinimised ? '54px' : '600px');

  // ─── Render ───────────────────────────────────────────────────────────────

  return (
    <>
      {/* ── Floating Action Button ── */}
      <AnimatePresence>
        {!isOpen && (
          <motion.button
            initial={{ scale: 0, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            exit={{ scale: 0, opacity: 0 }}
            transition={{ type: 'spring', stiffness: 300, damping: 20 }}
            onClick={openAndFocus}
            id="aria-chat-button"
            aria-label="Open ARIA AI Assistant"
            style={{
              position: 'fixed',
              bottom: '32px',
              right: '32px',
              zIndex: 9000,
              width: '58px',
              height: '58px',
              borderRadius: '50%',
              border: 'none',
              cursor: 'pointer',
              background: 'linear-gradient(135deg, #0891b2, #6366f1)',
              boxShadow: pulseButton
                ? '0 0 0 0 rgba(34,211,238,0.7)'
                : '0 8px 32px rgba(8,145,178,0.4)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              transition: 'box-shadow 0.3s',
            }}
            whileHover={{ scale: 1.1, boxShadow: '0 12px 40px rgba(8,145,178,0.6)' }}
            whileTap={{ scale: 0.95 }}
          >
            {/* Pulse ring */}
            {pulseButton && (
              <motion.div
                animate={{ scale: [1, 1.8], opacity: [0.6, 0] }}
                transition={{ duration: 1.2, repeat: Infinity }}
                style={{
                  position: 'absolute',
                  inset: 0, borderRadius: '50%',
                  border: '2px solid rgba(34,211,238,0.8)',
                }}
              />
            )}
            <MessageSquare size={24} color="white" />
            {/* Unread badge */}
            {hasUnread && (
              <div style={{
                position: 'absolute', top: '2px', right: '2px',
                width: '14px', height: '14px', borderRadius: '50%',
                background: '#ef4444', border: '2px solid #05080a',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
                fontSize: '8px', color: 'white', fontWeight: 'bold',
              }}>!</div>
            )}
          </motion.button>
        )}
      </AnimatePresence>

      {/* ── Chat Window ── */}
      <AnimatePresence>
        {isOpen && (
          <motion.div
            initial={{ opacity: 0, scale: 0.85, y: 30, originX: 1, originY: 1 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.85, y: 30 }}
            transition={{ type: 'spring', stiffness: 280, damping: 24 }}
            id="aria-chat-window"
            style={{
              position: 'fixed',
              bottom: isFullscreen ? 0 : '32px',
              right: isFullscreen ? 0 : '32px',
              zIndex: 9100,
              width: chatWidth,
              height: chatHeight,
              display: 'flex',
              flexDirection: 'column',
              background: '#080f1a',
              border: isFullscreen ? 'none' : '1px solid rgba(34,211,238,0.18)',
              borderRadius: isFullscreen ? 0 : '20px',
              overflow: 'hidden',
              boxShadow: '0 30px 100px rgba(0,0,0,0.8), 0 0 60px rgba(34,211,238,0.06)',
              transition: 'width 0.3s ease, height 0.3s ease, border-radius 0.3s ease, bottom 0.3s ease, right 0.3s ease',
            }}
          >
            {/* Top accent line */}
            <div style={{ height: '2px', background: 'linear-gradient(90deg, transparent, #22d3ee, #6366f1, transparent)' }} />

            {/* ── Header ── */}
            <div style={{
              padding: '12px 16px',
              background: 'rgba(10,21,32,0.98)',
              borderBottom: '1px solid rgba(255,255,255,0.06)',
              display: 'flex', alignItems: 'center', justifyContent: 'space-between',
              flexShrink: 0,
              cursor: 'default',
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <motion.div
                  animate={{ boxShadow: ['0 0 8px rgba(34,211,238,0.4)', '0 0 20px rgba(34,211,238,0.6)', '0 0 8px rgba(34,211,238,0.4)'] }}
                  transition={{ duration: 2, repeat: Infinity }}
                  style={{
                    width: '34px', height: '34px',
                    background: 'linear-gradient(135deg, rgba(34,211,238,0.15), rgba(99,102,241,0.15))',
                    border: '1px solid rgba(34,211,238,0.4)',
                    borderRadius: '10px', display: 'flex', alignItems: 'center', justifyContent: 'center',
                  }}
                >
                  <Sparkles size={16} color="#22d3ee" />
                </motion.div>
                <div>
                  <div style={{ fontSize: '13px', fontWeight: '800', color: '#e2e8f0', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
                    ARIA <span style={{ color: '#22d3ee' }}>Assistant</span>
                  </div>
                  <div style={{ fontSize: '10px', color: '#334155', fontWeight: '600', letterSpacing: '0.08em', textTransform: 'uppercase', display: 'flex', alignItems: 'center', gap: '5px' }}>
                    <div style={{ width: '5px', height: '5px', borderRadius: '50%', background: '#10b981', boxShadow: '0 0 5px #10b981' }} />
                    TB-OS V2.0 · Educational AI
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
                <motion.button
                  whileHover={{ scale: 1.1, background: 'rgba(239,68,68,0.1)' }}
                  onClick={clearChat}
                  title="Clear conversation"
                  style={{
                    width: '28px', height: '28px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)',
                    background: 'rgba(255,255,255,0.04)', cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center',
                    transition: 'all 0.2s',
                  }}
                >
                  <Trash2 size={12} color="#475569" />
                </motion.button>
                <motion.button
                  whileHover={{ scale: 1.1, background: 'rgba(34,211,238,0.08)' }}
                  onClick={() => setIsMinimised(!isMinimised)}
                  title={isMinimised ? 'Expand' : 'Minimise'}
                  style={{
                    width: '28px', height: '28px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)',
                    background: 'rgba(255,255,255,0.04)', cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center',
                    transition: 'all 0.2s',
                  }}
                >
                  <motion.div animate={{ rotate: isMinimised ? 180 : 0 }} transition={{ duration: 0.25 }}>
                    <ChevronDown size={13} color="#64748b" />
                  </motion.div>
                </motion.button>
                <motion.button
                  whileHover={{ scale: 1.1, background: 'rgba(34,211,238,0.08)' }}
                  onClick={() => setIsFullscreen(!isFullscreen)}
                  title={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
                  style={{
                    width: '28px', height: '28px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)',
                    background: 'rgba(255,255,255,0.04)', cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center',
                    transition: 'all 0.2s',
                  }}
                >
                  {isFullscreen
                    ? <Minimize2 size={12} color="#64748b" />
                    : <Maximize2 size={12} color="#64748b" />
                  }
                </motion.button>
                <motion.button
                  whileHover={{ scale: 1.1, background: 'rgba(239,68,68,0.1)' }}
                  onClick={() => setIsOpen(false)}
                  title="Close assistant"
                  style={{
                    width: '28px', height: '28px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)',
                    background: 'rgba(255,255,255,0.04)', cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center',
                    transition: 'all 0.2s',
                  }}
                >
                  <X size={13} color="#64748b" />
                </motion.button>
              </div>
            </div>

            {/* ── Collapsible Body ── */}
            <AnimatePresence>
              {!isMinimised && (
                <motion.div
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: 'auto', opacity: 1, flex: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  transition={{ duration: 0.25 }}
                  style={{ display: 'flex', flexDirection: 'column', minHeight: 0, flex: 1 }}
                >
                  {/* Disclaimer */}
                  <DisclaimerBanner />

                  {/* ── Messages Area ── */}
                  <div
                    id="aria-messages"
                    style={{
                      flex: 1,
                      overflowY: 'auto',
                      padding: '8px 0',
                      scrollBehavior: 'smooth',
                    }}
                  // Custom scrollbar via inline style (fallback)
                  >
                    {messages.map((msg, idx) => (
                      <MessageBubble key={msg.id || idx} message={msg} isLatest={idx === messages.length - 1} />
                    ))}
                    {isTyping && <TypingIndicator />}
                    <div ref={messagesEndRef} />
                  </div>

                  {/* ── Suggestions ── */}
                  <AnimatePresence>
                    {suggestions.length > 0 && !isTyping && (
                      <motion.div
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: 'auto' }}
                        exit={{ opacity: 0, height: 0 }}
                        style={{
                          padding: '8px 14px',
                          borderTop: '1px solid rgba(255,255,255,0.04)',
                          background: 'rgba(0,0,0,0.3)',
                        }}
                      >
                        <div style={{ fontSize: '10px', color: '#334155', fontWeight: '700', letterSpacing: '0.1em', textTransform: 'uppercase', marginBottom: '6px' }}>
                          Suggested Questions
                        </div>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                          {suggestions.slice(0, 5).map((s, i) => (
                            <SuggestionChip key={i} text={s} onClick={sendMessage} />
                          ))}
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  {/* ── Input Bar ── */}
                  <div style={{
                    padding: '10px 14px',
                    borderTop: '1px solid rgba(255,255,255,0.06)',
                    background: 'rgba(10,21,32,0.98)',
                    flexShrink: 0,
                    display: 'flex', gap: '8px', alignItems: 'center',
                  }}>
                    <input
                      ref={inputRef}
                      id="aria-input"
                      value={inputValue}
                      onChange={(e) => setInputValue(e.target.value)}
                      onKeyDown={handleKeyDown}
                      placeholder="Ask ARIA anything about TB-OS or tuberculosis..."
                      disabled={isTyping}
                      autoComplete="off"
                      aria-label="Chat input"
                      style={{
                        flex: 1,
                        background: 'rgba(255,255,255,0.04)',
                        border: '1px solid rgba(255,255,255,0.08)',
                        borderRadius: '12px',
                        padding: '9px 14px',
                        color: '#e2e8f0',
                        fontSize: '13px',
                        outline: 'none',
                        transition: 'border-color 0.2s, box-shadow 0.2s',
                        fontFamily: 'inherit',
                      }}
                      onFocus={(e) => {
                        e.target.style.borderColor = 'rgba(34,211,238,0.35)';
                        e.target.style.boxShadow = '0 0 0 3px rgba(34,211,238,0.06)';
                      }}
                      onBlur={(e) => {
                        e.target.style.borderColor = 'rgba(255,255,255,0.08)';
                        e.target.style.boxShadow = 'none';
                      }}
                    />
                    <motion.button
                      whileHover={{ scale: 1.08 }}
                      whileTap={{ scale: 0.92 }}
                      onClick={() => sendMessage()}
                      disabled={isTyping || !inputValue.trim()}
                      id="aria-send-button"
                      aria-label="Send message"
                      style={{
                        width: '38px', height: '38px',
                        borderRadius: '12px',
                        border: 'none',
                        background: inputValue.trim() && !isTyping
                          ? 'linear-gradient(135deg, #0891b2, #6366f1)'
                          : 'rgba(255,255,255,0.04)',
                        cursor: inputValue.trim() && !isTyping ? 'pointer' : 'not-allowed',
                        display: 'flex', alignItems: 'center', justifyContent: 'center',
                        transition: 'all 0.2s',
                        flexShrink: 0,
                        opacity: isTyping ? 0.5 : 1,
                      }}
                    >
                      {isTyping
                        ? <RefreshCcw size={14} color="#64748b" style={{ animation: 'spin 1s linear infinite' }} />
                        : <Send size={14} color={inputValue.trim() ? 'white' : '#475569'} />
                      }
                    </motion.button>
                  </div>

                  {/* Footer info */}
                  <div style={{
                    padding: '5px 14px 8px',
                    background: 'rgba(10,21,32,0.98)',
                    textAlign: 'center',
                    fontSize: '9.5px',
                    color: '#1e293b',
                    fontWeight: '600',
                    letterSpacing: '0.08em',
                    textTransform: 'uppercase',
                  }}>
                    TB-OS V2.0 · AI Knowledge Assistant · Educational Use Only
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Spin keyframe for send button */}
      <style>{`
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
        #aria-messages::-webkit-scrollbar { width: 3px; }
        #aria-messages::-webkit-scrollbar-track { background: transparent; }
        #aria-messages::-webkit-scrollbar-thumb { background: rgba(34,211,238,0.15); border-radius: 10px; }
        #aria-messages::-webkit-scrollbar-thumb:hover { background: rgba(34,211,238,0.3); }
        #aria-input::placeholder { color: #334155; }
      `}</style>
    </>
  );
};

export default ChatAssistant;
