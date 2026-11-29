// Sahayak: understands a spoken or typed sentence by meaning (a small multilingual sentence
// embedding model), then carries out one checked action. Keyword rules are only a fallback.
// Anything that deletes, sends, or calls asks the user Haan / Nahi first.
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const screenEl = $('screen');
  const chatEl = $('chat');
  const choicesEl = $('choices');
  const statusEl = $('status');

  const EMB_ID = 'Xenova/paraphrase-multilingual-MiniLM-L12-v2';
  const LIB_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';
  const MATCH_THRESHOLD = 0.5;
  const MAX_ITEMS = 30;

  // aliases: other ways people say the name, in Hindi (Devanagari), Hinglish and English.
  const CHATS = [
    { name: 'Ramesh ji', aliases: ['रमेश', 'रमेश जी', 'ramesh'], msgs: ['Kal aayenge na?'] },
    { name: 'Family group', aliases: ['फैमिली', 'फैमिली ग्रुप', 'परिवार', 'ग्रुप', 'family', 'group'], msgs: ['Ye photo dekhiye!'] },
    { name: 'Priya (behen)', aliases: ['प्रिया', 'priya', 'बहन', 'behen', 'didi'], msgs: ['Rakhi ka plan kya hai?'] },
    { name: 'Sharma ji', aliases: ['शर्मा', 'sharma'], msgs: ['Dawai le li?'] },
    { name: 'Office group', aliases: ['ऑफिस', 'ऑफ़िस', 'office'], msgs: ['Meeting 4 baje hai'] },
  ];

  const state = {
    lang: 'hi',
    mode: 'learn',          // 'learn' = user taps; 'do' = routine steps move on by themselves
    screen: 'home',
    openListId: null,
    editIndex: null,
    listNameFor: null,      // 'create' or 'rename': the next utterance is a list name
    slot: null,             // { kind: 'contact' | 'message', intent, contact, message, kind } while one detail is missing
    contact: null,          // WhatsApp chat currently open
    call: null,             // { contact, kind } while a call screen is open
    sent: CHATS.map(() => []),
    draft: '',
    task: null,
    expect: null,
    token: null,
    pending: null,          // { intent, data } waiting for Haan / Nahi
    failures: 0,
    busy: false,
    toast: '',
    notes: [],
    embed: null,            // embedding function, once the model loads
    samples: [],            // [{ intent, vec }]
    thread: null,           // the saved conversation this session is part of
    ctx: { contact: null, listId: null, lastMessage: '', lastCall: null }, // shared memory across turns
  };

  // ---------- helpers ----------
  const L = (pair) => (state.lang === 'hi' ? pair[0] : pair[1]);
  const langCode = () => (state.lang === 'hi' ? 'hi-IN' : 'en-IN');
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
  const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 6);

  const store = {
    get(key, fallback) {
      try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch (e) { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* storage may be blocked */ }
    },
  };
  const MAX_THREADS = 20;
  const threads = store.get('sahayak-threads', []);
  const saveThreads = () => store.set('sahayak-threads', threads.slice(-MAX_THREADS));
  // Every turn is saved to the open thread, together with the shared context.
  function record(role, text) {
    if (!state.thread) return;
    state.thread.turns.push({ role, text: String(text).slice(0, 300) });
    state.thread.turns = state.thread.turns.slice(-40);
    state.thread.ctx = state.ctx;
    state.thread.updated = Date.now();
    saveThreads();
  }
  state.notes = store.get('sahayak-notes', []);

  const saveNotes = () => store.set('sahayak-notes', state.notes);
  const findList = (id) => state.notes.find((n) => n.id === id) || null;
  const touch = (note) => { note.updated = Date.now(); saveNotes(); };

  function matchList(title) {
    const q = (title || '').toLowerCase().trim();
    if (!q) return findList(state.openListId);
    let best = null;
    let score = 0;
    state.notes.forEach((n) => {
      const nt = n.title.toLowerCase();
      let s = 0;
      if (nt === q) s = 3;
      else if (nt.includes(q) || q.includes(nt)) s = 2;
      else s = q.split(/\s+/).filter((w) => w && nt.includes(w)).length;
      if (s > score) {
        score = s;
        best = n;
      }
    });
    return best;
  }

  // ---------- static interface text ----------
  const I18N = {
    title: ['Sahayak', 'Sahayak'],
    langLabel: ['Bhasha / Language', 'Language'],
    modeLabel: ['Mode', 'Mode'],
    optHindi: ['Hindi', 'Hindi'],
    optEnglish: ['English', 'English'],
    modeLearn: ['Learning mode (aap khud dabayenge)', 'Learning mode (you tap)'],
    modeDo: ['Do-it-for-me mode', 'Do-it-for-me mode'],
    placeholder: ['Yahan type kijiye ya mic dabayein', 'Type here or press the mic'],
    send: ['Bhejein', 'Send'],
    micLabel: ['Bolne ke liye mic dabayein', 'Press to speak'],
    choiceWa: ['WhatsApp', 'WhatsApp'],
    choiceNotes: ['Nayi list', 'New list'],
    choiceSearch: ['Google search', 'Google search'],
    yes: ['Haan', 'Yes'],
    no: ['Nahi', 'No'],
  };
  const T = (key) => I18N[key][state.lang === 'hi' ? 0 : 1];

  function applyLang() {
    document.documentElement.lang = state.lang;
    document.querySelectorAll('[data-i18n]').forEach((el) => { el.textContent = T(el.dataset.i18n); });
    document.querySelectorAll('[data-i18n-ph]').forEach((el) => { el.placeholder = T(el.dataset.i18nPh); });
    $('lang').value = state.lang;
    $('mode').value = state.mode;
    render();
  }

  // ---------- understanding by meaning ----------
  // Each intent has example sentences in several forms. The sentence the user says is
  // compared with all of them, and the closest intent wins if it is close enough.
  const SAMPLES = {
    wa_open: ['WhatsApp kholo', 'whatsapp kholiye', 'open whatsapp', 'WhatsApp khol do'],
    wa_status: ['WhatsApp status par photo lagao', 'meri photo WhatsApp status par lagao', 'put my photo on whatsapp status', 'whatsapp status mein photo daalo'],
    wa_message: ['isko ye text karo', 'usko message bhejo ki kal aaunga', 'Ramesh ji ko text karo', 'send him a message saying I am coming', 'ise ye likh do'],
    wa_call: ['isko video call karo', 'Priya ko voice call karo', 'call karo', 'video call lagao', 'is ko call karna hai'],
    notes_create: ['ek nayi list banao', 'nayi list chahiye', 'make a new list', 'notes mein list banao', 'list banani hai'],
    notes_rename: ['is list ka naam Birthday rakh do', 'list ka naam badal do', 'rename this list to shopping', 'naam Birthday rakho'],
    notes_delete: ['ye list delete karni hai', 'is list ko hata do', 'delete this list', 'list delete kar do'],
    notes_save: ['list save kar do', 'ho gaya, save karo', 'save this list', 'theek hai, save karo'],
    notes_open: ['shopping wali list kholo', 'birthday list dikhao', 'open the shopping list', 'meri list kholo'],
    search: ['google par cricket score dhoondo', 'google search karna hai', 'search for weather today', 'cricket score dekhna hai'],
    cancel: ['band karo', 'ruk jao', 'cancel karo', 'nahi, rehne do'],
  };

  // Keyword fallback, only used when the model has not loaded.
  function keywordIntent(t) {
    const has = (re) => re.test(t);
    if (has(/video call|voice call|call karo|call karna|call lagao/)) return 'wa_call';
    if (has(/text karo|message|bhejo|likh do|ye likho|bolo ki/)) return 'wa_message';
    if (has(/whatsapp|व्हाट्स|वाट्स/) && has(/status|स्टेटस|photo|फोटो|picture|story/)) return 'wa_status';
    if (has(/whatsapp|व्हाट्स|वाट्स/) && has(/kholo|khol|open|खोल/)) return 'wa_open';
    if (has(/google|search|सर्च|गूगल|dhoond|ढूंढ|खोज/)) return 'search';
    if (has(/naam|name/) && has(/rakh|badal|rename/)) return 'notes_rename';
    if (has(/delete|hata|हटा|डिलीट/)) return 'notes_delete';
    if (has(/save|सेव|ho gaya|हो गया/)) return 'notes_save';
    if (has(/kholo|open|खोल|dikhao|दिखाओ/)) return 'notes_open';
    if (has(/nayi|naya|nai|banao|banani|बनाओ|नई|नया|new list|make/)) return 'notes_create';
    if (has(/band karo|cancel|ruk jao|रद्द/)) return 'cancel';
    return null;
  }

  async function loadUnderstanding() {
    statusEl.textContent = L(['Samajh ka model load ho raha hai (pehli baar thoda time lagega)...', 'Loading the understanding model (the first time takes a while)...']);
    try {
      const { pipeline } = await import(LIB_URL);
      const extractor = await pipeline('feature-extraction', EMB_ID, { dtype: 'q8' });
      const embed = async (text) => {
        const out = await extractor(text, { pooling: 'mean', normalize: true });
        return Array.from(out.data);
      };
      const samples = [];
      for (const [intent, list] of Object.entries(SAMPLES)) {
        for (const s of list) samples.push({ intent, vec: await embed(s) });
      }
      state.samples = samples;
      state.embed = embed;
    } catch (e) {
      console.warn('Model did not load; using keyword understanding', e);
      state.embed = null;
    } finally {
      statusEl.textContent = '';
    }
  }

  const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);

  async function understand(text) {
    if (state.embed) {
      try {
        const vec = await state.embed(text);
        let best = { intent: null, score: 0 };
        state.samples.forEach((s) => {
          const score = dot(vec, s.vec);
          if (score > best.score) best = { intent: s.intent, score };
        });
        if (best.score >= MATCH_THRESHOLD) return best.intent;
      } catch (e) {
        console.warn('Embedding failed; using keyword understanding', e);
      }
    }
    return keywordIntent(text.toLowerCase());
  }

  // ---------- slots: names, messages, list titles ----------
  const DROP = new Set(['karo', 'kar', 'do', 'do', 'banao', 'bana', 'mujhe', 'chahiye', 'ek', 'par', 'pe', 'ki', 'ke',
    'ka', 'mein', 'meri', 'mera', 'list', 'notes', 'note', 'search', 'google', 'photo', 'picture', 'whatsapp',
    'status', 'story', 'a', 'the', 'my', 'to', 'i', 'want', 'make', 'new', 'naya', 'nayi', 'nai', 'open', 'kholo',
    'khol', 'for', 'on', 'add', 'please', 'and', 'aur', 'गूगल', 'सर्च', 'लिस्ट', 'hai', 'rakho', 'rakh', 'naam',
    'delete', 'hata', 'dhoondo', 'dhoondho', 'karna', 'karni', 'isko', 'usko', 'ise', 'is', 'ye', 'yeh', 'wali',
    'call', 'video', 'voice', 'text', 'message', 'bhejo', 'save', 'kar', 'badal', 'rename', 'this']);

  function cleanText(raw) {
    return raw.replace(/[?!.,।:]/g, ' ').split(/\s+/).filter((w) => w && !DROP.has(w.toLowerCase())).join(' ');
  }

  function splitItems(raw) {
    return raw.replace(/ (और|aur|and) /gi, ',').split(/[,।]/).map((s) => cleanText(s)).filter(Boolean);
  }

  // "naam Birthday rakho" -> Birthday ; "Shopping naam ki list" -> Shopping
  function extractName(raw) {
    let m = raw.match(/(?:naam|name)\s+(?:ka\s+|ki\s+|ke\s+)?(.+)$/i);
    if (m) {
      const cut = m[1].split(/\s+(?:rakh|rakho|rakhdo|rakh do|hai|karo|kar do|do|banao|ki list|list)\b/i)[0];
      const name = cleanText(cut.replace(/[,।]/g, ' '));
      if (name) return name;
    }
    m = raw.match(/^(.+?)\s+(?:naam|name)\s+(?:ki|ka|ke)?/i);
    if (m) {
      const name = cleanText(m[1]);
      if (name) return name;
    }
    return '';
  }

  // Finds which WhatsApp chat the user means, from the sentence or the open chat ("isko").
  function resolveContact(raw) {
    if (state.screen === 'wa_chat' && state.contact !== null && /\b(isko|ise|usko|ko|isse)\b/i.test(raw)) {
      return state.contact;
    }
    const t = raw.toLowerCase();
    const i = CHATS.findIndex((c) => t.includes(c.name.toLowerCase().split(' ')[0]));
    if (i >= 0) return i;
    return state.contact;
  }

  function extractMessage(raw) {
    const m = raw.match(/(?:ye|yeh|ki|bolo|likho|kehna|kehdo|message)\s*[:,-]?\s*(?:ki\s+)?(.+)$/i);
    if (m) {
      const msg = m[1].replace(/\s*(bhej do|bhejo|kar do|karo|text karo|send)\s*$/i, '').trim();
      if (msg.length > 1) return msg.slice(0, 200);
    }
    return '';
  }

  // ---------- the interface text and the phone ----------
  const TILE_COLORS = ['#e76f51', '#2a9d8f', '#e9c46a', '#264653', '#8ab17d', '#b5838d'];
  const ICON = (id, emoji, label, color) =>
    `<div class="icon" data-id="${id}"><span style="background:${color}">${emoji}</span>${label}</div>`;
  const BTN = (id, label, cls = 'btn') => `<div class="${cls}" data-id="${id}">${label}</div>`;

  function speak(text) {
    if (!text) return Promise.resolve();
    addMsg('bot', text);
    record('bot', text);
    return new Promise((resolve) => {
      if (!('speechSynthesis' in window)) return resolve();
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = langCode();
      u.onend = resolve;
      u.onerror = resolve;
      speechSynthesis.speak(u);
      return undefined;
    });
  }

  function addMsg(who, text) {
    const div = document.createElement('div');
    div.className = `msg ${who}`;
    div.textContent = text;
    chatEl.appendChild(div);
    chatEl.scrollTop = chatEl.scrollHeight;
  }

  function showChoices(options) {
    choicesEl.textContent = '';
    options.forEach((o) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = o.label;
      b.addEventListener('click', () => {
        choicesEl.textContent = '';
        o.onClick();
      });
      choicesEl.appendChild(b);
    });
  }

  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;

  function listen() {
    const start = () => {
      if (!SR) {
        speak(L(['Is browser mein mic nahi chal raha. Neeche type kijiye.', 'The mic does not work in this browser. Please type below.']));
        return;
      }
      const rec = new SR();
      rec.lang = langCode();
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      statusEl.textContent = L(['Sun raha hoon...', 'Listening...']);
      rec.onresult = (e) => {
        statusEl.textContent = '';
        handleText(e.results[0][0].transcript);
      };
      rec.onerror = (e) => {
        statusEl.textContent = '';
        addMsg('sys', `Mic error: ${e.error}`);
        if (e.error === 'no-speech') {
          speak(L(['Main sun raha hoon. Bolna shuru kijiye.', 'I am listening. Please start speaking.']));
        } else if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
          speak(L(['Mic ki permission allow kijiye (address bar ke lock icon se).', 'Please allow the mic (lock icon in the address bar).']));
        } else {
          speak(L(['Mic mein dikkat hui. Neeche type kijiye.', 'There was a mic problem. Please type below.']));
        }
      };
      try { rec.start(); } catch (err) { statusEl.textContent = ''; }
    };
    // Wait until the app stops speaking, so the mic does not hear its own voice.
    if ('speechSynthesis' in window && speechSynthesis.speaking) {
      const timer = setInterval(() => {
        if (!speechSynthesis.speaking) {
          clearInterval(timer);
          start();
        }
      }, 150);
    } else {
      start();
    }
  }

  // ---------- main routing ----------
  const CONFIRM_INTENTS = new Set(['wa_status', 'wa_message', 'wa_call', 'notes_delete', 'search']);

  async function handleText(raw) {
    const text = (raw || '').trim();
    if (!text) return;
    choicesEl.textContent = '';
    if (!state.thread) openThread();
    addMsg('user', text);
    record('user', text);
    const t = text.toLowerCase();

    if (/mode badlo|mode badal|mode change/.test(t)) {
      setMode(state.mode === 'learn' ? 'do' : 'learn');
      return;
    }
    if (state.pending) {
      answerPending(t);
      return;
    }
    if (state.listNameFor) {
      const mode = state.listNameFor;
      state.listNameFor = null;
      const name = (cleanText(text) || text).slice(0, 40);
      if (mode === 'create') createList(name);
      else renameOpenList(name);
      return;
    }
    if (state.slot) {
      const s = state.slot;
      if (/band karo|cancel|रद्द/.test(t)) {
        state.slot = null;
        speak(L(['Theek hai, ruk gaya.', 'Okay, I have stopped.']));
        return;
      }
      if (s.kind === 'contact') {
        const c = findContact(text);
        if (c === null) {
          speak(L(['Kiski chat? Naam bolein, ya neeche se chuniye.', 'Which chat? Please say the name, or choose below.']));
          showChoices(CHATS.map((ch) => ({ label: ch.name, onClick: () => handleText(ch.name) })));
          return;
        }
        state.slot = null;
        waFlow(s.intent, { contact: c, message: s.message, kind: s.callKind });
        return;
      }
      if (s.kind === 'message') {
        state.slot = null;
        const message = text.slice(0, 200);
        state.draft = message;
        render();
        askConfirm('wa_message', { contact: s.contact, message });
        return;
      }
    }
    if (state.editIndex !== null) {
      const index = state.editIndex + 1;
      state.editIndex = null;
      speak(perform('edit_item', { index, text: splitItems(text).join(', ') || text }));
      return;
    }
    if (state.task) {
      if (state.task.steps[state.task.step]?.skippable && /skip|छोड़|chhod/.test(t)) {
        advance();
        return;
      }
      if (/band karo|cancel|रद्द/.test(t)) {
        speak(cancelTask());
        return;
      }
      speak(L(['Pehla kaam chal raha hai. Band karne ke liye "band karo" bolein.', 'A task is running. Say "cancel" to stop it.']));
      return;
    }
    if (state.busy) {
      speak(L(['Ek second rukiye, main pehle wala kaam samajh raha hoon.', 'Just a second, I am still handling the last thing.']));
      return;
    }

    state.busy = true;
    let intent = null;
    try {
      intent = await understand(text);
    } finally {
      state.busy = false;
    }
    route(intent, text);
  }

  function route(intent, text) {
    if (!intent) {
      if (state.screen === 'note_edit' && state.openListId) {
        const items = splitItems(text);
        if (items.length) {
          perform('add_items', { items });
          return;
        }
      }
      noMatch(text);
      return;
    }
    state.failures = 0;

    switch (intent) {
      case 'wa_status':
        askConfirm('wa_status', {});
        return;
      case 'search': {
        const query = cleanText(text);
        if (!query) {
          speak(L(['Kya search karna hai? Bolein.', 'What should I search for? Please say it.']));
          return;
        }
        askConfirm('search', { query });
        return;
      }
      case 'notes_create': {
        const name = extractName(text);
        if (name) createList(name);
        else startNewList();
        return;
      }
      case 'wa_open':
        waFlow('wa_open', parseWa(text));
        return;
      case 'notes_rename': {
        const name = extractName(text);
        if (!state.openListId) {
          speak(L(['Pehle koi list kholiye.', 'Please open a list first.']));
          return;
        }
        if (!name) {
          state.listNameFor = 'rename';
          speak(L(['Naya naam kya rakhein?', 'What should the new name be?']));
          return;
        }
        renameOpenList(name);
        return;
      }
      case 'notes_delete':
        if (!state.openListId) {
          speak(L(['Kaunsi list delete karni hai? Pehle list kholiye.', 'Which list should I delete? Please open it first.']));
          return;
        }
        askConfirm('notes_delete', {});
        return;
      case 'notes_save':
        perform('save_list', {});
        return;
      case 'notes_open':
        perform('open_list', { title: cleanText(text) });
        return;
      case 'wa_message':
        waFlow('wa_message', parseWa(text));
        return;
      case 'wa_call':
        waFlow('wa_call', parseWa(text));
        return;
      case 'cancel':
        speak(cancelTask());
        return;
      default:
        noMatch(text);
    }
  }

  // Shows a Haan / Nahi question for any action that changes something outside the list.
  function askConfirm(intent, data) {
    state.pending = { intent, data };
    speak(confirmQuestion(intent, data));
    showChoices([
      { label: T('yes'), onClick: () => handleText(L(['haan', 'yes'])) },
      { label: T('no'), onClick: () => handleText(L(['nahi', 'no'])) },
    ]);
  }

  function confirmQuestion(intent, d) {
    if (intent === 'search') return L([`Google par "${d.query}" search karun? Haan ya Nahi bolein.`, `Search Google for "${d.query}"? Say Yes or No.`]);
    if (intent === 'wa_status') return L(['WhatsApp status par step-by-step madad karun? Haan ya Nahi bolein.', 'Shall I guide you to post on WhatsApp Status, step by step? Say Yes or No.']);
    if (intent === 'wa_message') {
      const who = CHATS[d.contact].name;
      return L([`${who} ko "${d.message}" bhejun? Haan ya Nahi bolein.`, `Send "${d.message}" to ${who}? Say Yes or No.`]);
    }
    if (intent === 'wa_call') {
      const who = CHATS[d.contact].name;
      return L([`${who} ko ${d.kind === 'video' ? 'video' : 'voice'} call karun? Haan ya Nahi bolein.`, `Make a ${d.kind} call to ${who}? Say Yes or No.`]);
    }
    return L(['Ye list delete karni hai? Haan ya Nahi bolein.', 'Delete this list? Say Yes or No.']);
  }

  function answerPending(t) {
    const p = state.pending;
    if (/(^|\s)(haan|haa|han|ha|ji|yes|हाँ|हां|हा|जी|सही|ठीक|bhejo|karo)(\s|$|[।!.])/.test(t)) {
      state.pending = null;
      speak(runConfirmed(p));
      return;
    }
    if (/(^|\s)(nahi|nahin|nhi|no|नहीं|नही|नहि)(\s|$|[।!.])/.test(t)) {
      state.pending = null;
      speak(L(['Theek hai, ye nahi karte.', 'Okay, I will not do that.']));
      return;
    }
    speak(L(['Haan ya Nahi bolein.', 'Please say Yes or No.']));
  }

  function runConfirmed(p) {
    switch (p.intent) {
      case 'wa_status':
        startGuide({ type: 'wa', query: '' });
        return '';
      case 'search':
        startGuide({ type: 'google', query: p.data.query });
        return '';
      case 'notes_delete':
        return perform('delete_list', {});
      case 'wa_message': {
        const c = p.data.contact;
        state.sent[c].push(p.data.message);
        state.ctx.contact = c;
        state.ctx.lastMessage = p.data.message;
        state.contact = c;
        state.screen = 'wa_chat';
        state.draft = '';
        render();
        return L([`Bhej diya: "${p.data.message}" (demo).`, `Sent: "${p.data.message}" (demo).`]);
      }
      case 'wa_call':
        state.call = { contact: p.data.contact, kind: p.data.kind };
        state.ctx.contact = p.data.contact;
        state.ctx.lastCall = p.data.kind;
        state.screen = 'wa_call';
        render();
        return L([`${CHATS[p.data.contact].name} ko ${p.data.kind === 'video' ? 'video' : 'voice'} call lag gayi (demo).`, `${p.data.kind === 'video' ? 'Video' : 'Voice'} call to ${CHATS[p.data.contact].name} started (demo).`]);
      default:
        return '';
    }
  }

  function noMatch(heard) {
    state.failures += 1;
    if (state.failures >= 2) {
      state.failures = 0;
      speak(L(['Mujhe samajh nahi aa raha. Neeche se kaam chuniye.', 'I still do not understand. Please choose a task below.']));
      showChoices([
        { label: T('choiceWa'), onClick: () => { state.screen = 'wa_chats'; render(); } },
        { label: T('choiceNotes'), onClick: () => startNewList() },
        { label: T('choiceSearch'), onClick: () => speak(L(['Kya search karna hai? Bolein.', 'What should I search for? Please say it.'])) },
      ]);
      return;
    }
    speak(L(['Maaf kijiye, samajh nahi aaya. Phir se boliye.', 'Sorry, I did not understand. Please say it again.']));
    if (heard) addMsg('sys', `${L(['Maine suna:', 'I heard:'])} "${heard}"`);
  }

  function setMode(m) {
    state.mode = m;
    $('mode').value = m;
    speak(m === 'do'
      ? L(['Do-it-for-me mode on. Main routine kaam khud karunga, lekin final button aap hi dabayenge.', 'Do-it-for-me mode is on. I will do routine steps, but you will always press the final button.'])
      : L(['Learning mode on. Main button dikhaunga, aap khud dabayenge.', 'Learning mode is on. I will show the button, and you tap it.']));
  }

  // ---------- actions on the lists and apps ----------
  // Carries out one action (after any Haan). Returns the sentence to say.
  function perform(action, a) {
    switch (action) {
      case 'create_list':
        if (a.title) createList(a.title);
        else startNewList();
        return '';
      case 'open_list': {
        const note = matchList(a.title);
        if (!note) {
          showChoices(state.notes.slice(-4).map((n) => ({ label: n.title, onClick: () => speak(perform('open_list', { title: n.title })) })));
          return L(['Ye list nahi mili. In mein se chuniye.', 'I could not find that list. Please choose one of these.']);
        }
        openList(note.id);
        return L([`${note.title} khul gayi hai.`, `${note.title} is open.`]);
      }
      case 'add_items': {
        const note = findList(state.openListId);
        if (!note) return L(['Pehle list kholiye.', 'Please open a list first.']);
        note.items.push(...a.items);
        note.items = note.items.slice(0, MAX_ITEMS);
        touch(note);
        render();
        return L(['Add ho gaya. Aur kuch? Ya save bolein.', 'Added. Anything else? Or say save.']);
      }
      case 'edit_item': {
        const note = findList(state.openListId);
        if (!note || !a.index || a.index > note.items.length || !a.text) {
          return L(['Kaunsa item? Number aur naya text bolein.', 'Which item? Please say the number and the new text.']);
        }
        note.items[a.index - 1] = a.text;
        touch(note);
        render();
        return L(['Badal diya.', 'Changed.']);
      }
      case 'delete_list': {
        const note = findList(state.openListId);
        if (!note) return L(['Ye list nahi mili.', 'I could not find that list.']);
        state.notes = state.notes.filter((n) => n.id !== note.id);
        if (state.ctx.listId === note.id) state.ctx.listId = null;
        state.openListId = null;
        state.screen = 'notes';
        saveNotes();
        render();
        return L(['List delete ho gayi.', 'The list is deleted.']);
      }
      case 'save_list':
        closeList();
        return L(['List save ho gayi hai.', 'Your list is saved.']);
      default:
        return '';
    }
  }

  function renameOpenList(name) {
    const note = findList(state.openListId);
    if (!note) {
      speak(L(['Pehle koi list kholiye.', 'Please open a list first.']));
      return;
    }
    note.title = name.slice(0, 40);
    touch(note);
    render();
    speak(L([`Naam ${note.title} ho gaya.`, `The name is now ${note.title}.`]));
  }

  // ---------- WhatsApp slots: contact, message, and call type are read from the whole sentence ----------
  function levenshtein(a, b) {
    const dp = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
    for (let j = 1; j <= b.length; j += 1) dp[0][j] = j;
    for (let i = 1; i <= a.length; i += 1) {
      for (let j = 1; j <= b.length; j += 1) {
        const cost = a[i - 1] === b[j - 1] ? 0 : 1;
        dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
      }
    }
    return dp[a.length][b.length];
  }

  // Finds the chat whose name shares the most words with the sentence. Small typos are allowed.
  function findContact(text) {
    const words = text.toLowerCase().split(/[\s,.!?।]+/).filter((w) => w.length >= 3);
    let best = null;
    let bestScore = 0;
    CHATS.forEach((c, i) => {
      const nameWords = [c.name, ...c.aliases].join(' ').toLowerCase().replace(/[()]/g, ' ').split(/\s+/).filter((w) => w.length >= 3);
      const score = words.filter((w) => nameWords.some((n) => n === w || (w.length >= 4 && levenshtein(w, n) <= 1))).length;
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    });
    return best;
  }

  // Words that point back at the conversation: "isko" (this person), "wahi" (the same thing).
  const PRONOUN = /\b(isko|usko|ise|use|isse|usse|is ko|us ko|usi ko|wahi|wohi|vahi)\b|इसको|उसको|इसे|उसे|वही/i;

  // Reads one WhatsApp sentence: who, what to write, and voice or video. Missing parts come from
  // the shared context when the sentence points back to it, otherwise they stay empty.
  function parseWa(text) {
    // Hinglish and Devanagari cue words: text, message, likho, bolo, bhejo, and their Hindi forms.
    const cue = '(?:\\btext\\b|\\bmessage\\b|\\bmsg\\b|\\blikh(?:o|do|na)\\b|\\bbolo\\b|\\bkeh ?do\\b|\\bbhej(?:o|do|na)\\b|टेक्स्ट|मैसेज|संदेश|लिखो|लिख दो|लिखना|बोलो|भेजो|भेज दो|भेजना|कहो|कह दो)';
    const verb = '(?:kro|karo|kar do|karna|kar dijiye|bhejo|bhej do|do|करो|कर दो|करना|भेजो|भेज दो|कहो)?';
    const m = text.match(new RegExp(`${cue}\\s*${verb}\\s*(?:ki\\s+|ye\\s+|कि\\s+|ये\\s+)?(.*)$`, 'i'));
    let message = m ? m[m.length - 1].replace(/\s*(?:bhej ?do|bhejo|kar do|karo|kro|karna hai|hai|भेज दो|कर दो|करो|है)\s*$/i, '').trim() : '';
    if (message.length < 2) message = '';
    const named = findContact(text);
    const contact = named !== null ? named : (PRONOUN.test(text) ? state.ctx.contact : null);
    // Repeat words ("phir se", "dobara", "wahi") are not the message itself.
    message = message.replace(/^(?:phir se|dobara|wahi|vahi)\s*/i, '').replace(/\s*(?:phir se|dobara|bhejo)$/i, '').trim();
    if (!message && /wahi|wohi|vahi|phir se|dobara|वही|फिर से/i.test(text)) message = state.ctx.lastMessage || '';
    return { contact, kind: /video/i.test(text) ? 'video' : 'voice', message: message.slice(0, 200) };
  }

  // Asks only for what is still missing, then continues the same flow.
  function waFlow(intent, d0) {
    // "isko ye text karo" with a chat already open means that chat.
    const d = (d0.contact === null || d0.contact === undefined) && state.screen === 'wa_chat' && state.contact !== null
      ? { ...d0, contact: state.contact }
      : d0;
    if (d.contact === null || d.contact === undefined) {
      // 'kind' is the slot type here. The call type has its own key, so the two never overwrite each other.
      state.slot = { kind: 'contact', intent, message: d.message || '', callKind: d.kind };
      speak(L(['Kiski chat mein? Naam bolein, ya neeche se chuniye.', 'Whose chat? Please say the name, or choose below.']));
      showChoices(CHATS.map((ch) => ({ label: ch.name, onClick: () => handleText(ch.name) })));
      return;
    }
    openChat(d.contact);
    if (intent === 'wa_call') {
      askConfirm('wa_call', { contact: d.contact, kind: d.kind || 'voice' });
      return;
    }
    if (intent === 'wa_message' && d.message) {
      askConfirm('wa_message', { contact: d.contact, message: d.message });
      return;
    }
    state.slot = { kind: 'message', intent, contact: d.contact };
    speak(L([`${CHATS[d.contact].name} ki chat khul gayi. Kya text karna hai?`, `${CHATS[d.contact].name}'s chat is open. What should I write?`]));
  }

  // A new list is only created once it has a name: ask first, then open it.
  function startNewList() {
    state.listNameFor = 'create';
    speak(L(['List ka naam kya rakhein?', 'What should the list be called?']));
  }

  function createList(title) {
    const note = { id: newId(), title, items: [], updated: Date.now() };
    state.notes.push(note);
    saveNotes();
    openList(note.id);
    speak(L([`${title} list khul gayi hai. Isme kya add karna hai?`, `${title} is open. What should I add?`]));
  }

  // Opens WhatsApp on one person's chat, for Sahayak's own message and call flows.
  function openChat(contact) {
    state.contact = contact;
    state.ctx.contact = contact;
    state.screen = 'wa_chat';
    state.draft = '';
    render();
  }

  function openList(id) {
    state.openListId = id;
    state.ctx.listId = id;
    state.editIndex = null;
    state.screen = 'note_edit';
    render();
  }

  function closeList() {
    saveNotes();
    state.openListId = null;
    state.editIndex = null;
    state.screen = 'notes';
    render();
  }

  // ---------- guided WhatsApp status and Google steps ----------
  function buildSteps(task) {
    if (task.type === 'wa') {
      return [
        { screen: 'home', say: ['WhatsApp kholiye.', 'Open WhatsApp.'], target: 'app-wa', auto: true },
        { screen: 'wa_chats', say: ['Upar wale Status tab par tap kijiye.', 'Tap the Status tab at the top.'], target: 'wa-status-tab', auto: true },
        { screen: 'wa_status', say: ['Ab camera wale icon par tap kijiye.', 'Now tap the camera icon.'], target: 'wa-add', auto: true },
        { screen: 'gallery', say: ['Ab wo picture chuniye jo aap lagana chahte hain.', 'Now choose the picture you want to post.'], target: null, auto: false, pick: true },
        { screen: 'editor', say: ['Text ya edit chahiye? Nahi to Skip dabayein ya bolein.', 'Do you want to add text or edit? Otherwise tap Skip or say skip.'], target: 'editor-skip', auto: false, skippable: true },
        { screen: 'post', say: ['Agar aap ye story lagana chahte hain, to is button ko dabayein.', 'If you want to post this story, tap this button.'], target: 'post-btn', auto: false },
      ];
    }
    return [
      { screen: 'home', say: ['Google kholiye.', 'Open Google.'], target: 'app-google', auto: true },
      { screen: 'google', say: [`"${task.query}" likh diya hai. Search button dabayein.`, `I typed "${task.query}". Tap the search button.`], target: 'g-search', auto: false },
      { screen: 'google_results', say: ['Ye results hain.', 'Here are the results.'], target: null, auto: true },
    ];
  }

  function startGuide(task) {
    state.task = { type: task.type, query: task.query || '', photo: null, steps: buildSteps(task), step: 0 };
    state.toast = '';
    runStep();
  }

  function runStep() {
    const task = state.task;
    if (!task) return;
    const s = task.steps[task.step];
    if (!s) {
      finish();
      return;
    }
    const token = {};
    state.expect = s;
    state.token = token;
    state.screen = s.screen;
    clearHighlight();
    render();
    speak(L(s.say));
    if (state.mode === 'do' && s.auto) {
      setTimeout(() => {
        if (state.token === token) advance();
      }, 1200);
      return;
    }
    if (s.target) highlight(s.target);
  }

  function advance() {
    if (!state.task) return;
    state.token = null;
    state.task.step += 1;
    runStep();
  }

  function cancelTask() {
    if (!state.task) return L(['Abhi koi kaam chal nahi raha.', 'No task is running right now.']);
    state.task = null;
    state.expect = null;
    state.token = null;
    clearHighlight();
    state.screen = 'home';
    render();
    return L(['Theek hai, ye kaam band kar diya.', 'Okay, I have stopped this task.']);
  }

  function finish() {
    const type = state.task.type;
    state.task = null;
    state.expect = null;
    state.token = null;
    state.screen = 'home';
    clearHighlight();
    state.toast = type === 'wa'
      ? L(['Story lag gayi hai (demo).', 'Story posted (demo).'])
      : L(['Search ho gaya (demo).', 'Search done (demo).']);
    render();
    speak(L(['Ho gaya! Kya aap kuch aur karna chahte hain?', 'Done! Do you want to do anything else?']));
  }

  function guidedTap(id) {
    const s = state.expect;
    if (!s) return;
    if (id === 'go-home') {
      speak(cancelTask());
      return;
    }
    if (s.pick && id.startsWith('photo-')) {
      state.task.photo = id;
      advance();
      return;
    }
    if (s.target === id) advance();
  }

  // ---------- taps on the phone (silent: the user is doing it) ----------
  // Going back: where each screen's arrow leads.
  const BACK = { note_edit: 'go-notes', wa_chat: 'go-wa', wa_calls: 'go-wa', wa_call: 'go-chat' };

  function onTap(id) {
    if (state.task) {
      guidedTap(id);
      return;
    }
    if (id.startsWith('back-')) {
      const to = id.slice(5);
      if (to === 'notes') state.screen = 'notes';
      else if (to === 'wa') state.screen = 'wa_chats';
      else if (to === 'chat') state.screen = 'wa_chat';
      else state.screen = 'home';
      if (to === 'notes') state.openListId = null;
      render();
      return;
    }
    if (state.screen === 'note_edit') {
      listTap(id);
      return;
    }
    freeTap(id);
  }

  function listTap(id) {
    const note = findList(state.openListId);
    if (!note) return;
    if (id === 'notes-save') {
      closeList();
      return;
    }
    if (id.startsWith('edit-')) {
      state.editIndex = Number(id.slice(5));
      speak(L([`Item ${state.editIndex + 1} ki jagah naya text bolein ya type kijiye.`, `Say or type the new text for item ${state.editIndex + 1}.`]));
      return;
    }
    if (id.startsWith('del-')) {
      note.items.splice(Number(id.slice(4)), 1);
      touch(note);
      render();
    }
  }

  function freeTap(id) {
    if (id === 'go-home') state.screen = 'home';
    else if (id === 'app-wa') state.screen = 'wa_chats';
    else if (id === 'wa-status-tab') state.screen = 'wa_status';
    else if (id === 'wa-calls-tab') state.screen = 'wa_calls';
    else if (id === 'wa-chats-tab') state.screen = 'wa_chats';
    else if (id === 'app-google') state.screen = 'google';
    else if (id === 'app-notes') {
      state.screen = 'notes';
      state.openListId = null;
    } else if (id === 'notes-new') {
      startNewList();
      return;
    } else if (id.startsWith('note-')) {
      openList(id.slice(5));
      return;
    } else if (id.startsWith('chat-') && !id.startsWith('chat-call')) {
      state.contact = Number(id.slice(5));
      state.screen = 'wa_chat';
    } else if (id.startsWith('call-')) {
      state.call = { contact: Number(id.slice(5)), kind: 'voice' };
      state.screen = 'wa_call';
    } else if (id === 'chat-call-voice' || id === 'chat-call-video') {
      state.call = { contact: state.contact, kind: id.endsWith('video') ? 'video' : 'voice' };
      state.screen = 'wa_call';
    } else if (id === 'call-end') {
      state.screen = 'wa_chat';
    } else if (id === 'chat-send') {
      // Sending a message by tap is a final action: the user taps the button, nothing is spoken.
      const text = state.draft.trim();
      if (text && state.contact !== null) {
        state.sent[state.contact].push(text);
        state.draft = '';
      }
    } else {
      return;
    }
    render();
  }

  // ---------- highlighting ----------
  function highlight(id) {
    const el = screenEl.querySelector(`[data-id="${id}"]`);
    if (el) el.classList.add('spot');
  }

  function clearHighlight() {
    screenEl.querySelectorAll('.spot').forEach((n) => n.classList.remove('spot'));
  }

  // ---------- rendering the simulated phone ----------
  const ICON_UI = (id, emoji, label, color) => ICON(id, emoji, label, color);

  function render() {
    const task = state.task || { query: '', photo: null };
    const photoIdx = task.photo ? Number(task.photo.split('-')[1]) - 1 : 0;
    const photoColor = TILE_COLORS[photoIdx] || TILE_COLORS[0];

    const chatRows = CHATS.map((c, i) => {
      const last = state.sent[i].length ? state.sent[i][state.sent[i].length - 1] : c.msgs[0];
      return `<div class="row" data-id="chat-${i}"><b>${esc(c.name)}</b><br><small>${esc(last)}</small></div>`;
    }).join('');

    const screens = {
      home: () => `
        <div class="home">
          <div class="time">10:24</div>
          <div class="grid">
            ${ICON_UI('app-wa', '💬', 'WhatsApp', '#25d366')}
            ${ICON_UI('app-notes', '📝', 'Notes', '#f5b400')}
            ${ICON_UI('app-google', '🔍', 'Google', '#4285f4')}
          </div>
        </div>`,
      wa_chats: () => `
        <div class="app">
          <div class="bar green"><span class="back" data-id="back-home">‹</span>WhatsApp</div>
          <div class="tabs"><span class="tab" data-id="wa-chats-tab">Chats</span>${BTN('wa-status-tab', 'Status', 'tab')}<span class="tab" data-id="wa-calls-tab">Calls</span></div>
          ${chatRows}
        </div>`,
      wa_calls: () => `
        <div class="app">
          <div class="bar green"><span class="back" data-id="back-wa">‹</span>Calls</div>
          ${CHATS.map((c, i) => `<div class="row" data-id="call-${i}"><b>${esc(c.name)}</b><br><small>📞 ${L(['Call karein', 'Call'])}</small></div>`).join('')}
        </div>`,
      wa_chat: () => {
        const c = CHATS[state.contact] || CHATS[0];
        const bubbles = [...c.msgs.map((m) => ({ m, mine: false })), ...(state.sent[state.contact] || []).map((m) => ({ m, mine: true }))];
        return `
        <div class="app">
          <div class="bar green"><span class="back" data-id="back-wa">‹</span>${esc(c.name)}</div>
          <div class="body">
            ${bubbles.map((b) => `<div class="bubble ${b.mine ? 'mine' : ''}">${esc(b.m)}</div>`).join('')}
          </div>
          <div style="display:flex;gap:6px;padding:6px;">
            ${BTN('chat-call-voice', '📞', 'btn ghost')}
            ${BTN('chat-call-video', '🎥', 'btn ghost')}
            <div class="btn ghost" style="flex:1;text-align:left;min-height:28px;">${state.draft ? esc(state.draft) : '<small>' + L(['Message yahan dikhega', 'The message will show here']) + '</small>'}</div>
          </div>
        </div>`;
      },
      wa_call: () => {
        const call = state.call || { contact: 0, kind: 'voice' };
        return `
        <div class="app">
          <div class="bar green"><span class="back" data-id="back-chat">‹</span>${esc(CHATS[call.contact].name)}</div>
          <div class="body" style="text-align:center;padding-top:40px;">
            <div style="font-size:40px;">${call.kind === 'video' ? '🎥' : '📞'}</div>
            <p>${call.kind === 'video' ? L(['Video call', 'Video call']) : L(['Voice call', 'Voice call'])}</p>
            ${BTN('call-end', L(['Call band karein', 'End call']), 'btn wide')}
          </div>
        </div>`;
      },
      wa_status: () => `
        <div class="app">
          <div class="bar green"><span class="back" data-id="back-wa">‹</span>Status</div>
          <div class="row" style="display:flex;align-items:center;gap:12px;">
            <div>${L(['Meri status', 'My status'])}<br><small>${L(['Status add karein', 'Add a status'])}</small></div>
            <div style="margin-left:auto">${BTN('wa-add', '📷')}</div>
          </div>
          <div class="row"><small>${L(['Haal ke updates', 'Recent updates'])}</small></div>
        </div>`,
      gallery: () => `
        <div class="app">
          <div class="bar">${L(['Gallery', 'Gallery'])}</div>
          <div class="body">
            <div class="tile-grid">
              ${[1, 2, 3, 4, 5, 6].map((n) => `<div class="tile" data-id="photo-${n}" style="background:${TILE_COLORS[n - 1]}">Photo ${n}</div>`).join('')}
            </div>
          </div>
        </div>`,
      editor: () => `
        <div class="app">
          <div class="bar green">Status</div>
          <div class="body">
            <div class="preview" style="background:${photoColor}"></div>
            <div style="display:flex;gap:8px;">
              ${BTN('editor-text', 'Text', 'btn ghost')}
              ${BTN('editor-edit', 'Edit', 'btn ghost')}
              ${BTN('editor-skip', 'Skip')}
            </div>
          </div>
        </div>`,
      post: () => `
        <div class="app">
          <div class="bar green">${L(['Naya status', 'New status'])}</div>
          <div class="body">
            <div class="preview" style="background:${photoColor}"></div>
            ${BTN('post-btn', L(['Status lagayein', 'Post status']), 'btn wide')}
          </div>
        </div>`,
      google: () => `
        <div class="app">
          <div class="bar blue"><span class="back" data-id="back-home">‹</span>Google</div>
          <div class="body">
            <div class="g">${esc(task.query)}</div>
            ${BTN('g-search', L(['Khojiye', 'Search']), 'btn')}
          </div>
        </div>`,
      google_results: () => `
        <div class="app">
          <div class="bar blue"><span class="back" data-id="back-home">‹</span>Google</div>
          <div class="body results">
            <small>${L(['Demo natije', 'Demo results'])} "${esc(task.query)}"</small>
            <div>${L(['Natija 1', 'Result 1'])}</div><div>${L(['Natija 2', 'Result 2'])}</div><div>${L(['Natija 3', 'Result 3'])}</div>
          </div>
        </div>`,
      notes: () => `
        <div class="app">
          <div class="bar yellow"><span class="back" data-id="back-home">‹</span>Notes</div>
          <div class="body">
            ${state.notes.length
              ? state.notes.map((n) => `<div class="row" data-id="note-${n.id}"><b>${esc(n.title)}</b><br><small>${n.items.length} ${L(['items', 'items'])}</small></div>`).join('')
              : `<small>${L(['Abhi koi list nahi.', 'No lists yet.'])}</small>`}
          </div>
          <div class="fab" data-id="notes-new">+</div>
        </div>`,
      note_edit: () => {
        const note = findList(state.openListId) || { title: '', items: [] };
        const items = note.items.length
          ? note.items.map((it, i) => `
              <div class="item">
                <span>${i + 1}. ${esc(it)}</span>
                <span class="mini" data-id="edit-${i}">✏️</span>
                <span class="mini" data-id="del-${i}">🗑</span>
              </div>`).join('')
          : `<small>${L(['Abhi koi item nahi.', 'No items yet.'])}</small>`;
        return `
          <div class="app">
            <div class="bar yellow"><span class="back" data-id="back-notes">‹</span>${esc(note.title)}</div>
            <div class="body">
              ${items}
              ${BTN('notes-save', L(['Save karein', 'Save']), 'btn wide')}
            </div>
          </div>`;
      },
    };

    const draw = screens[state.screen] || screens.home;
    const toast = state.toast && state.screen === 'home' ? `<div class="toast">${esc(state.toast)}</div>` : '';
    screenEl.innerHTML = draw() + toast;
  }

  // ---------- wiring ----------
  screenEl.addEventListener('click', (e) => {
    const el = e.target.closest('[data-id]');
    if (el) onTap(el.dataset.id);
  });

  screenEl.addEventListener('input', (e) => {
    if (e.target.id === 'chat-draft') state.draft = e.target.value;
  });

  $('lang').addEventListener('change', (e) => {
    state.lang = e.target.value;
    applyLang();
    speak(L(['Bhasha Hindi ho gayi hai.', 'Language is now English.']));
  });
  $('mode').addEventListener('change', (e) => setMode(e.target.value));
  $('typeForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = $('typed');
    const value = input.value;
    input.value = '';
    handleText(value);
  });
  $('mic').addEventListener('click', listen);

  // ---------- conversation threads: continue the last one, or start a new one ----------
  // Silently opens a thread, used when the user types or speaks before choosing.
  function openThread() {
    state.thread = { id: newId(), turns: [], ctx: null, updated: Date.now() };
    state.ctx = { contact: null, listId: null, lastMessage: '', lastCall: null };
    state.thread.ctx = state.ctx;
    threads.push(state.thread);
    saveThreads();
  }

  function newThread() {
    openThread();
    speak(L(['Nayi baat shuru hai. Bataiye, kya karna hai?', 'New conversation started. What would you like to do?']));
  }

  function continueThread(th) {
    state.thread = th;
    state.ctx = th.ctx || { contact: null, listId: null, lastMessage: '', lastCall: null };
    th.turns.slice(-8).forEach((t) => addMsg(t.role === 'user' ? 'user' : 'bot', t.text));
    speak(L(['Pichli baat jaari hai. Aage kya karein?', 'Continuing the last conversation. What next?']));
  }

  function startChoice() {
    const last = threads.filter((th) => th.turns.length > 0).pop();
    if (!last) {
      openThread();
      speak(L([
        'Namaste! Main Sahayak hoon. Mic dabakar bolein, jaise: "ek nayi list banao" ya "meri photo WhatsApp status par lagao."',
        'Hello! I am Sahayak. Press the mic and say, for example: "make a new list" or "post my photo on WhatsApp Status."',
      ]));
      return;
    }
    speak(L(['Namaste! Pichli baat jaari rakhein, ya nayi baat shuru karein?', 'Hello! Continue the last conversation, or start a new one?']));
    showChoices([
      { label: L(['Pichli baat jaari rakhein', 'Continue last conversation']), onClick: () => continueThread(last) },
      { label: L(['Nayi baat shuru karein', 'Start a new conversation']), onClick: () => newThread() },
    ]);
  }

  applyLang();
  startChoice();
  loadUnderstanding();
})();
