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

  const useE5 = new URLSearchParams(window.location.search).get('model') === 'e5';
  const embeddingModel = useE5
    ? { id: 'Xenova/multilingual-e5-small', prefix: 'query: ', threshold: 0.8, margin: 0.02 }
    : { id: 'Xenova/paraphrase-multilingual-MiniLM-L12-v2', prefix: '', threshold: 0.5, margin: 0 };
  const LIB_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';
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
    listCorrection: null,
    listSelection: null,
    afterListCreation: null,
    listNameFor: null,      // 'create' or 'rename': the next utterance is a list name
    slot: null,             // The contact or message still needed for a WhatsApp action
    contact: null,          // WhatsApp chat currently open
    call: null,             // { contact, kind } while a call screen is open
    sent: CHATS.map(() => []),
    draft: '',
    query: '',
    photo: null,
    caption: '',
    postedStatus: null,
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
  state.sent = store.get('sahayak-messages', state.sent);
  state.postedStatus = store.get('sahayak-status', null);
  state.notes = store.get('sahayak-notes', []);

  const saveNotes = () => store.set('sahayak-notes', state.notes);
  const findList = (id) => state.notes.find((n) => n.id === id) || null;
  const touch = (note) => { note.updated = Date.now(); saveNotes(); };

  function matchList(title) {
    const q = (title || '').toLowerCase().trim();
    if (!q) return findList(state.openListId) || findList(state.ctx.listId);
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
      } else if (s === score) {
        best = null;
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
    placeholder: ['Yahan likhiye', 'Type here'],
    speak: ['Boliye', 'Speak'],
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
    if (isListDeletion(t)) return 'notes_delete';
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
      const extractor = await pipeline('feature-extraction', embeddingModel.id, { dtype: 'q8' });
      const embed = async (text) => {
        const out = await extractor(embeddingModel.prefix + text, { pooling: 'mean', normalize: true });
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
        const scores = new Map();
        for (const sample of state.samples) {
          const similarity = dot(vec, sample.vec);
          scores.set(sample.intent, Math.max(similarity, scores.get(sample.intent) ?? -1));
        }
        const [best, runnerUp] = [...scores].sort((a, b) => b[1] - a[1]);
        if (best[1] >= embeddingModel.threshold && best[1] - runnerUp[1] >= embeddingModel.margin) {
          return best[0];
        }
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

  function namedListCreation(text) {
    const command = text.trim().replace(/[.!?।]+$/, '');
    const match =
      command.match(/(?:\b(?:list|checklist)\s+(?:banao|bana do|banaiye|bana dijiye)\b|(?:लिस्ट|सूची)\s+(?:बनाओ|बना दो|बनाइए))\s+(.+?)\s+(?:naam se|naam ki|नाम से|नाम की)$/iu) ||
      command.match(/^(.+?)\s+(?:naam se|naam ki|नाम से|नाम की)\s+(?:(?:nayi|नई|ek|एक)\s+)*(?:list|checklist|लिस्ट|सूची)\s+(?:banao|bana do|banaiye|बनाओ|बना दो|बनाइए)$/iu) ||
      command.match(/\b(?:make|create|start)\s+.*?\b(?:list|checklist)\s+(?:called|named)\s+(.+)$/iu);
    return match?.[1].trim() || '';
  }

  // "naam Birthday rakho" -> Birthday ; "Shopping naam ki list" -> Shopping
  function extractName(raw) {
    const title = raw.match(/(?:\b(?:name|title)\s+to|\bretitle\b.*?\bas|\bcall (?:this|that) (?:notes )?list|\bnaam badal kar|नाम(?: बदलकर)?)[ ]+(.+?)(?:\s+(?:kar dijiye|rakh do|rakhie|रखिए|करो))?[.!?।]?$/iu)?.[1];
    if (title) return title.trim();
    let m = raw.match(/(?:naam|name)\s+(?:ka\s+|ki\s+|ke\s+)?(.+)$/i);
    if (m) {
      const cut = m[1].split(/\s+(?:rakh|rakho|rakhdo|rakh do|hai|karo|kar do|kar dijiye|do|banao|ki list|list)\b/i)[0];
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
    `<button type="button" class="icon" data-id="${id}"><span style="background:${color}">${emoji}</span>${label}</button>`;
  const BTN = (id, label, cls = 'btn', aria = '') => `<button type="button" class="${cls}" data-id="${id}" ${aria ? `aria-label="${aria}"` : ''}>${label}</button>`;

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

  let micActive = false;

  function listen() {
    if (micActive) return;
    micActive = true;
    const start = () => {
      if (!SR) {
        micActive = false;
        speak(L(['Is browser mein mic nahi chal raha. Neeche type kijiye.', 'The mic does not work in this browser. Please type below.']));
        return;
      }
      const rec = new SR();
      rec.lang = langCode();
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      const listening = L(['Sun raha hoon...', 'Listening...']);
      statusEl.textContent = listening;
      rec.onresult = (e) => {
        statusEl.textContent = '';
        handleText(e.results[0][0].transcript);
      };
      rec.onend = () => {
        micActive = false;
        if (statusEl.textContent === listening) statusEl.textContent = '';
      };
      rec.onerror = (e) => {
        statusEl.textContent = '';
        if (e.error === 'aborted') {
          statusEl.textContent = L(['Dobara mic dabaiye.', 'Tap the mic to try again.']);
          return;
        }
        addMsg('sys', `Mic error: ${e.error}`);
        if (e.error === 'no-speech') {
          speak(L(['Main sun raha hoon. Bolna shuru kijiye.', 'I am listening. Please start speaking.']));
        } else if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
          speak(L(['Mic ki permission allow kijiye (address bar ke lock icon se).', 'Please allow the mic (lock icon in the address bar).']));
        } else {
          speak(L(['Mic mein dikkat hui. Neeche type kijiye.', 'There was a mic problem. Please type below.']));
        }
      };
      try { rec.start(); } catch (err) { micActive = false; statusEl.textContent = ''; }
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
    if (!state.task && state.slot?.kind !== 'message' && isStatusRequest(text)) {
      state.pending = null;
      state.slot = null;
      state.listSelection = null;
      state.listNameFor = null;
      state.afterListCreation = null;
      route('wa_status', text);
      return;
    }
    if (state.pending) {
      answerPending(t);
      return;
    }
    if (state.listSelection) {
      const { action, onNew } = state.listSelection;
      if (/^(?:cancel|no|nahi|band karo|रद्द|नहीं)[.!?।]?$/iu.test(text)) {
        state.listSelection = null;
        speak(L(['Theek hai.', 'Okay, cancelled.']));
      } else if (/^(?:new(?: list)?|nayi list|नई लिस्ट|नई सूची)[.!?।]?$/iu.test(text)) {
        state.listSelection = null;
        startNewList(onNew);
      } else if (namedListCreation(text) || isNotesOpenRequest(text) || isListDeletion(text)) {
        state.listSelection = null;
        const intent = namedListCreation(text) ? 'notes_create' : (isListDeletion(text) ? 'notes_delete' : 'notes_open');
        route(intent, text);
      } else {
        const note = matchList(text.replace(/[.!?।]+$/, '').trim());
        if (note) selectList(note, action);
        else chooseList(action, onNew, text);
      }
      return;
    }
    if (state.listNameFor && /^(?:cancel|band karo|रद्द)[.!।]?$/i.test(text)) {
      state.listNameFor = null;
      state.afterListCreation = null;
      speak(L(['Theek hai.', 'Okay, cancelled.']));
      return;
    }
    if (state.listNameFor) {
      const mode = state.listNameFor;
      state.listNameFor = null;
      const parts = text.match(/^(.*?)\s+(?:(?:me|mai|mein|में)\s+(.+?)\s+(?:add\s+(?:karo|kro|kar do)|jodo|जोड़ो)|(?:and\s+)?add\s+(.+))$/iu);
      const name = ((mode === 'create' && namedListCreation(text)) || parts?.[1] || text).trim().slice(0, 40);
      if (mode === 'create') createList(name);
      else renameOpenList(name);
      if (parts) speak(perform('add_items', { items: splitItems(parts[2] || parts[3]) }));
      return;
    }
    if (state.slot) {
      const s = state.slot;
      if (/^(?:band karo|cancel|रद्द)[.!?।]?$/iu.test(t) || (s.kind === 'contact' && /^(?:nahi|nahin|nhi|no|नहीं|नही)[.!।]?$/iu.test(t))) {
        state.slot = null;
        speak(L(['Theek hai, ruk gaya.', 'Okay, I have stopped.']));
        return;
      }
      if (s.kind === 'contact' && isNotesOpenRequest(text)) {
        state.slot = null;
        route('notes_open', text);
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
        prepareMessage(s.contact, message);
        return;
      }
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

    if (state.listCorrection) {
      const correction = state.listCorrection;
      if (/^(?:cancel|band karo|रद्द)[.!।]?$/iu.test(t)) {
        state.listCorrection = null;
        speak(L(['Theek hai.', 'Okay, cancelled.']));
        return;
      }
      const number = t.match(/^(?:(?:item\s+)?(?:number\s+)?|(?:आइटम\s+)?(?:नंबर\s+)?)([0-9०-९]+)[.!।]?$/u)?.[1];
      if (number) {
        const index = Number(number.replace(/[०-९]/g, (digit) => String('०१२३४५६७८९'.indexOf(digit)))) - 1;
        const { note, items, matches, next } = correction;
        if (state.openListId !== note.id || note.items.length !== items.length || note.items.some((item, i) => item !== items[i])) {
          state.listCorrection = null;
          speak(L(['List badal gayi hai. Dobara boliye.', 'The list has changed. Please repeat the correction.']));
        } else if (matches.includes(index)) {
          state.listCorrection = null;
          applyListCorrection(note, index, next);
        } else {
          promptListCorrection();
        }
        return;
      }
      state.listCorrection = null;
    }

    if (handleListCorrection(text)) return;

    const explicitIntent = contextualIntent(text);
    if (explicitIntent === 'notes_add') {
      const namedAddition = text.match(/^(?:please\s+)?add\s+(.+?)\s+to\s+(?:the\s+)?(.+?)\s+(?:list|checklist)[.!?।]?$/iu);
      const title = namedAddition?.[2] || '';
      const content = namedAddition?.[1] || text.replace(/^(?:(?:please\s+)?add|जोड़ो|इसमें|इसमे|isme|usme)\s+/iu, '')
        .replace(/\s+(?:add\s+(?:karo|kro|kar do)|जोड़ो|to (?:this|the|that) list)[.!।]?$/iu, '');
      const items = splitItems(content);
      if (items.length) {
        withList(title, () => speak(perform('add_items', { items })), { useRecent: true, onNew: () => speak(perform('add_items', { items })) });
      }
      return;
    }
    if (explicitIntent) {
      route(explicitIntent, text);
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

  function namedListDeletion(text) {
    const command = text.trim().replace(/[.!?।]+$/, '');
    const match = command.match(/^(.+?)\s+(?:list|checklist|लिस्ट|सूची)(?:\s+(?:ko|को))?\s+(?:delete(?:\s+(?:kar\s*do|karo|kro))?|hata\s*do|hatao|हटा दो|डिलीट करो)$/iu)
      || command.match(/^(?:delete|remove)\s+(?:the\s+)?(.+?)\s+(?:list|checklist)$/iu);
    const title = match?.[1].trim();
    return title && !/^(?:this|the|whole|entire|yeh?|is|poori|puri|इस|यह|ये|पूरी)$/iu.test(title) ? title : null;
  }

  function isListDeletion(text) {
    const command = text.trim().replace(/[.!?।]+$/, '');
    return namedListDeletion(text) !== null || /^(?:please )?(?:(?:delete|remove) (?:this |the |entire |whole )*(?:list|checklist)|(?:yeh? |is |poori |puri )*(?:list|checklist)(?: ko)? (?:delete|hata)(?: karni hai| kar do| kardo| karo| kro| do)?|(?:ये |यह |इस |पूरी )*(?:लिस्ट|सूची)(?: को)? (?:हटा दो|हटाओ|डिलीट करो|डिलीट कर दो))(?: please)?$/iu.test(command);
  }

  function handleListCorrection(text) {
    const note = state.screen === 'note_edit' && findList(state.openListId);
    if (!note || isListDeletion(text)) return false;

    const command = text.trim().replace(/[.!?।]+$/, '');
    const replacement =
      command.match(/^replace\s+(.+?)\s+with\s+(.+)$/iu) ||
      command.match(/^(?:remove|delete)\s+(.+?)\s*[,;]?\s+(?:and\s+)?add\s+(.+?)(?:\s+instead)?$/iu) ||
      command.match(/^(.+?)\s+(?:hata\s+do|hatao|हटा दो|हटाओ)[,;]?\s+(?:(?:aur|and|फिर|और)\s+)?(?:uski jagah|uske badle|उसकी जगह|उसके बदले)\s+(.+?)(?:\s+(?:add\s+(?:karo|kro|(?:kar|kr) do)|daal do|jodo|जोड़ो|डाल दो))?$/iu) ||
      command.match(/^(.+?)\s+(?:hata\s+do|hatao|हटा दो|हटाओ)[,;]?\s+(?:aur|and|phir|फिर|और)\s+(.+?)\s+(?:add(?:\s+(?:karo|kro|(?:kar|kr) do))?|daal do|jodo|जोड़ो|डाल दो)$/iu);
    const removal = command.match(/^(?:remove|delete)\s+(.+)$/iu) ||
      command.match(/^(.+?)\s+(?:hata do|hatao|delete karo|हटा दो|हटाओ|डिलीट करो)$/iu);

    if (!replacement && !removal) {
      if (/\s(?:hata do|hatao|हटा दो|हटाओ)[,;]?\s+.+/iu.test(command)) {
        speak(L(['Kaunsa item hatana hai aur uski jagah kya add karna hai?', 'Which item should I remove, and what should I add in its place?']));
        return true;
      }
      return false;
    }
    const target = (replacement || removal)[1].trim().replace(/\s+(?:ko|को)$/iu, '');
    const normalize = (value) => value.normalize('NFKC').trim().toLowerCase().replace(/\s+/g, ' ');
    const numbered = target.match(/^(?:item(?: number)?|आइटम(?: नंबर)?)\s+(\d+)$/iu);
    const matches = numbered
      ? note.items.map((_, index) => index).filter((index) => index + 1 === Number(numbered[1]))
      : note.items.map((item, index) => normalize(item) === normalize(target) ? index : -1).filter((index) => index >= 0);

    const next = replacement ? replacement[2].trim().slice(0, 60) : null;
    if (!matches.length) {
      speak(L([`“${target}” is list mein nahi mila.`, `I couldn't find “${target}” in this list.`]));
      return true;
    }
    if (matches.length > 1) {
      state.listCorrection = { note, items: [...note.items], matches, next };
      promptListCorrection();
      return true;
    }
    applyListCorrection(note, matches[0], next);
    return true;
  }

  function promptListCorrection() {
    const { matches, items } = state.listCorrection;
    const numbers = matches.map((index) => index + 1).join(', ');
    speak(L([`Kaunsa item? Number boliye: ${numbers}.`, `Which item? Say its number: ${numbers}.`]));
    showChoices(matches.map((index) => ({
      label: `${index + 1}. ${items[index]}`,
      onClick: () => handleText(String(index + 1)),
    })));
  }

  function applyListCorrection(note, index, next) {
    const previous = note.items[index];
    if (next !== null) {
      note.items[index] = next;
      speak(L([`${previous} ki jagah ${next} add kar diya.`, `Replaced ${previous} with ${next}.`]));
    } else {
      note.items.splice(index, 1);
      speak(L([`${previous} hata diya.`, `Removed ${previous}.`]));
    }
    touch(note);
    render();
  }

  const LIST_WORD = /\b(?:list|checklist|notes)\b|(?:लिस्ट|सूची|नोट्स)/iu;
  const SEARCH_COMMAND = /\b(?:search|look\s+(?:up|for|online)|find|google|(?:pata|check) karo|(?:dhoon[dh]*|dhund[oh]*|khojo)|nikaal(?:na|\s+do)|dekhna hai)\b|(?:सर्च|गूगल|खोज|ढूँढ|ढूंढ|पता (?:करो|बताओ)|ऑनलाइन)/iu;

  function isNotesOpenRequest(text) {
    return LIST_WORD.test(text)
      && /\b(?:open|reopen|kholo|kholna|khol|kholiye|dikha(?:o|\s+do)|show|(?:bring|take me) back)\b|(?:खोलो|खोलना|खोलिए|खोल दीजिए|दिखाओ)/iu.test(text);
  }

  function requestedListTitle(text) {
    if (!isNotesOpenRequest(text)) return cleanText(text);
    return cleanText(text.replace(/\b(?:reopen|checklist|that|previous|last|saved|pichh?li|purani|w[ae]pis|waapas|wahi|wohi|kholna|kholiye|dikhao|dikha|show|bring|take me|phir se|dijiye|karo|kro|again|back|i was using)\b|पिछली|वापस|वही|खोल दीजिए|खोलो|खोलना|खोलिए|दिखाओ|सूची|नोट्स|मेरी|की/giu, ' '));
  }

  function searchQuery(text) {
    return text.trim()
      .replace(/^(?:google\s+(?:par|pe|se)|गूगल पर)\s+/iu, '')
      .replace(/^(?:(?:can|could|would) you\s+|please\s+)?(?:(?:use\s+)?google\s+(?:to\s+)?(?:find\s+)?|(?:search(?:\s+for)?|look\s+(?:up|for|online\s+for)|find(?:\s+out)?)\s+)/iu, '')
      .replace(/\s+(?:on google|google (?:par|pe|se)|गूगल पर)(?=\s|[.!?।]|$)/giu, '')
      .replace(/\s+(?:(?:search|check|pata)\s+(?:kar do|karo|karna hai)|dhoon(?:dho|do|d)|khojo|nikaal do|सर्च करो|खोज(?:ो|िए)|ढूँढो|ढूंढो|पता करो)$/iu, '')
      .trim();
  }

  const SEND_SUFFIX = /(?:\s|^)(?:bhej(?:na hai|o| do| dijiye)|भेज(?:ना है|ना|ो| दो| दीजिए))[.!?।]?$/iu;

  function isStatusRequest(text) {
    const status = /(?:\bstatus\b|स्टेटस|स्टेटस्स)/iu.test(text);
    const post = /\b(?:photo|pic(?:ture)?|selfie|image|tasveer|post|upload|share|laga(?:na|ne|o| do| dijiye|ni)|daal(?:na|o| do)?|chadha)\b|फोटो|तस्वीर|लगाना|लगानी|लगाओ|लगाइए|डाल|पोस्ट/iu.test(text);
    return (status && post) || /(?:\bwhats\s*app\b|व्हाट्सऐप|व्हाट्सएप).*\bstory\b/iu.test(text);
  }

  // Route explicit commands before similarity matching or treating a reply as a list item.
  function contextualIntent(text) {
    if (/^(?:(?:can|could|would) you\s+|please\s+)?(?:search|look\s+(?:up|for|online)|find)\b/iu.test(text)) return 'search';
    if (isListDeletion(text)) return 'notes_delete';
    if (/^(?:cancel|ruk jao|band karo|रुक जाओ|रद्द)[.!?।]?$/iu.test(text)) return 'cancel';
    if (isStatusRequest(text)) return 'wa_status';
    if (SEND_SUFFIX.test(text) && /\s(?:ko|को)\s+/iu.test(text)) return 'wa_message';
    if (/^(?:text|message|send)\s+|\b(?:text|message)\s+(?:karo|kro|karna|bhejo)|\b(?:bhejo|bhej do|likh do|send)\b|टेक्स्ट|मैसेज|मेसेज|भेजो|लिखो/iu.test(text)
        || /\bse bolna\b/iu.test(text) && findContact(text.split(/\bse bolna\b/iu)[0]) !== null) return 'wa_message';
    if (namedListCreation(text)) return 'notes_create';
    if (LIST_WORD.test(text)) {
      if (/\b(?:rename|retitle|naam|change\b.*\bname|call (?:this|that))\b|नाम/iu.test(text)) return 'notes_rename';
      if (/\b(?:create|new|fresh|make|set up|start|banao|bana|banani|taiyar)\b|बनानी|बनाओ|बनाइए|नई|तैयार/iu.test(text)) return 'notes_create';
      if (/\b(?:save|keep|rakh lo)\b|सेव|सहेज/iu.test(text)) return 'notes_save';
      if (isNotesOpenRequest(text)) return 'notes_open';
    }
    if (/\b(?:video|voice|audio)\s+(?:pe\s+)?(?:call|ring)\b|\b(?:call|ring)\s+(?:karo|kro|karna|lagao|\w+)\b|कॉल|फोन लगाओ/iu.test(text)) return 'wa_call';
    if (/whats\s*app|व्हाट्स|वाट्स/iu.test(text) && /\b(?:open|launch|bring up|take me|chalu|kholo|khol|dikhao|dikha)\b|खोल|दिखा/iu.test(text)) return 'wa_open';
    if (SEARCH_COMMAND.test(text)
        || /\b(?:mausam|timing|rate|result|route|address|office|office kahan hai)\b.*\b(?:batao|kahan hai|dekhna hai|nikaalna hai)\b|(?:कब है|का पता बताओ|कीमत पता करो)/iu.test(text)) return 'search';
    if (/^(?:save(?:\s+karo)?|ho gaya|सेव करो|हो गया)[.!?।]?$/iu.test(text)) return 'notes_save';
    if (state.screen === 'note_edit' && state.openListId) {
      const noteCommand = keywordIntent(text.toLowerCase());
      if (['notes_delete', 'notes_save', 'notes_rename', 'notes_open', 'search', 'wa_open', 'wa_status'].includes(noteCommand)) return noteCommand;
      if (!/\b(?:call|whatsapp|search|open|cancel)\b|व्हाट्स|सर्च|रद्द/iu.test(text)) return 'notes_add';
    }
    if (/^(?:add\b|इसमें\s)|\b(?:isme|usme)\b.*\badd\b/iu.test(text)) return 'notes_add';
    return null;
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
        const query = searchQuery(text.replace(/[.!?।]+$/, '').trim());
        if (!query) {
          speak(L(['Kya search karna hai? Bolein.', 'What should I search for? Please say it.']));
          return;
        }
        askConfirm('search', { query });
        return;
      }
      case 'notes_create': {
        const name = namedListCreation(text) || extractName(text);
        if (name) createList(name);
        else startNewList();
        return;
      }
      case 'wa_open':
        waFlow('wa_open', parseWa(text));
        return;
      case 'notes_rename': {
        const name = extractName(text);
        withList('', () => {
          if (name) renameOpenList(name);
          else {
            state.listNameFor = 'rename';
            speak(L(['Naya naam kya rakhein?', 'What should the new name be?']));
          }
        }, { useRecent: true });
        return;
      }
      case 'notes_delete':
        if (!isListDeletion(text)) {
          chooseList((note) => speak(L([`${note.title} khul gayi hai.`, `${note.title} is open.`])));
          return;
        }
        withList(namedListDeletion(text) || '', (note) => askConfirm('notes_delete', { listId: note.id }));
        return;
      case 'notes_save':
        perform('save_list', {});
        return;
      case 'notes_open':
        perform('open_list', { title: requestedListTitle(text) });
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
    const title = findList(d.listId)?.title;
    return L([`“${title}” list delete karni hai? Haan ya Nahi bolein.`, `Delete “${title}”? Say Yes or No.`]);
  }

  function answerPending(t) {
    const p = state.pending;
    if (/^(?:cancel|band karo|रद्द)[.!।]?$/iu.test(t) || /(^|\s)(nahi|nahin|nhi|no|नहीं|नही|नहि)(\s|$|[।!.])/.test(t)) {
      state.pending = null;
      state.draft = '';
      render();
      speak(L(['Theek hai.', 'Okay, cancelled.']));
      return;
    }
    if (p.intent === 'notes_delete' && !/^(?:haan|haa|han|ha|yes|हाँ|हां|हा|जी|जी हाँ)[.!।]?$/iu.test(t)) {
      askConfirm(p.intent, p.data);
      return;
    }
    if (/(^|\s)(haan|haa|han|ha|ji|yes|हाँ|हां|हा|जी|सही|ठीक|bhejo|karo)(\s|$|[।!.])/.test(t)) {
      state.pending = null;
      speak(runConfirmed(p));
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
        if (p.data.listId !== state.openListId) return L(['List badal gayi hai.', 'The open list has changed.']);
        return perform('delete_list', {});
      case 'wa_message': {
        const c = p.data.contact;
        state.sent[c].push(p.data.message);
        store.set('sahayak-messages', state.sent);
        state.ctx.focus = 'chat';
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
    if (state.task) {
      runStep();
      return;
    }
    speak(m === 'do'
      ? L(['Do-it-for-me mode on. Main routine kaam khud karunga, lekin aakhri faisla aapka hoga.', 'Do-it-for-me mode is on. I will do routine steps, and you make the final decision.'])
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
      case 'open_list':
        withList(a.title, (note) => speak(L([`${note.title} khul gayi hai.`, `${note.title} is open.`])), { useRecent: true });
        return '';
      case 'add_items': {
        const note = findList(state.openListId);
        if (!note) return '';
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
    const cue = /\b(?:text|message|msg|likh(?:o|do|na)|likh do|bolo|bolna|keh ?do|bhej(?:o|do|na))\b|टेक्स्ट|मैसेज|मेसेज|संदेश|लिखो|लिख दो|लिखना|बोलो|भेजो|भेज दो|भेजना|कहो|कह दो/iu;
    const direct = text.match(/^(?:text|message|send)\s+(.+?)(?:\s+a message\s+(?:saying|that)\s+|\s+that\s+|\s*:\s*)(.+)$/iu);
    const suffix = text.match(SEND_SUFFIX);
    const beforeSend = suffix ? text.slice(0, suffix.index).trim() : '';
    const toRecipient = beforeSend.match(/^(.+?)\s+(?:ko|को)(?:\s+(.*))?$/iu);
    const marker = text.match(cue);
    let recipient = text;
    let message = '';
    if (direct) {
      [, recipient, message] = direct;
    } else if (toRecipient) {
      [, recipient, message = ''] = toRecipient;
    } else if (marker?.index > 0) {
      recipient = text.slice(0, marker.index);
      message = text.slice(marker.index + marker[0].length).trim()
        .replace(/^(?:(?:bhej do|bhejo|bhejna hai|kar do|kar dijiye|karna hai|karo|kro|भेज दो|भेजो|भेजना है|भेजना|कर दो|करो|करना है)(?=\s|[.!?।]|$)\s*)+/iu, '')
        .replace(/^(?:ki|ye|कि|ये)\s+/iu, '');
    }
    message = message.trim();
    if (/^(?:(?:a |ek |एक )?(?:text|message|msg|मैसेज|मेसेज|संदेश))?[.!?।]?$/iu.test(message)) message = '';
    if (/^(?:phir se|dobara|wahi|wohi|vahi|फिर से|वही)(?:\s+(?:bhejo|bhej do|भेजो|भेज दो))?[.!?।]?$/iu.test(message)) {
      message = state.ctx.lastMessage || '';
    }
    const named = findContact(recipient);
    const contact = named !== null ? named : (PRONOUN.test(recipient) ? state.ctx.contact : null);
    return { contact, kind: /video|वीडियो/i.test(text) ? 'video' : /voice|वॉइस/i.test(text) ? 'voice' : (PRONOUN.test(text) ? state.ctx.lastCall : null) || 'voice', message: message.slice(0, 200) };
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
    if (state.mode === 'learn' && !(state.screen === 'wa_chat' && state.contact === d.contact)) {
      const steps = [];
      if (state.screen !== 'wa_chats') {
        steps.push({ screen: 'home', say: ['WhatsApp kholiye.', 'Open WhatsApp.'], target: 'app-wa', auto: true });
      }
      steps.push({
        screen: 'wa_chats',
        say: [`${CHATS[d.contact].name} ki chat par tap kijiye.`, `Tap the chat for ${CHATS[d.contact].name}.`],
        target: `chat-${d.contact}`,
        auto: true,
      });
      startGuide({ steps, onComplete: () => openWhatsAppTask(intent, d) });
      return;
    }
    openWhatsAppTask(intent, d);
  }

  function openWhatsAppTask(intent, { contact, message, kind }) {
    openChat(contact);
    if (intent === 'wa_call') {
      if (state.mode === 'learn') {
        const target = kind === 'video' ? 'chat-call-video' : 'chat-call-voice';
        highlight(target);
        speak(L(['Call lagane ke liye dikhaye gaye button par tap kijiye.', 'Tap the highlighted call button to start the call.']));
      } else askConfirm('wa_call', { contact, kind: kind || 'voice' });
      return;
    }
    if (intent === 'wa_message' && message) {
      prepareMessage(contact, message);
      return;
    }
    state.slot = { kind: 'message', intent, contact };
    speak(L([`${CHATS[contact].name} ki chat khul gayi. Kya text karna hai?`, `${CHATS[contact].name}'s chat is open. What should I write?`]));
  }

  function prepareMessage(contact, message) {
    state.draft = message;
    render();
    if (state.mode === 'learn') {
      highlight('chat-send');
      speak(L(['Message dekh lijiye. Bhejne ke liye Send dabaiye.', 'Review the draft, then tap Send to send it.']));
    } else askConfirm('wa_message', { contact, message });
  }

  function selectList(note, action) {
    if (!findList(note.id)) return;
    state.listSelection = null;
    showChoices([]);
    openList(note.id);
    action(note);
  }

  function chooseList(action, onNew = null, title = '') {
    state.listSelection = { action, onNew };
    state.openListId = null;
    state.screen = 'notes';
    render();
    speak(title
      ? L([`“${title}” list pakki nahi mili. Kaunsi list kholein?`, `I couldn't identify “${title}”. Which list should I open?`])
      : L(['Kaunsi list kholein? Naam boliye ya neeche chuniye.', 'Which list should I open? Say its name or choose below.']));
    showChoices([
      ...state.notes.slice(-5).reverse().map((note) => ({ label: note.title, onClick: () => selectList(note, action) })),
      { label: L(['Nayi list', 'New list']), onClick: () => {
        state.listSelection = null;
        startNewList(onNew);
      } },
    ]);
  }

  function withList(title, action, { useRecent = false, onNew = null } = {}) {
    const note = title
      ? matchList(title)
      : findList(state.openListId) || (useRecent && findList(state.ctx.listId)) || (state.notes.length === 1 && state.notes[0]);
    if (note) selectList(note, action);
    else chooseList(action, onNew, title);
  }

  // A new list is only created once it has a name: ask first, then open it.
  function startNewList(afterCreation = null) {
    state.afterListCreation = afterCreation;
    state.listNameFor = 'create';
    speak(L(['List ka naam kya rakhein?', 'What should the list be called?']));
  }

  function createList(title, announce = true) {
    const note = { id: newId(), title: title.slice(0, 40), items: [], updated: Date.now() };
    state.notes.push(note);
    saveNotes();
    const afterCreation = state.afterListCreation;
    state.afterListCreation = null;
    openList(note.id);
    if (announce) speak(L([`${title} list khul gayi hai. Isme kya add karna hai?`, `${title} is open. What should I add?`]));
    if (afterCreation) afterCreation();
  }

  // Opens WhatsApp on one person's chat, for Sahayak's own message and call flows.
  function openChat(contact) {
    state.openListId = null;
    state.contact = contact;
    state.ctx.focus = 'chat';
    state.ctx.contact = contact;
    state.screen = 'wa_chat';
    state.draft = '';
    render();
  }

  function openList(id) {
    state.openListId = id;
    state.ctx.focus = 'list';
    state.ctx.listId = id;
    saveThreads();
    state.screen = 'note_edit';
    render();
  }

  function closeList() {
    state.listCorrection = null;
    state.listSelection = null;
    state.afterListCreation = null;
    showChoices([]);
    state.listNameFor = null;
    saveNotes();
    state.openListId = null;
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
        { screen: 'editor', say: ['Caption likhiye ya aage badhiye.', 'Add a caption or continue.'], target: 'editor-skip', auto: false, skippable: true },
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
    state.caption = '';
    state.task = { ...task, query: task.query || '', photo: null, steps: task.steps || buildSteps(task), step: 0 };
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
    if (!s.target && !s.pick) {
      finish();
      return;
    }
    speak(L(s.say));
    if (state.mode === 'do' && s.auto) {
      setTimeout(() => {
        if (state.token === token && state.mode === 'do') advance();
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
    const { type, onComplete } = state.task;
    if (type === 'google') state.query = state.task.query;
    state.task = null;
    state.expect = null;
    state.token = null;
    if (onComplete) {
      onComplete();
      return;
    }
    state.screen = type === 'wa' ? 'wa_status' : 'google_results';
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
    if (id === 'go-home' || id.startsWith('back-')) {
      speak(cancelTask());
      return;
    }
    if (s.pick && id.startsWith('photo-')) {
      state.task.photo = id;
      advance();
      return;
    }
    if (id === 'post-btn' && s.target === id) publishStatus(state.task.photo);
    if (s.target === id) advance();
  }

  // ---------- taps on the phone (silent: the user is doing it) ----------
  function onTap(id) {
    if (state.task) {
      guidedTap(id);
      return;
    }
    if (id.startsWith('back-') || id === 'go-home') {
      state.slot = null;
      state.pending = null;
      state.listCorrection = null;
      state.listSelection = null;
      state.afterListCreation = null;
      state.listNameFor = null;
      showChoices([]);

      const to = id.slice(5);
      if (to === 'notes') state.screen = 'notes';
      else if (to === 'wa') state.screen = 'wa_chats';
      else if (to === 'chat') state.screen = 'wa_chat';
      else if (to === 'status') state.screen = 'wa_status';
      else if (to === 'gallery') state.screen = 'gallery';
      else if (to === 'editor') state.screen = 'editor';
      else if (to === 'google') state.screen = 'google';
      else state.screen = 'home';
      state.openListId = null;
      state.draft = '';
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
    if (id === 'notes-delete') {
      const confirm = screenEl.querySelector('#delete-list-confirm');
      confirm.hidden = false;
      confirm.querySelector('button').focus();
      return;
    }
    if (id === 'notes-keep') {
      screenEl.querySelector('#delete-list-confirm').hidden = true;
      screenEl.querySelector('[data-id="notes-delete"]').focus();
      return;
    }
    if (id === 'notes-delete-confirm') {
      perform('delete_list', {});
      saveThreads();
      return;
    }
    if (id.startsWith('del-')) {
      note.items.splice(Number(id.slice(4)), 1);
      touch(note);
      render();
    }
  }

  function freeTap(id) {
    if (id === 'app-wa') state.screen = 'wa_chats';
    else if (id === 'wa-status-tab') state.screen = 'wa_status';
    else if (id === 'wa-calls-tab') state.screen = 'wa_calls';
    else if (id === 'wa-chats-tab') state.screen = 'wa_chats';
    else if (id === 'app-google') state.screen = 'google';
    else if (id === 'app-notes') {
      state.screen = 'notes';
      state.openListId = null;
    } else if (id === 'notes-new') {
      if (state.listSelection) {
        const { onNew } = state.listSelection;
        state.listSelection = null;
        showChoices([]);
        startNewList(onNew);
        return;
      }
      state.screen = 'note_new';
    } else if (id === 'wa-add') {
      state.photo = null;
      state.caption = '';
      state.screen = 'gallery';
    } else if (id.startsWith('photo-')) {
      state.photo = id;
      state.screen = 'editor';
    } else if (id === 'editor-skip') {
      state.screen = 'post';
    } else if (id === 'post-btn') {
      publishStatus(state.photo);
      state.screen = 'wa_status';
    } else if (id === 'g-search') {
      if (!state.query.trim()) return;
      state.screen = 'google_results';
    } else if (id.startsWith('note-')) {
      const note = findList(id.slice(5));
      if (state.listSelection && note) selectList(note, state.listSelection.action);
      else openList(id.slice(5));
      return;
    } else if (/^chat-\d+$/.test(id)) {
      openChat(Number(id.slice(5)));
      saveThreads();
      return;
    } else if (/^call-\d+$/.test(id)) {
      state.contact = Number(id.slice(5));
      state.call = { contact: state.contact, kind: 'voice' };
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
        store.set('sahayak-messages', state.sent);
        state.ctx.focus = 'chat';
        state.ctx.contact = state.contact;
        state.ctx.lastMessage = text;
        state.pending = null;
        state.slot = null;
        showChoices([]);
        state.draft = '';
      }
    } else {
      return;
    }
    if (state.screen === 'wa_call') {
      state.ctx.focus = 'chat';
      state.ctx.contact = state.call.contact;
      state.ctx.lastCall = state.call.kind;
    }
    saveThreads();
    render();
  }

  function publishStatus(photo) {
    if (!photo) return;
    state.postedStatus = { photo, caption: state.caption };
    store.set('sahayak-status', state.postedStatus);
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
    const task = state.task || { query: state.query, photo: state.photo };
    const photoIdx = task.photo ? Number(task.photo.split('-')[1]) - 1 : 0;
    const photoColor = TILE_COLORS[photoIdx] || TILE_COLORS[0];

    const avatar = (c, i) => `<span class="avatar" style="background:${TILE_COLORS[i]}">${esc(c.name[0])}</span>`;
    const chatRows = CHATS.map((c, i) => {
      const last = state.sent[i].length ? state.sent[i][state.sent[i].length - 1] : c.msgs[0];
      return `<button type="button" class="row chat-row" data-id="chat-${i}">${avatar(c, i)}<span><b>${esc(c.name)}</b><small>${esc(last)}</small></span></button>`;
    }).join('');

    const screens = {
      home: () => `
        <div class="home">
          <div class="time">${esc(new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' }).format(new Date()))}</div>
          <div class="grid">
            ${ICON_UI('app-wa', '💬', 'WhatsApp', '#25d366')}
            ${ICON_UI('app-notes', '📝', 'Notes', '#f5b400')}
            ${ICON_UI('app-google', '🔍', 'Google', '#4285f4')}
          </div>
        </div>`,
      wa_chats: () => `
        <div class="app">
          <div class="bar green">${BTN('back-home', '‹', 'back', 'Back')}WhatsApp</div>
          <div class="tabs"><span class="tab" data-id="wa-chats-tab">Chats</span>${BTN('wa-status-tab', 'Status', 'tab')}<span class="tab" data-id="wa-calls-tab">Calls</span></div>
          ${chatRows}
        </div>`,
      wa_calls: () => `
        <div class="app">
          <div class="bar green">${BTN('back-wa', '‹', 'back', 'Back')}Calls</div>
          ${CHATS.map((c, i) => `<div class="row" data-id="call-${i}"><b>${esc(c.name)}</b><br><small>📞 ${L(['Call karein', 'Call'])}</small></div>`).join('')}
        </div>`,
      wa_chat: () => {
        const c = CHATS[state.contact] || CHATS[0];
        const bubbles = [...c.msgs.map((m) => ({ m, mine: false })), ...(state.sent[state.contact] || []).map((m) => ({ m, mine: true }))];
        return `
        <div class="app">
          <div class="bar green chat-header">${BTN('back-wa', '‹', 'back', 'Back')}${avatar(c, state.contact ?? 0)}<span>${esc(c.name)}</span>
            ${BTN('chat-call-voice', '☎', 'call-action', 'Voice call')}
            ${BTN('chat-call-video', '▣', 'call-action', 'Video call')}
          </div>
          <div class="body conversation">
            ${bubbles.map((b) => `<div class="bubble ${b.mine ? 'mine' : ''}">${esc(b.m)}</div>`).join('')}
          </div>
          <div class="phone-form">
            <input id="chat-draft" aria-label="Message" placeholder="Message" maxlength="200" value="${esc(state.draft)}">
            ${BTN('chat-send', 'Send')}
          </div>
        </div>`;
      },
      wa_call: () => {
        const call = state.call || { contact: 0, kind: 'voice' };
        return `
        <div class="app">
          <div class="bar green">${BTN('back-chat', '‹', 'back', 'Back')}${esc(CHATS[call.contact].name)}</div>
          <div class="body" style="text-align:center;padding-top:40px;">
            <div style="font-size:40px;">${call.kind === 'video' ? '🎥' : '📞'}</div>
            <p>${call.kind === 'video' ? L(['Video call', 'Video call']) : L(['Voice call', 'Voice call'])}</p>
            ${BTN('call-end', L(['Call band karein', 'End call']), 'btn wide')}
          </div>
        </div>`;
      },
      wa_status: () => `
        <div class="app">
          <div class="bar green">${BTN('back-wa', '‹', 'back', 'Back')}Status</div>
          <div class="row" style="display:flex;align-items:center;gap:12px;">
            <div>${L(['Meri status', 'My status'])}<br><small>${L(['Status add karein', 'Add a status'])}</small></div>
            <div style="margin-left:auto">${BTN('wa-add', '📷')}</div>
          </div>
          <div class="row"><small>${L(['Haal ke updates', 'Recent updates'])}</small></div>
          ${state.postedStatus ? `<div class="row"><b>My status</b><p>${esc(state.postedStatus.caption || 'Photo ' + state.postedStatus.photo.split('-')[1])}</p></div>` : ''}
        </div>`,
      gallery: () => `
        <div class="app">
          <div class="bar">${BTN('back-status', '‹', 'back', 'Back')}Gallery</div>
          <div class="body">
            <div class="tile-grid">
              ${[1, 2, 3, 4, 5, 6].map((n) => `<div class="tile" data-id="photo-${n}" style="background:${TILE_COLORS[n - 1]}">Photo ${n}</div>`).join('')}
            </div>
          </div>
        </div>`,
      editor: () => `
        <div class="app">
          <div class="bar green">${BTN('back-gallery', '‹', 'back', 'Back')}Status</div>
          <div class="body">
            <div class="preview" style="background:${photoColor}"></div>
            <input id="status-caption" aria-label="Caption" placeholder="Add a caption" maxlength="120" value="${esc(state.caption)}">
            <div class="phone-form">
              ${BTN('editor-skip', state.task ? 'Continue / Skip' : 'Next')}
            </div>
          </div>
        </div>`,
      post: () => `
        <div class="app">
          <div class="bar green">${BTN('back-editor', '‹', 'back', 'Back')}${L(['Naya status', 'New status'])}</div>
          <div class="body">
            <div class="preview" style="background:${photoColor}"></div>
            <p>${esc(state.caption)}</p>
            ${BTN('post-btn', L(['Status lagayein', 'Post status']), 'btn wide')}
          </div>
        </div>`,
      google: () => `
        <div class="app">
          <div class="bar search-bar">${BTN('back-home', '‹', 'back', 'Back')}Search</div>
          <div class="body search-home"><h2>Google</h2>
            <input class="g" id="google-query" aria-label="Search query" placeholder="Search" maxlength="120" value="${esc(task.query)}">
            ${BTN('g-search', L(['Khojiye', 'Search']), 'btn')}
          </div>
        </div>`,
      google_results: () => `
        <div class="app">
          <div class="bar search-bar">${BTN('back-google', '‹', 'back', 'Back')}Search</div>
          <div class="body results">
            <small>${L(['Demo natije', 'Demo results'])} "${esc(task.query)}"</small>
            <div><a href="https://www.google.com/search?q=${encodeURIComponent(task.query)}" target="_blank" rel="noopener noreferrer">Open results on Google ↗</a></div>
          </div>
        </div>`,
      notes: () => `
        <div class="app">
          <div class="bar yellow">${BTN('back-home', '‹', 'back', 'Back')}Notes</div>
          <div class="body">
            ${state.notes.length
              ? state.notes.map((n) => `<button type="button" class="row note-row" data-id="note-${n.id}"><b>${esc(n.title)}</b><small>${n.items.length} items</small></button>`).join('')
              : `<small>${L(['Abhi koi list nahi.', 'No lists yet.'])}</small>`}
          </div>
          ${BTN('notes-new', '+', 'fab', 'New list')}
        </div>`,
      note_new: () => `
        <div class="app">
          <div class="bar yellow">${BTN('back-notes', '‹', 'back', 'Back')}New list</div>
          <form class="phone-form" data-form="create-list">
            <input name="title" aria-label="List name" placeholder="List name" maxlength="40" required>
            <button type="submit">Create</button>
          </form>
        </div>`,
      note_edit: () => {
        const note = findList(state.openListId) || { title: '', items: [] };
        const items = note.items.length
          ? note.items.map((it, i) => `
              <div class="item">
                <span class="item-number" aria-hidden="true">${i + 1}.</span>
                <input id="item-${i}" data-item="${i}" aria-label="Item ${i + 1}" value="${esc(it)}" maxlength="60">
                ${BTN('del-' + i, '×', 'mini', 'Delete item ' + (i + 1))}
              </div>`).join('')
          : `<small>${L(['Abhi koi item nahi.', 'No items yet.'])}</small>`;
        return `
          <div class="app">
            <div class="bar yellow">${BTN('back-notes', '‹', 'back', 'Back')}Notes</div>
            <div class="body">
              <label class="note-title">List name <input id="note-title" value="${esc(note.title)}" maxlength="40"></label>
              ${items}
              <form class="phone-form" data-form="add-item">
                <input name="item" aria-label="New item" placeholder="New item" maxlength="60" required>
                <button type="submit">Add</button>
              </form>
              ${BTN('notes-save', L(['Save karein', 'Save']), 'btn wide')}
              ${BTN('notes-delete', L(['List hatayein', 'Delete list']), 'delete-list')}
              <div id="delete-list-confirm" class="delete-confirm" hidden>
                <span>${L(['List hata dein?', 'Delete this list?'])}</span>
                ${BTN('notes-keep', L(['Rakhein', 'Keep']), 'btn ghost')}
                ${BTN('notes-delete-confirm', L(['Hatayein', 'Delete']))}
              </div>
            </div>
          </div>`;
      },
    };

    const draw = screens[state.screen] || screens.home;
    const toast = state.toast && state.screen === 'home' ? `<div class="toast">${esc(state.toast)}</div>` : '';
    screenEl.innerHTML = draw() + toast;
    const conversation = screenEl.querySelector('.conversation');
    if (conversation) conversation.scrollTop = conversation.scrollHeight;
  }

  // ---------- wiring ----------
  screenEl.addEventListener('click', (e) => {
    const el = e.target.closest('[data-id]');
    if (el) onTap(el.dataset.id);
  });

  screenEl.addEventListener('input', (e) => {
    if (e.target.id === 'chat-draft') state.draft = e.target.value;
    if (e.target.id === 'status-caption') state.caption = e.target.value;
    if (e.target.id === 'google-query') {
      if (state.task?.type === 'google') state.task.query = e.target.value;
      else state.query = e.target.value;
    }
  });

  screenEl.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter') return;
    if (e.target.id === 'chat-draft') onTap('chat-send');
    if (e.target.id === 'google-query') onTap('g-search');
    if (e.target.matches('[data-item], #note-title')) e.target.blur();
  });

  screenEl.addEventListener('change', (e) => {
    const note = findList(state.openListId);
    if (!note) return;
    const input = e.target;
    const text = input.value.trim();
    if (input.id === 'note-title') {
      if (text) note.title = text;
      input.value = note.title;
    } else if (input.dataset.item !== undefined) {
      const i = Number(input.dataset.item);
      if (text) note.items[i] = text;
      input.value = note.items[i];
    } else return;
    touch(note);
  });

  screenEl.addEventListener('submit', (e) => {
    e.preventDefault();
    const form = e.target;
    const data = new FormData(form);
    if (form.dataset.form === 'create-list') {
      const title = String(data.get('title')).trim();
      if (title) createList(title, false);
    } else if (form.dataset.form === 'add-item') {
      const item = String(data.get('item')).trim();
      if (item) {
        perform('add_items', { items: [item] });
        screenEl.querySelector('[name="item"]')?.focus();
      }
    }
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

  // ---------- saved conversation ----------
  function openThread() {
    state.thread = { id: newId(), turns: [], ctx: null, updated: Date.now() };
    state.ctx = { contact: null, listId: null, lastMessage: '', lastCall: null };
    state.thread.ctx = state.ctx;
    threads.push(state.thread);
    saveThreads();
  }

  function restoreConversation() {
    const last = threads.filter((thread) => thread.turns.length > 0).pop();
    if (last) {
      state.thread = last;
      state.ctx = last.ctx || state.ctx;
      last.turns.slice(-8).forEach((turn) => addMsg(turn.role === 'user' ? 'user' : 'bot', turn.text));
      return;
    }
    openThread();
    addMsg('bot', L([
      'Namaste! Mic dabakar boliye ya neeche likhiye.',
      'Hello! Press the mic to speak, or type below.',
    ]));
  }

  applyLang();
  restoreConversation();
  loadUnderstanding();
})();
