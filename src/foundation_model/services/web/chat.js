// Asble web chat.  It talks only to this server's API, with a chat key kept in this tab, and asks
// for this server's own models only.  Every answer is shown as text (never as HTML).
"use strict";

(() => {
  const STORAGE_KEY = "asble-chat-key";
  const LOOPBACK = new Set(["localhost", "127.0.0.1", "[::1]"]);
  const MAX_SENT_MESSAGES = 200; // the server refuses more than its max_messages (256 by default)
  const byId = (id) => document.getElementById(id);
  const ui = {
    actions: byId("chat-actions"), model: byId("model"), newChat: byId("new-chat"), signOut: byId("sign-out"),
    insecure: byId("insecure"), signin: byId("signin"), signinForm: byId("signin-form"), keyInput: byId("key"),
    remember: byId("remember"), signinButton: byId("signin-button"), signinError: byId("signin-error"),
    chat: byId("chat"), log: byId("log"), form: byId("composer"), input: byId("message"), send: byId("send"),
    stop: byId("stop"), doNotStore: byId("do-not-store"), status: byId("status"),
  };
  const state = { key: "", messages: [], controller: null, previousRoute: null, models: new Set() };

  // ---------------------------------------------------------------- small helpers
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function setStatus(text) {
    ui.status.textContent = text || "";
  }

  function scrollDown() {
    ui.log.scrollTop = ui.log.scrollHeight;
  }

  function remembered() {
    try {
      return sessionStorage.getItem(STORAGE_KEY) || "";
    } catch (_) {
      return ""; // storage turned off in this browser: the key lives in memory only
    }
  }

  function remember(key) {
    try {
      if (key) sessionStorage.setItem(STORAGE_KEY, key);
      else sessionStorage.removeItem(STORAGE_KEY);
    } catch (_) {
      /* storage turned off: nothing was kept */
    }
  }

  function headers(extra) {
    return Object.assign({ Authorization: `Bearer ${state.key}` }, extra || {});
  }

  async function errorText(response) {
    let text = `the server answered ${response.status} ${response.statusText}`.trim();
    try {
      const body = await response.json();
      if (body && body.error && typeof body.error.message === "string") text = body.error.message;
    } catch (_) {
      /* not JSON: keep the status line */
    }
    const wait = response.headers.get("Retry-After");
    if (response.status === 429 && wait) text += ` (try again in ${wait} s)`;
    return text;
  }

  // ---------------------------------------------------------------- signing in
  function showSignIn(message) {
    state.key = "";
    remember("");
    ui.chat.hidden = true;
    ui.actions.hidden = true;
    ui.signin.hidden = false;
    ui.signinError.textContent = message || "";
    ui.signinError.hidden = !message;
    ui.keyInput.value = "";
    ui.keyInput.focus();
  }

  function option(value, text, selected) {
    const node = element("option", "", text);
    node.value = value;
    node.selected = Boolean(selected);
    return node;
  }

  function fillModels(entries) {
    ui.model.replaceChildren();
    const mine = (kind) => entries.filter((entry) => entry && entry.asble && entry.asble.kind === kind);
    const groups = [
      ["Profiles", mine("profile"), (e) => (e.asble.title ? `${e.asble.title} (${e.id})` : e.id)],
      ["Models on this server", mine("model"), (e) => (e.asble.loaded ? `${e.id} (loaded)` : e.id)],
    ]; // external models are left out: this page never sends a conversation outside the server
    for (const [label, items, text] of groups) {
      if (!items.length) continue;
      const group = element("optgroup");
      group.label = label;
      for (const item of items) group.append(option(item.id, text(item), item.asble.selected));
      ui.model.append(group);
    }
    if (!ui.model.options.length) ui.model.append(option("", "the server's choice", true));
  }

  async function signIn(key, keep) {
    state.key = key;
    ui.signinButton.disabled = true;
    ui.signinError.hidden = true;
    let entries;
    try {
      const response = await fetch("/v1/models", { headers: headers(), cache: "no-store" });
      if (!response.ok) {
        showSignIn(await errorText(response));
        return;
      }
      const body = await response.json();
      entries = Array.isArray(body.data) ? body.data : [];
    } catch (err) {
      showSignIn(`the server could not be reached: ${err.message}`);
      return;
    } finally {
      ui.signinButton.disabled = false;
    }
    fillModels(entries);
    remember(keep ? key : "");
    ui.keyInput.value = "";
    ui.signin.hidden = true;
    ui.chat.hidden = false;
    ui.actions.hidden = false;
    ui.input.focus();
  }

  // ---------------------------------------------------------------- the conversation
  function addUserMessage(text) {
    const node = element("div", "message user");
    node.append(element("div", "content", text));
    ui.log.append(node);
    scrollDown();
  }

  function addAssistantMessage() {
    const node = element("div", "message assistant");
    const bubble = {
      node,
      route: element("p", "route", "waiting for the model"),
      content: element("div", "content"),
      notes: element("ul", "notes"),
      facts: element("p", "facts"),
      reasoning: null,
    };
    node.append(bubble.route, bubble.content, bubble.notes, bubble.facts);
    ui.log.append(node);
    scrollDown();
    return bubble;
  }

  function note(bubble, text) {
    bubble.notes.append(element("li", "", text));
  }

  function reasoningBox(bubble) {
    if (!bubble.reasoning) {
      const details = element("details");
      details.append(element("summary", "", "Thinking"));
      bubble.reasoning = element("pre");
      details.append(bubble.reasoning);
      bubble.node.insertBefore(details, bubble.content);
    }
    return bubble.reasoning;
  }

  function routeLabel(route) {
    let text = `${route.location || "?"} · ${route.model || "?"}`;
    if (route.profile) text += ` (${route.profile})`;
    if (route.adapter) text += " with its adapter";
    if (route.fallback) text += " · fallback";
    return text;
  }

  // As the terminal client says it (services/remote.py: fallback_note and model_change_note).
  function fallbackNote(route) {
    if (!route.fallback) return "";
    const notes = [`${route.step}:`, "this is not the first choice", "task rule:"];
    const skipped = (route.reasons || []).slice(1).map(String)
      .filter((reason) => !notes.some((start) => reason.startsWith(start)));
    return skipped.length ? `fallback, because ${skipped.join("; ")}` : "fallback: the first choice could not be used";
  }

  function modelChangeNote(route, previous) {
    const before = previous && previous.model;
    const now = route.model;
    if (!before || !now || before === now) return "";
    const reasons = (route.reasons || []).map(String);
    let why = "the server's routing chose it";
    if (route.step === "task") why = reasons.find((r) => r.startsWith("task rule:")) || "a task rule chose it";
    else if (previous.step === "task") why = "this question matched no task rule, so the profile's own model answers";
    else if (route.fallback) why = "the first choice could not be used";
    else if (previous.fallback) why = "the first choice can be used again";
    else if (route.profile !== previous.profile) why = `the server now uses the ${route.profile} profile`;
    return `model changed: ${now} answers this time, not ${before} (${why})`;
  }

  function showRoute(bubble, info) {
    const route = info.route || {};
    bubble.route.textContent = routeLabel(route);
    const model = info.model || {};
    if (route.model && !state.models.has(route.model) && model.training_status) {
      state.models.add(route.model); // said once for each model in a conversation
      note(bubble, `${model.title || route.model}: ${model.training_status}`);
    }
    for (const text of [fallbackNote(route), modelChangeNote(route, state.previousRoute)]) {
      if (text) note(bubble, text);
    }
    if (info.dropped_messages) {
      note(bubble, `${info.dropped_messages} earlier message(s) did not fit in the model's context and were left out`);
    }
  }

  async function readEvents(response, onEvent, onComment) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return false; // the stream ended without [DONE]
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        for (const line of block.split("\n")) {
          if (line.startsWith(":")) {
            onComment(line.slice(1).trim());
          } else if (line.startsWith("data:")) {
            const data = line.slice(5).trim();
            if (data === "[DONE]") return true;
            try {
              onEvent(JSON.parse(data));
            } catch (err) {
              if (!(err instanceof SyntaxError)) throw err;
            }
          }
        }
      }
    }
  }

  function setBusy(busy) {
    ui.send.disabled = busy;
    ui.stop.hidden = !busy;
    ui.model.disabled = busy;
    ui.newChat.disabled = busy;
    setStatus(busy ? "Writing the answer. Stop ends it where it is." : "");
  }

  function notAnswered(bubble, text, message) {
    bubble.node.classList.add("failed");
    bubble.node.append(element("p", "error", message));
    state.messages.pop(); // the question was not answered, so it is not part of the conversation
    if (!ui.input.value) ui.input.value = text;
    setStatus("Not answered: your message is back in the box, to send again.");
  }

  async function send(text) {
    state.messages.push({ role: "user", content: text });
    addUserMessage(text);
    const bubble = addAssistantMessage();
    const sent = state.messages.slice(-MAX_SENT_MESSAGES);
    if (sent.length < state.messages.length) {
      note(bubble, `only the last ${sent.length} messages were sent; start a new chat for a fresh conversation`);
    }
    const body = {
      messages: sent.map(({ role, content }) => ({ role, content })),
      stream: true,
      asble: { allow_external: false, do_not_store: ui.doNotStore.checked },
    };
    if (ui.model.value) body.model = ui.model.value;
    const controller = new AbortController();
    state.controller = controller;
    setBusy(true);
    let answer = "";
    let failure = "";
    let stopped = false;
    let complete = false;
    let route = null;
    let final = null;
    try {
      const response = await fetch("/v1/chat/completions", {
        method: "POST", headers: headers({ "Content-Type": "application/json" }), body: JSON.stringify(body),
        signal: controller.signal, cache: "no-store",
      });
      if (!response.ok) {
        failure = await errorText(response);
        if (response.status === 401) failure += ". Sign out, and sign in with a valid key.";
      } else {
        complete = await readEvents(response, (event) => {
          if (event.error) {
            failure = event.error.message || "the server reported an error";
            return;
          }
          const choice = (event.choices && event.choices[0]) || {};
          const delta = choice.delta || {};
          if (event.asble && event.asble.route && !choice.finish_reason && !route) {
            route = event.asble.route;
            showRoute(bubble, event.asble);
          }
          if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
            reasoningBox(bubble).append(delta.reasoning_content);
          }
          if (typeof delta.content === "string" && delta.content) {
            answer += delta.content;
            bubble.content.append(delta.content);
            scrollDown();
          }
          if (choice.finish_reason) final = { reason: choice.finish_reason, info: event.asble || {}, usage: event.usage };
        }, (comment) => {
          if (!answer && comment) bubble.route.textContent = comment;
        });
      }
    } catch (err) {
      if (err.name === "AbortError") stopped = true;
      else failure = `the connection failed: ${err.message}`;
    } finally {
      state.controller = null;
      setBusy(false);
    }
    if (route) state.previousRoute = route;
    if (stopped) {
      if (answer) {
        state.messages.push({ role: "assistant", content: answer });
        note(bubble, "stopped: the rest of this answer was not written");
      } else {
        bubble.route.textContent = "stopped before the answer began";
        state.messages.pop();
        if (!ui.input.value) ui.input.value = text;
      }
      return;
    }
    if (failure || !complete || !final) {
      notAnswered(bubble, text, failure || "the answer was cut off: the connection closed before it ended");
      return;
    }
    state.messages.push({ role: "assistant", content: answer });
    const info = final.info;
    if (!answer) note(bubble, "the model gave an empty answer");
    if (final.reason === "length") note(bubble, "the answer reached its length limit and ends there");
    if (info.output_findings) {
      note(bubble, `${info.output_findings} part(s) that looked like a key or a password were hidden`);
    }
    if (info.stored === false) note(bubble, "not stored: this request left no line in the usage ledger");
    const timing = info.timing || {};
    const seconds = (timing.reading_seconds || 0) + (timing.writing_seconds || 0);
    if (final.usage && typeof final.usage.completion_tokens === "number") {
      bubble.facts.textContent = `${final.usage.completion_tokens} tokens in ${seconds.toFixed(1)} s`;
    }
  }

  // ---------------------------------------------------------------- the controls
  function newChat() {
    state.messages = [];
    state.previousRoute = null;
    state.models.clear();
    ui.log.replaceChildren();
    setStatus("");
    ui.input.focus();
  }

  ui.signinForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const key = ui.keyInput.value.trim();
    if (key) signIn(key, ui.remember.checked);
  });

  ui.form.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = ui.input.value.trim();
    if (!text || state.controller) return;
    ui.input.value = "";
    send(text);
  });

  ui.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      ui.form.requestSubmit();
    }
  });

  ui.stop.addEventListener("click", () => {
    if (state.controller) state.controller.abort();
  });

  ui.newChat.addEventListener("click", newChat);

  ui.signOut.addEventListener("click", () => {
    if (state.controller) state.controller.abort();
    newChat();
    showSignIn("");
  });

  ui.insecure.hidden = !(location.protocol === "http:" && !LOOPBACK.has(location.hostname));
  const kept = remembered();
  if (kept) {
    ui.remember.checked = true;
    signIn(kept, true);
  } else {
    ui.keyInput.focus();
  }
})();
