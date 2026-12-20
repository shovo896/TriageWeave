const $ = id => document.getElementById(id);
const state = {tickets: [], selected: null, logId: null, csrf: null};

async function api(path, options) {
  const method = options?.method ?? 'GET';
  const headers = {...options?.headers};
  if (!['GET', 'HEAD'].includes(method.toUpperCase()) && state.csrf && path !== '/auth/login') headers['X-CSRF-Token'] = state.csrf;
  const response = await fetch(path, {...options, headers, credentials: 'same-origin'});
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : `Request failed (${response.status})`);
  return body;
}

function renderInbox() {
  const container = $('inbox');
  container.replaceChildren();
  $('ticket-count').textContent = state.tickets.length;
  if (!state.tickets.length) {
    const empty = document.createElement('p');
    empty.className = 'hint';
    empty.textContent = 'No tickets yet. Customer channels send messages to POST /api/v1/tickets.';
    container.append(empty);
  }
  for (const ticket of state.tickets) {
    const button = document.createElement('button');
    button.className = `inbox-item${state.selected === ticket.id ? ' selected' : ''}`;
    const top = document.createElement('span');
    top.className = 'inbox-item-top';
    const id = document.createElement('strong');
    id.textContent = `#${ticket.id}`;
    const status = document.createElement('small');
    status.textContent = ticket.latest_log_id ? (ticket.verified_labels.category ?? ticket.category) : 'New';
    top.append(id, status);
    const preview = document.createElement('span');
    preview.className = 'inbox-preview';
    preview.textContent = ticket.customer_message;
    button.append(top, preview);
    button.addEventListener('click', () => showTicket(ticket));
    container.append(button);
  }
}

function showTicket(ticket) {
  state.selected = ticket.id;
  state.logId = ticket.latest_log_id;
  $('empty').hidden = true;
  $('ticket-detail').hidden = false;
  $('ticket-id').textContent = `#${ticket.id}`;
  $('customer-message').textContent = ticket.customer_message;
  $('ticket-state').textContent = ticket.latest_log_id ? 'Analyzed' : 'Needs analysis';
  $('analyze').hidden = Boolean(ticket.latest_log_id);
  $('result').hidden = !ticket.latest_log_id;
  $('no-result').hidden = Boolean(ticket.latest_log_id);
  $('feedback-form').hidden = true;
  $('action-message').textContent = '';
  if (ticket.latest_log_id) {
    for (const field of ['category', 'sentiment', 'urgency']) $(field).textContent = ticket.verified_labels[field] ?? ticket[field];
    $('summary').textContent = ticket.summary;
    $('timing').textContent = `Analysis #${ticket.latest_log_id}`;
    $('source').textContent = Object.keys(ticket.verified_labels).length ? 'Human verified' : 'Model prediction';
  }
  renderInbox();
}

async function loadInbox() {
  const previous = state.selected;
  state.tickets = await api('/api/v1/tickets');
  const selected = state.tickets.find(ticket => ticket.id === previous) ?? state.tickets[0];
  if (selected) showTicket(selected);
  else { state.selected = null; state.logId = null; $('empty').hidden = false; $('ticket-detail').hidden = true; renderInbox(); }
}

$('refresh').addEventListener('click', () => loadInbox().catch(error => { $('action-message').textContent = error.message; }));
$('analyze').addEventListener('click', async () => {
  const ticketId = state.selected;
  const button = $('analyze');
  button.disabled = true;
  button.textContent = 'Analyzing…';
  $('action-message').textContent = '';
  try {
    const data = await api(`/api/v1/tickets/${ticketId}/triage`, {method: 'POST'});
    const ticket = state.tickets.find(item => item.id === ticketId);
    if (ticket) {
      ticket.latest_log_id = data.log_id;
      Object.assign(ticket, data.result);
      showTicket(ticket);
      $('timing').textContent = `${Math.round(data.response_time_ms ?? data.latency_ms)} ms · Analysis #${data.log_id}`;
      $('source').textContent = `Labels: ${data.continual_learning?.prediction_source ?? 'Qwen'}`;
    }
  } catch (error) { $('action-message').textContent = error.message; }
  finally { button.disabled = false; button.textContent = 'Analyze ticket →'; }
});

async function feedback(payload) {
  const review = await api(`/api/v1/triage/${state.logId}/feedback`, {
    method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
  });
  const ticket = state.tickets.find(item => item.id === state.selected);
  if (ticket) { ticket.verified_labels = review.verified_labels; showTicket(ticket); }
  $('action-message').textContent = review.applied_to_network ? 'Feedback saved and learned.' : 'Feedback saved; training pending.';
}

$('confirm').addEventListener('click', () => feedback({is_correct: true}).catch(error => { $('action-message').textContent = error.message; }));
$('correct').addEventListener('click', () => { $('feedback-form').hidden = !$('feedback-form').hidden; });
$('feedback-form').addEventListener('submit', async event => {
  event.preventDefault();
  const payload = {};
  for (const field of ['category', 'sentiment', 'urgency']) {
    const value = $(`fix-${field}`).value;
    if (value) payload[field] = value;
  }
  if (!Object.keys(payload).length) { $('action-message').textContent = 'Choose at least one label.'; return; }
  try { await feedback(payload); } catch (error) { $('action-message').textContent = error.message; }
});

async function openWorkspace(csrf) {
  state.csrf = csrf;
  $('login-screen').hidden = true;
  $('workspace').hidden = false;
  const [health, learning] = await Promise.all([api('/health'), api('/api/v1/learning')]);
  $('status').textContent = 'Model online';
  $('status').classList.add('online');
  $('stats').textContent = `${health.model_variant} model · ${health.device.toUpperCase()} · ${learning.samples_seen ?? 0} learning examples`;
  await loadInbox();
}

$('login-form').addEventListener('submit', async event => {
  event.preventDefault();
  $('login-button').disabled = true;
  $('login-error').textContent = '';
  try {
    const session = await api('/auth/login', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({password: $('password').value})});
    $('password').value = '';
    await openWorkspace(session.csrf_token);
  } catch (error) { $('login-error').textContent = error.message; }
  finally { $('login-button').disabled = false; }
});

$('logout').addEventListener('click', async () => {
  try { await api('/auth/logout', {method: 'POST'}); } finally {
    state.csrf = null;
    state.tickets = [];
    $('workspace').hidden = true;
    $('login-screen').hidden = false;
  }
});

(async () => {
  try { const session = await api('/auth/me'); await openWorkspace(session.csrf_token); }
  catch { $('login-screen').hidden = false; $('workspace').hidden = true; }
})();
