const $ = id => document.getElementById(id);
const state = { logId: null };

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : `Request failed (${response.status})`);
  return body;
}

function render(data) {
  state.logId = data.log_id;
  $('empty').hidden = true;
  $('result').hidden = false;
  for (const field of ['category', 'sentiment', 'urgency']) $(field).textContent = data.result[field];
  $('summary').textContent = data.result.summary;
  $('cache-badge').hidden = false;
  $('cache-badge').textContent = data.cache?.hit ? `Cached · ${data.cache.layer}` : 'Fresh analysis';
  $('timing').textContent = `${Math.round(data.response_time_ms ?? data.latency_ms)} ms · Request #${data.log_id}`;
  $('source').textContent = `Labels: ${data.continual_learning?.prediction_source ?? 'Qwen'}`;
  $('feedback-form').hidden = true;
  $('feedback-message').textContent = '';
}

$('ticket').addEventListener('input', event => { $('counter').textContent = `${event.target.value.length} / 2000`; });
$('triage-form').addEventListener('submit', async event => {
  event.preventDefault();
  const button = $('submit');
  button.disabled = true;
  button.textContent = 'Analyzing…';
  $('form-error').hidden = true;
  try {
    render(await api('/api/v1/triage', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ticket_text: $('ticket').value }) }));
  } catch (error) {
    $('form-error').textContent = error.message;
    $('form-error').hidden = false;
  } finally {
    button.disabled = false;
    button.innerHTML = 'Analyze ticket <span aria-hidden="true">→</span>';
  }
});

async function feedback(payload) {
  const response = await api(`/api/v1/triage/${state.logId}/feedback`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
  $('feedback-message').textContent = response.applied_to_network ? 'Feedback saved and learned.' : 'Feedback saved; training is pending.';
  $('feedback-form').hidden = true;
  for (const field of ['category', 'sentiment', 'urgency']) {
    if (response.verified_labels[field]) $(field).textContent = response.verified_labels[field];
  }
  $('source').textContent = 'Labels: human feedback';
}

$('confirm').addEventListener('click', async () => {
  try { await feedback({ is_correct: true }); } catch (error) { $('feedback-message').textContent = error.message; }
});
$('correct').addEventListener('click', () => { $('feedback-form').hidden = !$('feedback-form').hidden; });
$('feedback-form').addEventListener('submit', async event => {
  event.preventDefault();
  const payload = {};
  for (const field of ['category', 'sentiment', 'urgency']) {
    const value = $(`fix-${field}`).value;
    if (value) payload[field] = value;
  }
  if (!Object.keys(payload).length) { $('feedback-message').textContent = 'Choose at least one label to correct.'; return; }
  try { await feedback(payload); } catch (error) { $('feedback-message').textContent = error.message; }
});

(async () => {
  try {
    const [health, learning] = await Promise.all([api('/health'), api('/api/v1/learning')]);
    $('status').textContent = 'Model online';
    $('status').classList.add('online');
    $('stats').textContent = `${health.model_variant} model · ${health.device.toUpperCase()} · ${learning.samples_seen ?? 0} learning examples`;
  } catch { $('status').textContent = 'Model unavailable'; $('stats').textContent = 'Check server status'; }
})();
