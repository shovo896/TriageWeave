# Correcting a triage result

Run `./run_api.ps1` and open http://127.0.0.1:8000/docs. Submit a ticket, then
use its `log_id` with `PUT /api/v1/triage/{log_id}/feedback`.

To correct one field, send `{"category":"refund"}`. You may also send
`sentiment` and `urgency`; omitted fields are not treated as verified. To confirm
all three labels already returned for that log, send `{"is_correct":true}`.
Feedback with no labels and `is_correct:false` is rejected. `GET` on the same
feedback URL returns the current verified fields and training status.

Corrections are saved in SQLite before training. A checkpoint failure leaves
feedback pending and the API retries it during background maintenance or on
restart. Repeating the same correction does not create another training event.
Later corrections replace the earlier verified value for that field. The full
event history remains in `feedback_events`.

Future responses for the same exact ticket use the verified labels, even from
cache. Cache hits are not new training examples. The learner keeps verified
fields in replay so later pseudo labels cannot overwrite them. Sleep replay also
uses verified fields, with extra weight. A correction does not retrain Qwen itself
or change the saved historical prediction log.

`GET /api/v1/learning` exposes `feedback_updates`, `last_feedback_id`, and
`verified_replay_samples`. Pending/disabled training is shown in the feedback
response. When learning is disabled, corrections still apply to responses.

The API binds to localhost by default. If exposed beyond localhost, protect the
feedback endpoint with authentication so untrusted callers cannot set labels.
