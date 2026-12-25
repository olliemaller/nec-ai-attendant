# Engine HTTP API and events

This is the contract the [dashboard](https://github.com/olliemaller/nec-ai-attendant-dashboard) and the
[ha-nec-pbx](https://github.com/olliemaller/ha-nec-pbx) integration rely on.

## Engine HTTP API (aiohttp, default port 8099, bearer token from config `api_token`)
All JSON. Times ISO 8601 with offset.
- GET  /api/status -> {"version","uptime_s","answering_outside":bool,"active_calls":int,
        "models":{"stt","tts","llm"},"last_call_at"}. active_calls counts AudioSocket calls and live AVA
        calls (0.13.0+; an AVA call whose end-of-call webhook never came stops counting after an hour).
- GET  /api/calls?limit=50&before=<id>&said=<words> (said, since 0.18.0: adds "said":bool to each call, whether
        the words were spoken in it) -> [{"id","started_at","ended_at","caller","caller_name",
        "mode":"outside|internal","outcome":"transfer|message|hangup|caller_hung_up|fallback"|null,
        "target","target_name","extension","status":"live|done","allowlisted":bool,"flags":[str],
        "duration_s","first_words_ms_avg","recording":bool,
        "verified_by":"" | "voice" | "pin" | "voice+pin" | "...+app" (0.12.1+: how a household caller was confirmed)}]  (newest first; "ended_at" null and
        "status" "live" while the call is in progress; a transfer is written as done the moment the
        caller is put through, and goes back to live if the transfer isn't answered and returns)
- GET  /api/calls/{id} -> call + "turns":[{"t_ms","role":"caller|attendant|tool|system",
        "text","stt_ms","llm_ms","first_words_ms","tool","args","result"}]
- GET  /api/calls/{id}/recording -> audio/wav (8 kHz mono) or 404
- GET  /api/messages?status=new|done|all -> [{"id","call_id","created_at","for_person",
        "caller_name","callback_number","message","status"}]
- POST /api/messages/{id} {"status":"done"|"new"}
        A household member can also set "done" by phone ("mark that as heard"); fetch the list again to see it.
- GET/PUT /api/lists/{allow|block} -> ["0491570123", ...]  (PUT: strings or whole numbers only; anything
        else in the list is ignored; returns the cleaned, sorted list)
- GET/PUT /api/contacts -> [{"number":"0491570123","name":"Nan"}, ...]  (since 0.18.0; the household's own names for
        numbers. PUT replaces them all, at most 2000; a row without a number or a name is ignored. Shown in message
        alerts and sent as "contact" with the Home Assistant call event. The AI never gets them: caller ID can be faked)
- GET  /api/settings -> {"answering_outside","voice","barge_rms","barge_echo_factor",
        "max_call_seconds","record_calls","after_hours_enabled":bool,"after_hours_start":"HH:MM",
        "after_hours_end":"HH:MM","after_hours_weekend_start":"HH:MM"|"" (as on weekdays),
        "after_hours_weekend_end":"HH:MM"|"","away":bool (after hours all day)}; PUT /api/settings (same keys, partial). 400 {"error"} for an
        unknown key, a bad value, or a voice the engine doesn't have (the error lists the voices it has);
        nothing is saved or applied when a PUT is refused.
- GET  /api/v1/learning/callers -> [{"number","name","note","calls","first_seen","last_seen","edited":0|1}]
        (newest first; notes the engine wrote after outside calls, AVA's included, or the household's own, edited=1)
- PUT  /api/v1/learning/callers/{number} {"name","note"} -> the note, edited=1 (never overwritten by
        the engine); DELETE /api/v1/learning/callers/{number} -> {"ok"} (forgets the note and how the
        number sounds)
- GET  /api/v1/learning/lessons?status=all|proposed|approved|rejected -> [{"id","text","reason",
        "calls":[call ids],"status","source":"review|household","created_at","decided_at"}]
- POST /api/v1/learning/lessons {"text"} -> the household's own rule, approved at once (400 for a rule
        about transfers, permissions, security or the house, or past 20 approved rules)
- PUT  /api/v1/learning/lessons/{id} {"status":"approved|rejected|proposed","text"} (either or both);
        DELETE /api/v1/learning/lessons/{id}
- POST /api/v1/learning/review -> {"suggested":[lessons]}: reads the calls since the last review (at
        most 3 days) now; the engine also does this every night at review_time.
  Settings learn_callers, learn_lessons (bool) and review_time ("HH:MM") are in /api/settings.
- GET  /api/stats?days=30 -> {"per_day":[{"date","calls","messages","transfers"}],
        "avg_first_words_ms","avg_stt_ms","avg_llm_ms"}
- WS   /api/events -> pushes {"type":"call_started|turn|call_ended|message|security","data":{...}}
        (call_started/call_ended data = the call summary as in /api/calls, so ended_at and outcome
        are there on call_ended; the engine sends no "connected" event: the dashboard's own WS does)
        "security" (0.11.0+): data {"kind","person","call_id","caller","action","time"}, see
        "Security events" below.
- GET  /api/v1/updates -> the cached result of the last update check; NEVER contacts anything:
        {"checked_at": ISO|null, "ok": bool|null, "any_newer": bool,
         "components": [{"name": "engine"|"dashboard"|"whisper", "kind": "app"|"model",
                         "source": "github:olliemaller/nec-ai-attendant" | "huggingface:<repo>",
                         "installed": str|null, "latest": str|null, "newer": bool,
                         "url": str, "error": str|null}]}
        Before any check: {"checked_at": null, "ok": null, "any_newer": false, "components": []}.
        404 {"error"} when the engine runs without update checks.
- POST /api/v1/updates/check, body empty or {"dashboard_version": "1.2.3"} -> same shape, freshly
        checked. The ONLY call that reaches the internet: GitHub releases/latest for
        olliemaller/nec-ai-attendant and olliemaller/nec-ai-attendant-dashboard, plus (unless the
        engine's update_check_models is false) Hugging Face's revision of the Whisper model, each with a
        6 s timeout, no credentials, a generic user agent. "installed" for the dashboard is the
        dashboard_version the dashboard sends (null if it sends none). For models "installed"/"latest"
        are commit hashes. A component that couldn't be checked has "error" set and "newer" false;
        "ok" is false if any component has an error. Presses wait for a running check and get its
        result. Applying an update stays a manual deploy. 400 for a body that isn't an object or a
        dashboard_version that isn't a version.

- GET  /api/v1/voice -> {"enabled":true,"model","model_ok","model_error","threshold","margin","dial",
        "people":[{"person","extension","enrolled","enrolled_at","samples","consistency","pass_mark","pin_set","locked",
                   "phones":["house","outside"]}],  phones: which phones have a voiceprint (0.10.1+): the
                   main print's own kind of phone ("outside" when it was first made on the voice set-up
                   line, 0.11.1+; "house" otherwise and for prints from before 0.11.1) plus each extra
                   one, no duplicates, house first
        "enrolment": null | {"person","extension","dial","code","state":"waiting|in_call|done|failed|expired",
                             "done","total","expires_at"},
        "checks":[{"time","call_id","person","kind":"voice|pin|enrol","score","passed","detail"}]}
        404 {"error"} when voice ID is off (no database, or voice_id false).
        0.12.1+ also: "max_fails", "enrol_minutes", "rounds" (voice_challenge_rounds), "answer_start_within",
        "two_factor" (voice_two_factor), and per person "locks": {"voice": bool, "pin": bool} (which check is
        locked out this hour), "approve_on": the notify service that approves for them or null, and
        "recent_checks": their last 10 checks as in "checks" plus "round" (challenge round, 1-based; null for PINs,
        Denies and older rows) and "verified_by" (the call's, "" when unknown). Every check also has those two.
- DELETE /api/v1/voice/people/{person}/lockout (0.12.1+) -> {"ok"}: lets a locked-out person try their voice and
        PIN again now (the failures before it stop counting). Logged as security event "unlocked". 404 for someone
        not in the directory.
- GET  /api/v1/security?limit=50&before=<id>&kind=<kind>&person=<name> (0.12.1+) -> [{"id","time","kind","person",
        "call_id","caller","action"}], newest first, the same events as the WS "security" type (kept with the call
        log for retention_days). limit 1 to 500; before = an id from the previous page. 400 for an unknown kind.
- GET  /api/v1/approval/services (0.12.1+) -> {"services": ["mobile_app_sams_phone", ...]}: Home Assistant's
        notify.mobile_app_* services (names only), for picking each person's approval phone. 502 when HA has no
        token or doesn't answer.
- POST /api/v1/approval/test {"person"} (0.12.1+) -> {"result": "approved"|"denied"|"timeout"|"error"}: sends a
        harmless test request to that person's approval phone through the real path (same WebSocket wait, fresh
        nonce, titled "Test: phone approval") and waits up to approval_timeout for the tap. Nothing is unlocked or
        done whichever is tapped, and no security event is logged. 400 for someone not in the directory or without
        a phone in approval_notify; 409 while another test is waiting.
- POST /api/v1/voice/enrol {"person"} -> the enrolment above: the person then dials the attendant from
        their own house phone (or any house phone, typing "code"); 400 for someone not in the directory or
        when the model isn't installed. DELETE /api/v1/voice/enrol cancels it.
- DELETE /api/v1/voice/people/{person} -> {"ok"}: deletes every voiceprint (house, outside and calls), the
        samples learnt from their calls, and the PIN.
- PUT  /api/v1/voice/people/{person}/pin {"pin": "4 to 6 digits" | null} -> {"ok"}; stored as
        PBKDF2-SHA256, never returned.
        Voiceprints are 512 numbers from a CAM++ speaker-embedding model (sherpa-onnx, CPU); audio is
        never kept. A check on an outside call needs random challenge words AND a voice score at or
        over voice_threshold; house control also needs the PIN; voice_max_fails failures an hour lock
        that person's checks for the hour, and voice_daily_max_fails (6, 0.13.0+) in a day lock them until
        the dashboard unlocks them or the day passes. Allowlisted numbers and all other callers are counted
        apart, so a person can be locked for one and not the other ("locked" and "locks" are true for either).
        voice_two_factor (default ["house","messages","who_is_home"]) lists
        what needs a real voice match AND the PIN on the same call: a PIN standing in for a near-miss voice
        isn't enough for those, and messages need the PIN even from an allowlisted number. who_is_home
        (0.11.1+) covers look_up's who_is_home topic only: a PIN-only caller is asked to try the voice
        check again; other look_up topics are unchanged.
        0.12.0+ (and in /api/settings from 0.12.1): voice_answer_start_within (seconds, default 2.0, 0 = off) from the end
        of the prompt to the start of the answer, on top of voice_answer_within (3.5, also measured to the
        start); voice_challenge_rounds (default 2): rounds of fresh words, each must pass words, timing and
        voice; approval_notify {"Sam": "mobile_app_sams_phone"} (default {}), approval_required (false),
        approval_timeout (45): phone approval for what voice_two_factor lists, see "Phone approval" below.
        Each round and a Deny on the phone show in "checks" (a Deny as kind "voice", passed false, detail
        "denied on their phone").

- GET/PUT /api/settings also carries (PUT partial, every value checked, 400 {"error"} with a sentence otherwise):
        household, home_name, directory {"103": "Alex", ...}, operator_ext, internal_requires_directory,
        greeting, after_hours_greeting, recording_notice, pronunciations {"Word": "phonemes"},
        other_homes [{key, name, ha_url, agent_id?, announce_script?, announce_stages?}] (tokens are never
        part of settings; an ha_token_file outside the engine's homes folder is refused), voice_threshold, voice_max_fails, voice_enrol_minutes, voice_enrol_dial,
        voice_margin, voice_answer_within, pin_spoken,
        0.12.1+: voice_two_factor (a list from "house", "messages", "who_is_home"), voice_challenge_rounds (1 to 3),
        voice_answer_start_within (0 to 5 s, 0 = off), approval_notify ({person in the directory: "mobile_app_..."},
        a leading "notify." is dropped), approval_required (bool), approval_timeout (15 to 120 s);
        message_alerts (text, a person in approval_notify or "" = off, the default; see "Message alerts");
        do_not_disturb ([names from the directory], since 0.18.0): people outside callers can't be put through to; house
        phones, allowlisted numbers and verified household members still are. The dialplan must ask
        GET /ava/ring?uid=<call id>&ext=<extension> -> "ring"|"message" before it rings a phone for AVA.
        blocked_summary ("HH:MM", or "" = off, the default): the time of the daily summary of refused calls, sent
        to the person in message_alerts, so it needs one.
        A PUT that changes
        any of these or another voice ID setting (voice_threshold, voice_margin, voice_max_fails, voice_answer_within,
        pin_spoken), other_homes, llm_url or directory logs security event "settings_changed" with the setting names as its action (never the values).
        llm_url, llm_model, llm_slot, whisper_model (one of a fixed list; needs a restart), tts_speed,
        retention_days. Saved settings live in the engine's database and override the config file.
- GET  /api/status also has "restart_needed": [setting names that wait for a restart] and "updater": bool.
        "skills": null when Skills for AVA are off, else {"port", "ava_calls_open", "voice_and_pin":
        "off" | "connected" | "disconnected"}.
- GET  /api/v1/health -> {"parts": [{"key", "ok", "ms", "since"}]} (0.19.0+). key: "line", "ava", "speech", "llm",
        "home_assistant"; parts that aren't set up are left out. ms is null when not ok, since is null when ok.
- GET  /api/v1/homes -> [{key, name, ha_url, ..., "token_set": bool}] (tokens are never returned).
- PUT  /api/v1/homes/{key}/token {"token": "..."} | {"token": null} -> the list above; stored in the engine's
        data folder, mode 600. 404 for an unknown key.
- POST /api/v1/restart -> {"ok": true, "restarting": true}; 409 while a call is in progress.
- GET  /api/v1/updates/install -> {"state": "idle|queued|running|done|failed", "component", "version",
        "steps": [...], "message", "rolled_back"?}; 404 when the updater isn't installed.
- POST /api/v1/updates/install {"component": "engine"|"dashboard", "version": "1.2.3"} -> {"state": "queued"}.
        409 while another install is queued or running, or (engine) while a call is in progress. The root
        updater (updater.py, started by nec-ai-attendant-updater.path) downloads that GitHub release, checks
        it against the release's SHA256SUMS, backs up, installs, restarts and checks the new version
        answers; on any failure it puts the previous version back, service files included, and "message" says
        whether that one answers. An install still "running" after 46 minutes was cut off and is given as "failed".

- GET  /api/v1/test-call/scripts -> {name: {"title", "caller", "lines": [...]}}: ready-made test calls;
        "{person}" in a line is filled in with a person from the directory.
- POST /api/v1/test-call {"script": name} | {"lines": ["...", ...] (1 to 8, up to 200 characters each),
        "caller": "outside"|"allowlisted"|"internal", "extension"?, "person"?, "after_hours"?: bool}
        -> {"caller", "extension", "after_hours", "seconds",
            "lines": [{"said", "answered_after_ms"}],   (from the end of each line to the attendant's first sound)
            "replies": [{"caller", "reply", "path": "llm"|"fast: asked name"|"fast: put through",
                         "waited_ms", "stt_ms", "early_stt", "first_words_ms", "first_audio_ms",
                         "caller_waited_ms"}],
            "outcome": {"action", "target", "name", "caller_name"}, "flags", "transcript": [{"role", "text"}]}
        Runs the whole call path inside the engine: the lines are spoken with the attendant's voice into its
        own AudioSocket port, so Whisper, the LLM and the voice run as on a real call. Nothing is done: no
        transfer is dialled, no message saved, nothing announced in Home Assistant, no house control sent, and
        the call log, caller notes and learning are untouched. Takes about 10 s per line. 409 while a real call
        or another test call is in progress; 400 for bad lines.

Offline: during normal running nothing contacts Hugging Face or the internet (HF_HUB_OFFLINE,
TRANSFORMERS_OFFLINE, HF_HUB_DISABLE_TELEMETRY, DO_NOT_TRACK are set in code and in the service
env; models are only loaded from local files). The engine logs "offline: ok (local models: ...)"
at start.

## Home Assistant events (fired by the engine via HA REST, unchanged names)
event_type `nec_ai_attendant_call` (configurable: ha_event_type), data {"stage":
"answered|transfer|message|emergency|ended", "call_id","caller","caller_name","mode","target"
(the extension),"extension","target_name","contact" (the saved name, "" for none); message adds "for_person","callback_number","message";
emergency adds "said"; ended adds "outcome"}. No "transfer" is fired after the caller has hung up.
On an AVA call, "emergency" is fired at the next tool call after the words. If no tool call showed them,
even after an earlier one, one event comes from AVA's end-of-call report, before "ended", with
"call_over": true (false when the call was put through to someone). "said" is empty when a PIN could be
in the words: they hold digits, or (on an AVA call) a PIN was asked for.
The `announce` tool fires stage "announce" with "call_id","mode","caller_name","message","where" (a room
the caller named, or empty): an HA automation speaks "message" on the right speaker.

## Security events (0.11.0+)
Sent on the WS above as type "security" and fired on the HA bus as `nec_ai_attendant_call` with stage
"security" (the usual call fields plus these; "caller" is masked there too). Payload:
{"kind", "person", "call_id", "caller": "***123" (last 3 digits only, "" when withheld), "action",
"time": ISO 8601}. Never a PIN, the challenge words or the whole number. Kinds:
- `voice_failed`: a voice check failed (action "verify"). The older stage "voice_failed" event is still fired.
- `pin_failed`: a wrong or missing PIN (action "house", "messages", or "verify" for a PIN standing in for a
  near-miss voice).
- `lockout`: the failure that reached voice_max_fails this hour (or voice_daily_max_fails today), so that
  person's checks stop
  (action "voice" or "pin": which check is locked).
- `pin_fallback`: an AVA caller was confirmed by their PIN after a near-miss voice (action "verify"). A late
  answer (over voice_answer_start_within) gets no PIN fallback from 0.12.0.
- `house_control`: a house_control request sent to Home Assistant from an outside call (action = the
  request, up to 120 characters). House phones don't send it.
- `approval_denied` (0.12.0+): the person tapped Deny on the phone approval (action "house", "messages" or
  "who_is_home"). Counts as a failed voice check, so a `lockout` can follow.
- `approval_timeout` (0.12.0+): nobody answered the phone approval within approval_timeout (same actions).
- `unlocked` (0.12.1+): a lockout cleared from the dashboard (action "voice, pin"; no call, caller "").
- `settings_changed` (0.12.1+): a security setting changed through PUT /api/settings (action = the setting names;
  no person, call or caller).
Test calls send none. Example HA automation trigger: event_type `nec_ai_attendant_call`, event_data
`{stage: security}`, then `notify.mobile_app_...` with `{{ trigger.event.data.kind }}` and `.person`.

## Phone approval (0.12.0+)
For a person in approval_notify, an outside caller verified as them (voice, then PIN where needed) is asked to
approve anything in voice_two_factor on their phone before it runs. The engine:
1. opens HA's WebSocket API (`ha_url` + `/api/websocket`, the `ha_token_file` token, which must be an HA
   administrator's) and subscribes to `mobile_app_notification_action`;
2. calls `notify.<service>` with `{"title", "message", "data": {"actions": [{"action": "ATT_APPROVE_<nonce>",
   "title": "Approve"}, {"action": "ATT_DENY_<nonce>", "title": "Deny", "destructive": true}], "push":
   {"interruption-level": "time-sensitive"}}}`. nonce: 32 random hex characters, new for every request. The
   message holds the action, the caller's last 3 digits and the time;
3. waits up to approval_timeout for an event whose data.action is exactly one of those two names. Anything
   else (other notifications, an older request's nonce) is ignored; the first match ends the wait, so a
   nonce works once.
HA unreachable, a refused token or subscription, or a failed notify all count as no approval. The call
records verified_by with "+app" (e.g. "voice+pin+app"); an approval lasts for that action for the rest of
the call, and carries over an AVA handover. House phones and dashboard test calls are never asked.
AVA: the tool that needs approval returns {"speak": "I've sent a request to your phone...", "next"}; then
`approval_result` (or the same tool again) waits up to 15 s and returns the result, or {"status": "still
waiting for their phone"} to be called again.

## Message alerts (0.15.0 and later)
message_alerts names the person whose phone gets the messages for nobody with one of their own; "" is off. PUT
/api/settings refuses a name without an entry in approval_notify (as it is after that same PUT) with 400
`{"error": "message_alerts: Kim has no phone in approval_notify; add it there first, or use \"\" for off"}`, and the
config check stops on the same. Taking that person out of approval_notify later is allowed: GET /api/settings still
returns the name, those messages alert nobody, and people with their own phone still get theirs. So when
message_alerts isn't "" and isn't in approval_notify (ignoring case), the dashboard should say that it needs a phone.
Someone who isn't in the directory any more gets no alerts, even with a phone still in approval_notify.

With message_alerts set, a saved message (never one from a test call) also calls `notify.<service>` for the
approval_notify phone of the person it's for, or for the person in message_alerts when nobody it names has one:
`{"title": "Phone message for Alex" | "Phone message" | "Urgent phone message for Alex", "message": "Sam
(***000): <up to 100 characters>\nPress and hold to block the number.", "data": {"push": {"interruption-level":
"time-sensitive"} (urgent only), "actions": [{"action": "ATT_BLOCK_<nonce>", "title": "Block number",
"destructive": true}] (when it may be blocked)}}`. Urgent comes from the caller's own words, not from the model:
take_message has no field for it. An update of the message sends nothing more unless it has become urgent; that
is looked at once more when the call ends. In 24 hours: 3 urgent alerts per number and 10 from all strangers
together (then they are ordinary ones), and 30 ordinary ones from strangers, then one last "More phone messages"
to the person in message_alerts. House phones and allowlisted numbers are outside the two totals. All counts are
in memory and start again when the engine restarts. While any button is out (12 hours each) the engine keeps one
WebSocket subscription to `mobile_app_notification_action`, as above, and connects again when it drops. An event
whose data.action is exactly that name adds the number to the "block" list of /api/lists/block, once, and the
same phones get "Number blocked" or "Number not blocked". PUT /api/lists/block replaces the whole list, so a
dashboard page that read it before the tap and saves it afterwards takes the number off again: read the list
just before saving. The buttons are kept in memory only: after an engine restart they are ignored.

## Recording
Asterisk MixMonitor writes /var/spool/asterisk/monitor/attendant/<call_id>.wav; the engine
serves it via /api/calls/{id}/recording (path configurable). Greeting includes a short
"calls may be recorded" notice when record_calls is on.
