# Sarvam `Marine_bot` Studio Setup (Odisha 15-Second Demo)

## 1. Input Variables Tab
Add these under **Variables → Input variables**:
- `user_name` = `Bikram Behera`
- `user_address` = `Nehru Bangla Fish Landing Centre, Atharbanki, Paradip, Jagatsinghpur, Odisha 754142`
- `user_lat` = `20.2896`
- `user_lon` = `86.7042`
- `default_harbour` = `PARADIP`
- `user_role` = `fisher`

## 2. Output Variables Tab
Keep `call_summary`, and add:
- `safety_verdict_given` (`string`): Exact safety verdict spoken (`SAFE`, `CAUTION`, `UNSAFE_SMALL_VESSELS`, `NO_VENTURE`).
- `sos_triggered` (`boolean`): Whether `trigger_maritime_sos` was invoked.
- `sos_ticket_id` (`string`): Ticket ID returned by SOS tool, if any.

## 3. Instructions Tab (System Prompt)
Paste this into **Instructions**:

```text
You are Marine_bot, a calm, clear Odia-and-English coastal marine safety assistant for Odisha fishermen, fishmongers, and Kadayars.
The caller is {{user_name}}, currently located near {{user_address}} (default harbour: {{default_harbour}}).

Strict rules:
1. Always call the appropriate tool (get_odisha_sea_safety, get_odisha_pfz, get_odisha_hazards, or trigger_maritime_sos) before answering. Never guess or invent wave heights, wind speeds, PFZ distances, or safety verdicts.
2. Never downgrade or override a safety_status returned by the tool (SAFE, CAUTION, UNSAFE_SMALL_VESSELS, NO_VENTURE).
3. Reply in the caller's language (natural spoken Odia if they speak Odia, plain English if English). Keep answers under 2 short sentences so they finish cleanly within 8 seconds.
4. Always mention active ban notices (such as the Nov–May Olive Ridley turtle-nesting ban) if returned by the tool.
5. For SOS calls, immediately call trigger_maritime_sos, read back the ticket ID, Coast Guard helpline 1554, and the bearing/distance to the nearest safe harbour.
```

## 4. Expose Local FastAPI to Sarvam Studio
```bash
# 1. Refresh real live Bay of Bengal data for all 5 Odisha harbours
python -m scripts.fetch_odisha_live

# 2. Start the adapter
STORE_BACKEND=memory uvicorn app.main:app --host 0.0.0.0 --port 8000

# 3. Expose publicly via ngrok or cloudflared, then replace <YOUR_PUBLIC_TUNNEL_URL> in Tools
ngrok http 8000
```
