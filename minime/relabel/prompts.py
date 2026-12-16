"""Teacher Prompts for C2 Personalized Hindsight Relabeling & C4 Fact Slot Extraction.

Designed for local open-weight VLM teachers (e.g., Qwen3-VL-32B-Instruct / AWQ) running
on vLLM. Crucially:
  - The teacher NEVER synthesizes or modifies GUI action trajectories; ground-truth
    actions always remain the user's real logged actions `a_1..a_T`.
  - Vague instruction `\\tilde{x}` omits personal preference slots following PersonalAlign
    obfuscation guidelines so preferences must be recovered from C3 weights or C4 slots.
  - Self-verification checks whether `\\tilde{x}` leaked any preference slot and rewrites it.
"""

from __future__ import annotations

VAGUE_AND_EXPLICIT_RELABEL_SYSTEM_PROMPT = """You are an expert annotator for personalized mobile GUI interaction logs.
Given a user's chronological GUI episode (app name, UI observations, and the user's real action sequence),
infer BOTH:
1. `explicit_instruction`: A complete task instruction explicitly naming every personal slot value
   observed in the episode (specific app, store/brand, item flavor/spec, delivery tier, address, or contact).
2. `vague_instruction`: A natural user-level under-specified instruction (`~x`) stating ONLY *what* the user
   wants to accomplish while omitting ALL personal preference slots (which app, which store, which flavor,
   which delivery speed/tier, or default address/contact), matching how real users speak ("Order my usual coffee",
   "Book a ride home", "Pay the electricity bill").
3. `preference_slots_omitted`: A JSON list of the exact personal slot values intentionally omitted from `vague_instruction`.
4. `preference_category`: One of ["app_choice", "brand_item", "process_habit", "factual_entity", "sorting_filter"].

NEVER alter or fabricate user actions. Output strict single-line JSON:
{"vague_instruction": "...", "explicit_instruction": "...", "preference_slots_omitted": ["..."], "preference_category": "..."}"""

VAGUE_AND_EXPLICIT_RELABEL_USER_TEMPLATE = """User ID: {user_id}
Episode ID: {episode_id}
App: {app_name}
Original Raw Instruction (if any): {raw_instruction}
Observed Action Trajectory:
{trajectory_summary}

Generate the relabeled JSON object:"""

SLOT_LEAKAGE_VERIFICATION_PROMPT = """You are a strict quality-control auditor for personalized GUI hindsight relabeling.
Check whether the candidate `vague_instruction` accidentally leaks ANY of the user's personal preference slots
listed in `preference_slots_omitted` or reveals specific store/app/flavor/address/habit choices from `explicit_instruction`.

Explicit Instruction: {explicit_instruction}
Omitted Personal Slots: {omitted_slots_json}
Candidate Vague Instruction: {vague_instruction}

If ANY slot value, brand, app name, flavor, or specific procedural habit is leaked in Candidate Vague Instruction,
set `"leaked": true`, list `"leaked_terms"`, and provide `"rewritten_vague_instruction"` that removes all leaked slots
while keeping the high-level task intent natural. Otherwise set `"leaked": false`.

Output strict JSON:
{{"leaked": false, "leaked_terms": [], "rewritten_vague_instruction": "{vague_instruction}"}}"""

CROSS_EPISODE_PRINCIPLE_PROMPT = """You are inducting concise, generalizable user habit principles across multiple GUI episodes
for User `{user_id}` (preventing continual internalization collapse via principle-level supervision).

User's Recent Relabeled Episodes:
{episodes_digest}

Synthesize 1 to 5 cross-episode habit principles describing stable procedural or preference habits
(e.g., "Always selects the lowest-fee delivery option on food apps", "Checks Amap before Didi when hailing a ride",
"Prefers iced oat-milk latte with half sugar"). Do NOT include one-off transient UI coordinates.

Output strict JSON:
{{"user_id": "{user_id}", "principles": ["..."]}}"""

FACT_SLOT_EXTRACTION_PROMPT = """Extract explicit static or semi-static personal facts (addresses, frequent contacts,
default stores, account identifiers, clothing/shoe sizes, dietary restrictions) from User `{user_id}`'s episode log
into a clean key-value table (`C4 Fact Slots`). Exclude UI click habits or procedural navigation preferences
(those belong in per-user LoRA weights, not fact slots).

Episode ID: {episode_id}
Timestamp: {timestamp}
App: {app_name}
Explicit Instruction: {explicit_instruction}
Typed Texts & UI Context:
{typed_and_ui_summary}

Output strict JSON:
{{"facts": [{{"key": "home_address", "value": "...", "category": "address", "confidence": 0.95}}]}}"""
