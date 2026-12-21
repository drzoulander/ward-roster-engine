# Ward Rostering Engine - Project Rules

## Core Architecture
- Python + Streamlit app (`roster_app.py`) using Google OR-Tools CP-SAT and `streamlit_gsheets`.
- Connected to Google Sheet: `"Ward Staff Profiles"`. Do NOT break or rename existing Google Sheet column headers.
- Password protected via `st.secrets["app_password"]`. Keep this intact.

## Non-Negotiable Rostering Rules
1. **Shift Ceilings (Hard):** Max 5 AM, 5 PM, 4 Night. Max 2 EN/Learner per shift.
2. **Shift Floors:** Min 4 AM, 4 PM, 3 Night (4 Night on weekends & Victorian Public Holidays).
3. **Shortage Priority:** Prefer filling AM shifts over PM shifts (AM shortfall penalty > PM shortfall penalty).
4. **EFT & Leave:**
   - Day shifts = 8 hrs; Night Pool shifts = 10 hrs.
   - **Approved Leave:** Hard block; proportionally reduces EFT target.
   - **PD Leave:** 1-for-1 shift deduction; counts as active work for max consecutive shifts & late-early turnarounds.
   - **Study Leave:** 1-for-1 shift deduction; does NOT count toward max consecutive shifts if on the edge of a block, but DOES count if sandwiched between shifts ("Sandwich Law").
5. **Fatigue & Transitions:**
   - 29-hour rest ban: AM/PM cannot be followed by Night the next day.
   - 48-hour ban: Night shifts cannot precede PD or Study Leave by 1 or 2 days.
   - `Prior_Consecutive_Days` supports negative numbers (`-1` = 1 day off before roster, forcing Day 0 off).
   - 2-day minimum rest is pseudo-hard (20,000 pts); EFT adherence is pseudo-hard (100,000 pts).
6. **Preferences & Rotation:**
   - Forward rotation (Start PM, End AM) balanced with Late-Early (1 free/fortnight, 40 pts for excess).
   - RDOs and W1/W2 Preferences (including day-only requests like `"Mon"`) use quadratic penalties for equitable distribution.
