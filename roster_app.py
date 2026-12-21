import streamlit as st
import pandas as pd
import os
import re
import datetime
import holidays
import math
import io
from ortools.sat.python import cp_model
from streamlit_gsheets import GSheetsConnection

# ----------------------------------------
# 0. SCHEMA CONSTANTS & DATA HELPERS
# ----------------------------------------
BOOL_COLS = [
    "Night_Pool",
    "Allow_Fragmented_Shifts",
    "Entire_Roster_Leave",
    "Prefer_Not_In_Charge",
]

MISSING_COLUMN_DEFAULTS = {
    "ID": "",
    "Role": "RN",
    "EFT": 1.0,
    "Gender": "Female",
    "Night_Pool": False,
    "Prior_Consecutive_Days": 0,
    "Last_Shift_Type": "None",
    "Approved_Leave_Days": "",
    "Requested_RDOs": "",
    "Unavailable_DOW": "",
    "Allow_Fragmented_Shifts": False,
    "Entire_Roster_Leave": False,
    "Secondary_Role": "None",
    "Secondary_EFT": 0.0,
    "No_AM_DOW": "",
    "No_PM_DOW": "",
    "Preferred_Shift": "None",
    "PD_Leave_Days": "",
    "Study_Leave_Days": "",
    "External_Working_Days": "",
    "W1_Preferences": "",
    "W2_Preferences": "",
    "Prefer_Not_In_Charge": False,
}

# Tab 1: Edited every fortnight (ID & Role shown read-only for orientation)
FORTNIGHT_COLUMNS = [
    "ID",
    "Role",
    "Approved_Leave_Days",
    "PD_Leave_Days",
    "Study_Leave_Days",
    "Requested_RDOs",
    "W1_Preferences",
    "W2_Preferences",
    "Prior_Consecutive_Days",
    "Last_Shift_Type",
]

FORTNIGHT_EDITABLE_COLUMNS = [
    "Approved_Leave_Days",
    "PD_Leave_Days",
    "Study_Leave_Days",
    "Requested_RDOs",
    "W1_Preferences",
    "W2_Preferences",
    "Prior_Consecutive_Days",
    "Last_Shift_Type",
]

# Tab 2: Permanent staff profiles (ID & Role + remaining profile columns)
PROFILE_COLUMNS = [
    "ID",
    "Role",
    "EFT",
    "Gender",
    "Night_Pool",
    "Entire_Roster_Leave",
    "External_Working_Days",
    "Unavailable_DOW",
    "Secondary_Role",
    "Secondary_EFT",
    "Prefer_Not_In_Charge",
    "Allow_Fragmented_Shifts",
    "No_AM_DOW",
    "No_PM_DOW",
    "Preferred_Shift",
]

VALID_ROLES = {"ANUM", "RN (In Charge)", "RN", "EN/Learner"}
VALID_SHIFT_TYPES = {"none", "", "am", "pm", "night"}
FULL_WEEKDAYS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
}
WEEKDAY_TOKENS = FULL_WEEKDAYS | {
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun"
}

DAY_NUMBER_FIELDS = [
    ("Approved_Leave_Days", "Approved Leave"),
    ("PD_Leave_Days", "PD Leave"),
    ("Study_Leave_Days", "Study Leave"),
    ("External_Working_Days", "External/CNM Days"),
    ("Requested_RDOs", "RDOs"),
]


def make_boolean(val):
    if pd.isna(val):
        return False
    if isinstance(val, bool):
        return val
    val_str = str(val).strip().upper()
    if val_str in ["TRUE", "1", "1.0", "T", "YES", "Y"]:
        return True
    return False


def normalize_staff_df(df):
    """Ensure required columns exist and have clean dtypes without renaming/dropping sheet headers."""
    raw_df = df.copy()
    raw_df.columns = raw_df.columns.str.strip()

    for col, default_val in MISSING_COLUMN_DEFAULTS.items():
        if col not in raw_df.columns:
            raw_df[col] = default_val

    for col in BOOL_COLS:
        raw_df[col] = raw_df[col].apply(make_boolean).astype(bool)

    raw_df["EFT"] = pd.to_numeric(raw_df["EFT"], errors="coerce").fillna(1.0)
    raw_df["Secondary_EFT"] = pd.to_numeric(raw_df["Secondary_EFT"], errors="coerce").fillna(0.0)
    raw_df["Prior_Consecutive_Days"] = (
        pd.to_numeric(raw_df["Prior_Consecutive_Days"], errors="coerce").fillna(0).astype(int)
    )

    numeric_cols = {"EFT", "Secondary_EFT", "Prior_Consecutive_Days"}
    for col in raw_df.columns:
        if col not in BOOL_COLS and col not in numeric_cols:
            raw_df[col] = (
                raw_df[col]
                .astype(object)
                .fillna("")
                .astype(str)
                .str.replace(r"\.0$", "", regex=True)
                .replace({"nan": "", "None": "None"})
            )
            if col not in {"Last_Shift_Type", "Secondary_Role", "Preferred_Shift"}:
                raw_df[col] = raw_df[col].replace("None", "")

    return raw_df.reset_index(drop=True)


def merge_tab_edits(base_df, fortnight_state=None, profile_state=None):
    """Safely merge edits from Tab 1 (fortnight inputs) and Tab 2 (permanent profiles)
    into a single full-column DataFrame preserving exact original column order."""
    merged = base_df.copy().reset_index(drop=True)
    original_columns = list(merged.columns)
    fortnight_state = fortnight_state or {}
    profile_state = profile_state or {}

    # 1. Apply Tab 1 edits (fortnight-only columns, indexed against base_df)
    for row_idx_raw, changes in fortnight_state.get("edited_rows", {}).items():
        idx = int(row_idx_raw)
        if 0 <= idx < len(merged):
            for col, val in changes.items():
                if col in FORTNIGHT_EDITABLE_COLUMNS and col in merged.columns:
                    merged.at[idx, col] = val

    # 2. Apply Tab 2 cell edits (profile columns + any extra sheet columns, indexed against base_df)
    allowed_profile_cols = set(PROFILE_COLUMNS) | (
        set(original_columns) - set(FORTNIGHT_EDITABLE_COLUMNS)
    )
    for row_idx_raw, changes in profile_state.get("edited_rows", {}).items():
        idx = int(row_idx_raw)
        if 0 <= idx < len(merged):
            for col, val in changes.items():
                if col in allowed_profile_cols and col in merged.columns:
                    merged.at[idx, col] = val

    # 3. Apply Tab 2 row deletions AFTER both tabs' edits have matched original indices
    deleted_rows = [
        int(i) for i in profile_state.get("deleted_rows", []) if 0 <= int(i) < len(merged)
    ]
    if deleted_rows:
        merged = merged.drop(index=deleted_rows)

    # 4. Apply Tab 2 row additions with safe defaults for all columns (including Tab 1 columns)
    added_rows = profile_state.get("added_rows", [])
    if added_rows:
        new_records = []
        for new_row in added_rows:
            record = {col: MISSING_COLUMN_DEFAULTS.get(col, "") for col in original_columns}
            for col, val in new_row.items():
                if col in record and val is not None:
                    record[col] = val
            new_records.append(record)
        merged = pd.concat([merged, pd.DataFrame(new_records, columns=original_columns)], ignore_index=True)

    merged = normalize_staff_df(merged)
    return merged[original_columns]


def parse_unavailable_dow(raw_str, num_days, start_date):
    """Parse Unavailable_DOW / No_AM_DOW / No_PM_DOW entries into 0-indexed day sets.
    Supports three comma-separated formats (mix-and-match allowed):
      1. Specific day numbers 1..num_days (e.g. '8' for Monday of Week 2, or '1, 8, 12')
      2. Week-specific weekdays (e.g. 'W2 Mon', 'W2 Monday', 'Week 2 Monday')
      3. Recurring weekdays across all weeks (e.g. 'Monday', 'Mon', 'Tuesday, Thu')
    Returns (blocked_day_indices: set[int], errors: list[str])."""
    if pd.isna(raw_str):
        return set(), []
    val_str = str(raw_str).strip()
    if not val_str or val_str.lower() == "nan":
        return set(), []

    blocked = set()
    errors = []
    max_weeks = math.ceil(num_days / 7)

    for raw_tok in val_str.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue

        # Format 1: Day number (1..num_days)
        if re.fullmatch(r"-?\d+", tok):
            day_num = int(tok)
            if 1 <= day_num <= num_days:
                blocked.add(day_num - 1)
            else:
                errors.append(
                    f"Day {day_num} is outside the {num_days}-day roster (must be between 1 and {num_days})."
                )
            continue

        # Format 2: Week-specific weekday (e.g. 'W2 Mon', 'W2 Monday', 'Week 2 Mon')
        week_match = re.fullmatch(r"(?:w|week\s*)(\d+)\s+([a-zA-Z]+)", tok, flags=re.IGNORECASE)
        if week_match:
            week_num = int(week_match.group(1))
            day_tok = week_match.group(2).lower()
            if week_num < 1 or week_num > max_weeks:
                errors.append(
                    f"Week {week_num} in '{tok}' is outside the {num_days}-day roster (use W1–W{max_weeks})."
                )
                continue
            if day_tok not in WEEKDAY_TOKENS:
                errors.append(
                    f"'{tok}' has unrecognized weekday '{week_match.group(2)}' (use e.g. 'W2 Mon' or 'W2 Monday')."
                )
                continue
            abbrev = day_tok[:3]
            for d in range((week_num - 1) * 7, min(week_num * 7, num_days)):
                if (start_date + datetime.timedelta(days=d)).strftime("%a").lower() == abbrev:
                    blocked.add(d)
                    break
            continue

        # Format 3: Recurring weekday name or abbreviation (e.g. 'Monday' or 'Mon')
        low = tok.lower()
        if low in WEEKDAY_TOKENS:
            abbrev = low[:3]
            for d in range(num_days):
                if (start_date + datetime.timedelta(days=d)).strftime("%a").lower() == abbrev:
                    blocked.add(d)
            continue

        errors.append(
            f"'{tok}' is not recognized. Use day numbers 1–{num_days} (e.g. '8' for Week 2 Mon), "
            f"week-specific weekdays (e.g. 'W2 Mon'), or recurring weekdays (e.g. 'Monday' or 'Mon')."
        )

    return blocked, errors


def validate_roster_inputs(df, num_days, start_date):
    """Pre-flight validation before running the CP-SAT solver.
    Returns (errors, warnings) where errors are blocking typos/invalid entries
    and warnings are non-blocking clinical heads-ups."""
    errors = []
    warnings = []

    if df is None or len(df) == 0:
        errors.append("No staff rows found. Please add staff members in the Permanent Staff Profiles tab.")
        return errors, warnings

    seen_ids = {}

    for idx, row in df.iterrows():
        raw_id = str(row.get("ID", "")).strip()
        staff_label = raw_id if raw_id and raw_id.lower() != "nan" else f"Row {idx + 1}"

        # 1. Staff ID check
        if not raw_id or raw_id.lower() == "nan":
            errors.append(
                f"**Row {idx + 1} (ID)**: Missing Staff ID. Please enter an ID in the Permanent Staff Profiles tab."
            )
        else:
            if raw_id in seen_ids:
                warnings.append(
                    f"**{raw_id}**: Duplicate Staff ID (also appears on row {seen_ids[raw_id] + 1})."
                )
            else:
                seen_ids[raw_id] = idx

        # 2. Role check
        role = str(row.get("Role", "")).strip()
        if role not in VALID_ROLES:
            errors.append(
                f"**{staff_label} — Role**: '{role}' is not recognized. Use one of: ANUM, RN (In Charge), RN, EN/Learner."
            )

        # 3. EFT & Secondary Role/EFT checks
        entire_leave = make_boolean(row.get("Entire_Roster_Leave", False))
        eft_val = pd.to_numeric(row.get("EFT", None), errors="coerce")
        sec_eft_val = pd.to_numeric(row.get("Secondary_EFT", 0.0), errors="coerce")
        sec_role = str(row.get("Secondary_Role", "None")).strip()

        if not entire_leave:
            if pd.isna(eft_val) or eft_val <= 0 or eft_val > 1.0:
                errors.append(
                    f"**{staff_label} — EFT**: '{row.get('EFT')}' must be a number between 0.1 and 1.0."
                )

        if pd.isna(sec_eft_val) or sec_eft_val < 0 or sec_eft_val > 1.0:
            errors.append(
                f"**{staff_label} — Secondary EFT**: '{row.get('Secondary_EFT')}' must be between 0.0 and 1.0."
            )

        if not pd.isna(eft_val) and not pd.isna(sec_eft_val) and (eft_val + sec_eft_val) > 1.0001:
            warnings.append(
                f"**{staff_label} — EFT**: Combined Primary + Secondary EFT ({eft_val:.2f} + {sec_eft_val:.2f} = {eft_val + sec_eft_val:.2f}) exceeds 1.0."
            )

        if sec_role not in (VALID_ROLES | {"None", ""}):
            errors.append(
                f"**{staff_label} — Secondary Role**: '{sec_role}' is not recognized. Use None, ANUM, RN (In Charge), RN, or EN/Learner."
            )
        elif sec_role not in {"None", ""} and (pd.isna(sec_eft_val) or sec_eft_val == 0):
            warnings.append(
                f"**{staff_label} — Secondary Role**: Secondary Role is '{sec_role}' but Secondary EFT is 0.0 (secondary role will not be scheduled)."
            )
        elif sec_role in {"None", ""} and not pd.isna(sec_eft_val) and sec_eft_val > 0:
            warnings.append(
                f"**{staff_label} — Secondary EFT**: Secondary EFT is {sec_eft_val:.1f} but Secondary Role is 'None' (secondary EFT will be ignored)."
            )

        # 4. Prior Consecutive Days & Last Shift Type
        prior_raw = row.get("Prior_Consecutive_Days", 0)
        prior_num = pd.to_numeric(prior_raw, errors="coerce")
        if pd.isna(prior_num) or float(prior_num) != int(prior_num) or int(prior_num) < -14 or int(prior_num) > 14:
            errors.append(
                f"**{staff_label} — Prior Consecutive Days**: '{prior_raw}' must be a whole number between -14 and 14."
            )
            prior_int = 0
        else:
            prior_int = int(prior_num)

        last_shift = str(row.get("Last_Shift_Type", "None")).strip()
        if last_shift.lower() not in VALID_SHIFT_TYPES:
            errors.append(
                f"**{staff_label} — Last Shift Type**: '{last_shift}' is not valid. Choose None, AM, PM, or Night."
            )
        else:
            if prior_int > 0 and last_shift.lower() in {"none", ""}:
                warnings.append(
                    f"**{staff_label} — Handover**: Prior Consecutive Days is {prior_int}, but Last Shift Type is 'None'. Double-check if AM, PM, or Night should be selected."
                )
            elif prior_int <= 0 and last_shift.lower() in {"am", "pm", "night"}:
                warnings.append(
                    f"**{staff_label} — Handover**: Last Shift Type is '{last_shift}' while Prior Consecutive Days is {prior_int}. Note: Last Shift Type still enforces Day 1 transition rest bans."
                )

        # 5. Day-number fields (comma-separated integers 1..num_days)
        parsed_day_sets = {}
        for col_name, col_label in DAY_NUMBER_FIELDS:
            raw_val = row.get(col_name, "")
            if pd.isna(raw_val):
                parsed_day_sets[col_name] = set()
                continue
            val_str = str(raw_val).strip()
            if not val_str or val_str.lower() == "nan":
                parsed_day_sets[col_name] = set()
                continue

            tokens = val_str.split(",")
            seen_days = set()
            valid_days_for_col = set()
            for tok in tokens:
                clean_tok = tok.strip()
                if clean_tok == "":
                    errors.append(
                        f"**{staff_label} — {col_label}**: Extra or trailing comma in '{val_str}'. Remove stray commas so days are not ignored."
                    )
                    continue
                if not re.fullmatch(r"-?\d+", clean_tok):
                    errors.append(
                        f"**{staff_label} — {col_label}**: '{clean_tok}' is not a valid day number. Enter comma-separated numbers from 1 to {num_days} (e.g. '1, 2, 3')."
                    )
                    continue
                day_num = int(clean_tok)
                if day_num < 1 or day_num > num_days:
                    errors.append(
                        f"**{staff_label} — {col_label}**: Day {day_num} is outside the {num_days}-day roster (must be between 1 and {num_days})."
                    )
                    continue
                if day_num in seen_days:
                    msg = f"**{staff_label} — {col_label}**: Day {day_num} is listed more than once."
                    if col_name == "Approved_Leave_Days":
                        errors.append(msg + " Duplicate leave days distort EFT calculations — please remove the duplicate.")
                    else:
                        warnings.append(msg)
                seen_days.add(day_num)
                valid_days_for_col.add(day_num)
            parsed_day_sets[col_name] = valid_days_for_col

        # Check overlapping leave / external days that could double-deduct EFT
        leave_pairs = [
            ("Approved_Leave_Days", "Approved Leave", "PD_Leave_Days", "PD Leave"),
            ("Approved_Leave_Days", "Approved Leave", "Study_Leave_Days", "Study Leave"),
            ("PD_Leave_Days", "PD Leave", "Study_Leave_Days", "Study Leave"),
            ("Approved_Leave_Days", "Approved Leave", "External_Working_Days", "External/CNM Days"),
        ]
        for col_a, lbl_a, col_b, lbl_b in leave_pairs:
            overlap = sorted(parsed_day_sets.get(col_a, set()) & parsed_day_sets.get(col_b, set()))
            if overlap:
                days_txt = ", ".join(f"Day {d}" for d in overlap)
                warnings.append(
                    f"**{staff_label}**: {days_txt} appears in both {lbl_a} and {lbl_b}. Overlapping leave entries may double-deduct shifts from EFT."
                )

        # 6. W1 / W2 Preferences (e.g., "Mon AM, Wed" or "Fri Night")
        is_night_pool = make_boolean(row.get("Night_Pool", False))
        for pref_col, pref_label in [("W1_Preferences", "W1 Prefs"), ("W2_Preferences", "W2 Prefs")]:
            raw_pref = row.get(pref_col, "")
            if pd.isna(raw_pref):
                continue
            pref_str = str(raw_pref).strip()
            if not pref_str or pref_str.lower() == "nan":
                continue

            for entry in pref_str.split(","):
                clean_entry = entry.strip()
                if not clean_entry:
                    continue
                parts = clean_entry.split()
                day_tok = parts[0].lower()
                if day_tok not in WEEKDAY_TOKENS:
                    errors.append(
                        f"**{staff_label} — {pref_label}**: '{clean_entry}' does not start with a valid weekday (examples: 'Mon AM', 'Tue PM', 'Fri Night', or 'Wed')."
                    )
                    continue
                if len(parts) == 2:
                    shift_tok = parts[1].lower()
                    if shift_tok not in {"am", "pm", "night"}:
                        errors.append(
                            f"**{staff_label} — {pref_label}**: '{clean_entry}' has unrecognized shift '{parts[1]}'. Use AM, PM, Night, or leave blank for any shift."
                        )
                    else:
                        if is_night_pool and shift_tok in {"am", "pm"}:
                            warnings.append(
                                f"**{staff_label} — {pref_label}**: Requested '{clean_entry}', but this staff member is in the Night Pool."
                            )
                        elif not is_night_pool and shift_tok == "night":
                            warnings.append(
                                f"**{staff_label} — {pref_label}**: Requested '{clean_entry}', but this staff member is not in the Night Pool."
                            )
                elif len(parts) > 2:
                    errors.append(
                        f"**{staff_label} — {pref_label}**: '{clean_entry}' has extra words. Separate multiple preferences with commas (e.g. 'Mon AM, Tue PM')."
                    )

        # 7. Unavailable / DOW fields (accepts day numbers 1..num_days, 'W2 Mon', or recurring weekdays)
        for dow_col, dow_label in [
            ("Unavailable_DOW", "Unavailable Days"),
            ("No_AM_DOW", "No AM Days"),
            ("No_PM_DOW", "No PM Days"),
        ]:
            _, dow_errs = parse_unavailable_dow(row.get(dow_col, ""), num_days, start_date)
            for err_msg in dow_errs:
                errors.append(f"**{staff_label} — {dow_label}**: {err_msg}")

    return errors, warnings


# ----------------------------------------
# 1. INITIALIZE MOCK DATA
# ----------------------------------------
def load_initial_staff():
    staff_data = []
    for i in range(1, 38):
        if i <= 7: role = "ANUM"
        elif i <= 25: role = "RN (In Charge)"
        elif i <= 29: role = "RN"
        else: role = "EN/Learner"
        
        staff_data.append({
            "ID": f"Staff_{i:02d}", "Role": role, "EFT": 1.0,
            "Gender": "Female" if i % 3 != 0 else "Male",
            "Night_Pool": True if i >= 32 else False,
            "Prior_Consecutive_Days": 0, "Last_Shift_Type": "None",
            "Approved_Leave_Days": "", "Requested_RDOs": "", "Unavailable_DOW": "", 
            "Allow_Fragmented_Shifts": False, "Entire_Roster_Leave": False,
            "Secondary_Role": "None", "Secondary_EFT": 0.0,
            "No_AM_DOW": "", "No_PM_DOW": "", "Preferred_Shift": "None",
            "PD_Leave_Days": "", "Study_Leave_Days": "", "External_Working_Days": "",
            "W1_Preferences": "", "W2_Preferences": "", "Prefer_Not_In_Charge": False
        })
    return pd.DataFrame(staff_data)

# ----------------------------------------
# 2. THE SOLVER ENGINE 
# ----------------------------------------
def solve_roster(df, num_days, start_date, debug_flags):
    df = df.reset_index(drop=True)
    model = cp_model.CpModel()
    
    num_staff = len(df)
    all_staff = range(num_staff)
    all_days = range(num_days)
    shift_names = ["AM", "PM", "Night"]
    
    def parse_days(day_string):
        if pd.isna(day_string) or day_string.strip() == "" or day_string.strip() == "nan": return []
        try: return [int(x.strip()) - 1 for x in day_string.split(",")]
        except ValueError: return []
        
    def get_pref_requests(w1_str, w2_str):
        reqs = []
        shift_map = {"am": 0, "pm": 1, "night": 2}
        for w_idx, p_str in [(0, str(w1_str).lower()), (1, str(w2_str).lower())]:
            if not p_str or p_str == 'nan': continue
            for req in [x.strip() for x in p_str.split(",")]:
                parts = req.split()
                if len(parts) >= 1:
                    day_abbrev = parts[0][:3].lower()
                    shift_val = parts[1].lower() if len(parts) >= 2 else "any"
                    if shift_val in shift_map or shift_val == "any":
                        for d in range(w_idx * 7, (w_idx + 1) * 7):
                            if d < num_days:
                                curr_date = start_date + datetime.timedelta(days=d)
                                if curr_date.strftime("%a").lower() == day_abbrev:
                                    mapped_shift = shift_map[shift_val] if shift_val in shift_map else "any"
                                    reqs.append((d, mapped_shift))
                                    break
        return reqs
    
    roster = {}
    role_primary = {}
    role_secondary = {}
    
    for n in all_staff:
        has_secondary = df.iloc[n]["Secondary_Role"] != "None" and df.iloc[n]["Secondary_EFT"] > 0
        for d in all_days:
            for s in range(3):
                roster[(n, d, s)] = model.NewBoolVar(f'staff_{n}_day_{d}_shift_{s}')
                role_primary[(n, d, s)] = model.NewBoolVar(f'prim_{n}_{d}_{s}')
                
                if has_secondary:
                    role_secondary[(n, d, s)] = model.NewBoolVar(f'sec_{n}_{d}_{s}')
                    model.Add(roster[(n, d, s)] == role_primary[(n, d, s)] + role_secondary[(n, d, s)])
                else:
                    model.Add(roster[(n, d, s)] == role_primary[(n, d, s)])
                    
    for n in all_staff:
        for d in all_days:
            model.AddAtMostOne(roster[(n, d, s)] for s in range(3))
            
    females = df.index[df['Gender'] == 'Female'].tolist()

    end_date = start_date + datetime.timedelta(days=num_days)
    vic_holidays = holidays.AU(subdiv='VIC', years=[start_date.year, end_date.year])
    
    allow_ceiling_overflow = bool(debug_flags.get("allow_ceiling_overflow", False))
    relax_floor_limits = bool(debug_flags.get("relax_floor_limits") or debug_flags.get("ignore_coverage"))
    relax_en_cap = bool(debug_flags.get("relax_en_cap", False))
    relax_night_pool = bool(debug_flags.get("relax_night_pool") or debug_flags.get("ignore_night_pool"))
    relax_leave = bool(debug_flags.get("relax_leave") or debug_flags.get("ignore_leave"))
    relax_fatigue = bool(debug_flags.get("relax_fatigue") or debug_flags.get("ignore_fatigue"))
    relax_eft = bool(debug_flags.get("relax_eft") or debug_flags.get("ignore_eft"))
    ignore_leadership = bool(debug_flags.get("ignore_leadership", False))

    am_cap = 6 if allow_ceiling_overflow else 5
    pm_cap = 6 if allow_ceiling_overflow else 5
    night_cap = 5 if allow_ceiling_overflow else 4

    staffing_level_penalties = []
    leadership_penalties = []
    critical_penalties = []
    soft_fatigue_penalties = []
    iso_off_records = []
    iso_on_records = []
    leave_override_records = []
    cross_pool_records = []
    fatigue_override_records = []

    for d in all_days:
        current_date = start_date + datetime.timedelta(days=d)
        is_weekend = current_date.weekday() >= 5
        is_monday = current_date.weekday() == 0
        is_friday = current_date.weekday() == 4
        is_pub_hol = current_date in vic_holidays
        target_night = 4 if (is_weekend or is_pub_hol) else 3
        
        am_sum = sum(roster[(n, d, 0)] for n in all_staff)
        pm_sum = sum(roster[(n, d, 1)] for n in all_staff)
        night_sum = sum(roster[(n, d, 2)] for n in all_staff)
        
        model.Add(am_sum <= am_cap)
        model.Add(pm_sum <= pm_cap)
        model.Add(night_sum <= night_cap)
        
        # --- UPGRADED: AM SHIFT PREFERENCE DURING SHORTAGES + SURGICAL OVERFLOW ---
        # Track missing shifts relative to standard ideal (5 AM, 5 PM, 4 Night)
        missing_am = model.NewIntVar(0, 5, f'missing_am_d{d}')
        if allow_ceiling_overflow:
            model.Add(missing_am >= 5 - am_sum)
            overflow_am = model.NewIntVar(0, 1, f'overflow_am_d{d}')
            model.Add(overflow_am >= am_sum - 5)
            critical_penalties.append(overflow_am * 12000)
        else:
            model.Add(missing_am == 5 - am_sum)
        staffing_level_penalties.append(missing_am * (550 if (is_weekend or is_monday or is_pub_hol) else 250))
            
        missing_pm = model.NewIntVar(0, 5, f'missing_pm_d{d}')
        if allow_ceiling_overflow:
            model.Add(missing_pm >= 5 - pm_sum)
            overflow_pm = model.NewIntVar(0, 1, f'overflow_pm_d{d}')
            model.Add(overflow_pm >= pm_sum - 5)
            critical_penalties.append(overflow_pm * 12000)
            both_day_overflow = model.NewBoolVar(f'both_day_overflow_d{d}')
            model.Add(overflow_am + overflow_pm - 1 <= both_day_overflow)
            staffing_level_penalties.append(both_day_overflow * 300)
        else:
            model.Add(missing_pm == 5 - pm_sum)
        staffing_level_penalties.append(missing_pm * (500 if (is_weekend or is_friday or is_pub_hol) else 200))
            
        missing_night = model.NewIntVar(0, 4, f'missing_night_d{d}')
        if allow_ceiling_overflow:
            model.Add(missing_night >= 4 - night_sum)
            overflow_night = model.NewIntVar(0, 1, f'overflow_night_d{d}')
            model.Add(overflow_night >= night_sum - 4)
            critical_penalties.append(overflow_night * 12000)
        else:
            model.Add(missing_night == 4 - night_sum)
        staffing_level_penalties.append(missing_night * (500 if (is_weekend or is_pub_hol) else 200))
        
        if not relax_floor_limits:
            model.Add(am_sum >= 4)
            model.Add(pm_sum >= 4)
            model.Add(night_sum >= target_night)
        else:
            # Surgical floor relaxation: escalating quadratic penalties prevent 0/1-staff shifts
            # while staying below 2-day rest (20,000) and EFT (100,000) for a 1-person dip
            below_am = model.NewIntVar(0, 4, f'below_am_d{d}')
            model.Add(below_am >= 4 - am_sum)
            below_am_sq = model.NewIntVar(0, 16, f'below_am_sq_d{d}')
            model.AddMultiplicationEquality(below_am_sq, [below_am, below_am])
            critical_penalties.append(below_am * 5500 + below_am_sq * 8000)

            below_pm = model.NewIntVar(0, 4, f'below_pm_d{d}')
            model.Add(below_pm >= 4 - pm_sum)
            below_pm_sq = model.NewIntVar(0, 16, f'below_pm_sq_d{d}')
            model.AddMultiplicationEquality(below_pm_sq, [below_pm, below_pm])
            critical_penalties.append(below_pm * 5000 + below_pm_sq * 8000)

            below_night = model.NewIntVar(0, target_night, f'below_night_d{d}')
            model.Add(below_night >= target_night - night_sum)
            below_night_sq = model.NewIntVar(0, target_night * target_night, f'below_night_sq_d{d}')
            model.AddMultiplicationEquality(below_night_sq, [below_night, below_night])
            critical_penalties.append(below_night * 5200 + below_night_sq * 8000)
        # ------------------------------------------------------
            
        for s in range(3):
            en_count = sum(roster[(n, d, s)] for n in all_staff if df.iloc[n]["Role"] == "EN/Learner")
            if not relax_en_cap:
                model.Add(en_count <= 2)
            else:
                excess_en = model.NewIntVar(0, 6, f'excess_en_d{d}_s{s}')
                model.Add(excess_en >= en_count - 2)
                critical_penalties.append(excess_en * 10000)
            
    is_leader = {}
    for d in all_days:
        for s in range(3):
            shift_leader_vars = []
            shift_active = model.NewBoolVar(f'shift_active_{d}_{s}')
            
            total_staff_working = sum(roster[(n, d, s)] for n in all_staff)
            model.Add(total_staff_working > 0).OnlyEnforceIf(shift_active)
            model.Add(total_staff_working == 0).OnlyEnforceIf(shift_active.Not())
            
            if not ignore_leadership:
                females_on_shift = sum(roster[(n, d, s)] for n in females if (n, d, s) in roster)
                missing_female = model.NewIntVar(0, 1, f'missing_fem_d{d}_s{s}')
                model.Add(females_on_shift + missing_female >= 1)
                leadership_penalties.append(missing_female * 30)
            
            anum_sum = sum(role_primary[(n, d, s)] for n in all_staff if df.iloc[n]["Role"] == "ANUM") + sum(role_secondary[(n, d, s)] for n in all_staff if df.iloc[n]["Secondary_Role"] == "ANUM")
            rn_in_charge_sum = sum(role_primary[(n, d, s)] for n in all_staff if df.iloc[n]["Role"] == "RN (In Charge)") + sum(role_secondary[(n, d, s)] for n in all_staff if df.iloc[n]["Secondary_Role"] == "RN (In Charge)")
            
            if not ignore_leadership:
                total_anums_on_shift = sum(roster[(n, d, s)] for n in all_staff if df.iloc[n]["Role"] == "ANUM")
                excess_anum = model.NewIntVar(0, 10, f'excess_anum_d{d}_s{s}')
                model.Add(total_anums_on_shift - 1 <= excess_anum)
                leadership_penalties.append(excess_anum * 800)
                
                missing_anum = model.NewIntVar(0, 1, f'missing_anum_d{d}_s{s}')
                model.Add(missing_anum >= 1 - anum_sum)
                leadership_penalties.append(missing_anum * 40)
                
                missing_any_leader = model.NewIntVar(0, 2, f'missing_any_leader_d{d}_s{s}')
                model.Add(missing_any_leader >= 2 - (anum_sum + rn_in_charge_sum))
                leadership_penalties.append(missing_any_leader * 80)

            for n in all_staff:
                is_ldr = model.NewBoolVar(f'is_leader_{n}_{d}_{s}')
                is_leader[(n, d, s)] = is_ldr
                
                is_prim_ldr = 1 if df.iloc[n]["Role"] in ["ANUM", "RN (In Charge)"] else 0
                is_sec_ldr = 1 if df.iloc[n]["Secondary_Role"] in ["ANUM", "RN (In Charge)"] else 0
                
                can_be_leader = model.NewBoolVar(f'can_be_leader_{n}_{d}_{s}')
                if is_prim_ldr and is_sec_ldr:
                    model.Add(can_be_leader == roster[(n, d, s)])
                elif is_prim_ldr:
                    model.Add(can_be_leader == role_primary[(n, d, s)])
                elif is_sec_ldr:
                    model.Add(can_be_leader == role_secondary[(n, d, s)])
                else:
                    model.Add(can_be_leader == 0)
                    
                model.Add(is_ldr <= can_be_leader)
                shift_leader_vars.append(is_ldr)
                
                if not ignore_leadership:
                    if is_prim_ldr or is_sec_ldr:
                        role_str = df.iloc[n]["Role"]
                        sec_str = df.iloc[n]["Secondary_Role"]
                        if role_str != "ANUM" and sec_str != "ANUM":
                            if df.iloc[n].get("Prefer_Not_In_Charge", False):
                                leadership_penalties.append(is_ldr * 50)
                            else:
                                leadership_penalties.append(is_ldr * 10)
                                
            no_leader = model.NewBoolVar(f'no_leader_{d}_{s}')
            model.Add(sum(shift_leader_vars) + no_leader == 1).OnlyEnforceIf(shift_active)
            model.Add(sum(shift_leader_vars) == 0).OnlyEnforceIf(shift_active.Not())
            
            if not ignore_leadership:
                leadership_penalties.append(no_leader * 1000)

    if not ignore_leadership:
        for n in all_staff:
            if df.iloc[n].get("Prefer_Not_In_Charge", False):
                leader_count = sum(is_leader[(n, d, s)] for d in all_days for s in range(3))
                excess_leader = model.NewIntVar(0, 14, f'excess_leader_{n}')
                model.Add(leader_count - 1 <= excess_leader)
                leadership_penalties.append(excess_leader * 200)
            
    for n in all_staff:
        is_night_pool = df.iloc[n]["Night_Pool"]
        for d in all_days:
            if not relax_night_pool:
                if is_night_pool:
                    model.Add(roster[(n, d, 0)] == 0)
                    model.Add(roster[(n, d, 1)] == 0)
                else:
                    model.Add(roster[(n, d, 2)] == 0)
            else:
                # Surgical cross-pool relaxation: heavily penalize cross-pool shifts so only minimum needed occur
                if is_night_pool:
                    critical_penalties.append(roster[(n, d, 0)] * 8000)
                    critical_penalties.append(roster[(n, d, 1)] * 8000)
                    cross_pool_records.append((n, d, 0, roster[(n, d, 0)]))
                    cross_pool_records.append((n, d, 1, roster[(n, d, 1)]))
                else:
                    critical_penalties.append(roster[(n, d, 2)] * 8000)
                    cross_pool_records.append((n, d, 2, roster[(n, d, 2)]))

    for n in all_staff:
        leave_str = str(df.iloc[n]["Approved_Leave_Days"])
        pd_days_set = set(parse_days(str(df.iloc[n].get("PD_Leave_Days", ""))))
        study_days_set = set(parse_days(str(df.iloc[n].get("Study_Leave_Days", ""))))
        ext_days_set = set(parse_days(str(df.iloc[n].get("External_Working_Days", ""))))
        
        unavailable_days = set(parse_days(leave_str)) | study_days_set | pd_days_set | ext_days_set

        dow_days, _ = parse_unavailable_dow(df.iloc[n]["Unavailable_DOW"], num_days, start_date)

        all_blocked_days = {d for d in (unavailable_days | dow_days) if 0 <= d < num_days}
        if not relax_leave:
            for d in all_blocked_days:
                for s in range(3):
                    if (n, d, s) in roster:
                        model.Add(roster[(n, d, s)] == 0)
        else:
            # Surgical leave relaxation: massive penalty (60,000) so leave is only broken if unavoidable
            for d in all_blocked_days:
                for s in range(3):
                    if (n, d, s) in roster:
                        critical_penalties.append(roster[(n, d, s)] * 60000)
                        leave_override_records.append((n, d, s, roster[(n, d, s)]))

    for n in all_staff:
        is_fully_absent = df.iloc[n].get("Entire_Roster_Leave", False)
        has_secondary = df.iloc[n]["Secondary_Role"] != "None" and df.iloc[n]["Secondary_EFT"] > 0
        
        valid_leave_list = parse_days(str(df.iloc[n]["Approved_Leave_Days"]))
        study_days_set = set(parse_days(str(df.iloc[n].get("Study_Leave_Days", ""))))
        pd_days_set = set(parse_days(str(df.iloc[n].get("PD_Leave_Days", ""))))
        
        if is_fully_absent:
            final_shift_target = 0
            for d in range(num_days):
                for s in range(3):
                    if (n, d, s) in roster: model.Add(roster[(n, d, s)] == 0)
        else:
            primary_eft = df.iloc[n]["EFT"]
            secondary_eft = df.iloc[n]["Secondary_EFT"] if has_secondary else 0.0
            total_eft = primary_eft + secondary_eft
            is_night_pool = df.iloc[n]["Night_Pool"]
            shift_length = 10.0 if is_night_pool else 8.0
            
            base_shifts_raw = (total_eft * 80.0 * (num_days / 14.0)) / shift_length
            base_shifts_rounded = math.ceil(base_shifts_raw)
            
            valid_leave_days = len([d for d in valid_leave_list if 0 <= d < num_days])
            fraction_present = max(0.0, (num_days - valid_leave_days) / num_days)
            
            clinical_shifts_after_leave = int(math.floor(base_shifts_rounded * fraction_present + 0.5))
            
            study_count = len([d for d in study_days_set if 0 <= d < num_days])
            pd_count = len([d for d in pd_days_set if 0 <= d < num_days])
            final_shift_target = max(0, clinical_shifts_after_leave - pd_count - study_count)
            
            if has_secondary:
                sec_base_raw = (secondary_eft * 80.0 * (num_days / 14.0)) / shift_length
                sec_shifts_after_leave = int(math.floor(math.ceil(sec_base_raw) * fraction_present + 0.5))
                sec_shift_target = min(sec_shifts_after_leave, final_shift_target)
                
                actual_sec_shifts = sum(role_secondary[(n, d, s)] for d in range(num_days) for s in range(3) if (n, d, s) in role_secondary)
                sec_short = model.NewIntVar(0, num_days, f'sec_short_{n}')
                sec_over = model.NewIntVar(0, num_days, f'sec_over_{n}')
                model.Add(actual_sec_shifts == sec_shift_target - sec_short + sec_over)
                if not relax_eft:
                    critical_penalties.append(sec_short * 100000)
                    critical_penalties.append(sec_over * 100000)
                else:
                    soft_fatigue_penalties.append(sec_short * 3000)
                    soft_fatigue_penalties.append(sec_over * 3000)
            
        actual_shifts = sum(roster[(n, d, s)] for d in range(num_days) for s in range(3) if (n, d, s) in roster)
        shortfall = model.NewIntVar(0, num_days, f'eft_short_{n}')
        overage = model.NewIntVar(0, num_days, f'eft_over_{n}')
        
        model.Add(actual_shifts == final_shift_target - shortfall + overage)
        if not relax_eft:
            critical_penalties.append(shortfall * 100000)
            critical_penalties.append(overage * 100000)
        else:
            # Flexible EFT: gently stay close to contracted shifts without forcing rule crashes
            soft_fatigue_penalties.append(shortfall * 3000)
            soft_fatigue_penalties.append(overage * 3000)

    # Fatigue, Transitions, 2-Day Minimum Rest, Block Cohesion & Forward Rotation
    # Note: 2-day min rest (iso_off), no single-day shifts (iso_on), extra_blocks, and forward rotation
    # are ALWAYS active even when hard consecutive/turnaround caps are relaxed!
    for n in all_staff:
        raw_prior = df.iloc[n]["Prior_Consecutive_Days"]
        prior_days = int(raw_prior) if pd.notna(raw_prior) else 0
        last_shift = str(df.iloc[n]["Last_Shift_Type"]).strip().upper()
        is_night_pool = df.iloc[n]["Night_Pool"]
        
        pd_days_set = set(parse_days(str(df.iloc[n].get("PD_Leave_Days", ""))))
        study_days_set = set(parse_days(str(df.iloc[n].get("Study_Leave_Days", ""))))
        ext_days_set = set(parse_days(str(df.iloc[n].get("External_Working_Days", ""))))
        
        shift_length = 10.0 if is_night_pool else 8.0
        total_eft_fatigue = df.iloc[n]["EFT"] + (df.iloc[n]["Secondary_EFT"] if df.iloc[n]["Secondary_Role"] != "None" else 0.0)
        base_shifts_fatigue = math.ceil((total_eft_fatigue * 80.0) / shift_length)
        
        ext_count = len([d for d in ext_days_set if 0 <= d < num_days])
        pd_count = len([d for d in pd_days_set if 0 <= d < num_days])
        total_shifts_for_fatigue = base_shifts_fatigue + ext_count + pd_count
        max_consec = int((total_shifts_for_fatigue / 2) + 1)
                    
        virtual_work_days_active = pd_days_set | ext_days_set
        
        is_active_vars = []
        is_duty_vars = []
        for d in range(num_days):
            act_var = model.NewBoolVar(f'act_{n}_{d}')
            if d in virtual_work_days_active:
                model.Add(act_var == 1)
            else:
                model.Add(act_var == sum(roster[(n, d, s)] for s in range(3)))
            is_active_vars.append(act_var)
            
            duty_var = model.NewBoolVar(f'duty_{n}_{d}')
            if d in study_days_set:
                model.Add(duty_var == 1)
            else:
                model.Add(duty_var == act_var)
            is_duty_vars.append(duty_var)

        if not relax_fatigue:
            # Strict hard fatigue & transition rules (GEMINI.md Rule 5)
            for d in range(num_days - 1):
                model.AddImplication(roster[(n, d, 0)], roster[(n, d+1, 2)].Not()) 
                model.AddImplication(roster[(n, d, 1)], roster[(n, d+1, 2)].Not()) 
                
            if last_shift in ["AM", "PM"]:
                model.Add(roster[(n, 0, 2)] == 0) 
                
            for sd in (pd_days_set | study_days_set):
                if 0 <= sd < num_days:
                    if sd - 1 >= 0: model.Add(roster[(n, sd-1, 2)] == 0)
                    if sd - 2 >= 0: model.Add(roster[(n, sd-2, 2)] == 0)
                
            for d in range(num_days - 4):
                model.Add(sum(roster[(n, d+w, 2)] for w in range(5)) <= 4)
                
            if last_shift == "NIGHT" and not is_night_pool:
                if num_days > 0:
                    for s in range(3): model.Add(roster[(n, 0, s)] == 0)
                if num_days > 1:
                    for s in range(3): model.Add(roster[(n, 1, s)] == 0)

            for A in range(num_days):
                for B in range(A + max_consec, num_days):
                    model.AddBoolOr([is_active_vars[A].Not(), is_active_vars[B].Not()] + [is_duty_vars[k].Not() for k in range(A+1, B)])

            if prior_days > 0:
                for B in range(num_days):
                    if B + prior_days >= max_consec:
                        model.AddBoolOr([is_active_vars[B].Not()] + [is_duty_vars[k].Not() for k in range(0, B)])
        else:
            # Surgical fatigue cap relaxation: soften hard consecutive/turnaround limits with 15,000 pt penalty
            # so only the unavoidable violation(s) bend while all other nurses remain protected
            for d in range(num_days - 1):
                v_29 = model.NewBoolVar(f'soft_29h_{n}_{d}')
                model.Add(roster[(n, d, 0)] + roster[(n, d, 1)] + roster[(n, d+1, 2)] - 1 <= v_29)
                critical_penalties.append(v_29 * 15000)
                fatigue_override_records.append((n, f"29h rest rule on Day {d+1}->{d+2}", v_29))

            if last_shift in ["AM", "PM"]:
                critical_penalties.append(roster[(n, 0, 2)] * 15000)
                fatigue_override_records.append((n, f"29h rest rule on Day 1 after {last_shift}", roster[(n, 0, 2)]))

            for sd in (pd_days_set | study_days_set):
                if 0 <= sd < num_days:
                    if sd - 1 >= 0:
                        critical_penalties.append(roster[(n, sd-1, 2)] * 15000)
                        fatigue_override_records.append((n, f"48h pre-PD/Study ban on Day {sd}", roster[(n, sd-1, 2)]))
                    if sd - 2 >= 0:
                        critical_penalties.append(roster[(n, sd-2, 2)] * 15000)
                        fatigue_override_records.append((n, f"48h pre-PD/Study ban on Day {sd-1}", roster[(n, sd-2, 2)]))

            for d in range(num_days - 4):
                v_nt = model.NewBoolVar(f'soft_nt5_{n}_{d}')
                model.Add(sum(roster[(n, d+w, 2)] for w in range(5)) - 4 <= v_nt)
                critical_penalties.append(v_nt * 15000)
                fatigue_override_records.append((n, f">4 consecutive nights starting Day {d+1}", v_nt))

            if last_shift == "NIGHT" and not is_night_pool:
                for rec_d in [0, 1]:
                    if rec_d < num_days:
                        v_rec = model.NewBoolVar(f'soft_post_nt_{n}_{rec_d}')
                        model.Add(sum(roster[(n, rec_d, s)] for s in range(3)) <= v_rec)
                        critical_penalties.append(v_rec * 15000)
                        fatigue_override_records.append((n, f"48h post-Night recovery on Day {rec_d+1}", v_rec))

            for A in range(num_days):
                for B in range(A + max_consec, num_days):
                    v_mc = model.NewBoolVar(f'soft_mc_{n}_{A}_{B}')
                    model.AddBoolOr([is_active_vars[A].Not(), is_active_vars[B].Not()] + [is_duty_vars[k].Not() for k in range(A+1, B)] + [v_mc])
                    critical_penalties.append(v_mc * 15000)
                    fatigue_override_records.append((n, f"Max {max_consec} consecutive shifts (Days {A+1}-{B+1})", v_mc))

            if prior_days > 0:
                for B in range(num_days):
                    if B + prior_days >= max_consec:
                        v_pr = model.NewBoolVar(f'soft_prior_mc_{n}_{B}')
                        model.AddBoolOr([is_active_vars[B].Not()] + [is_duty_vars[k].Not() for k in range(0, B)] + [v_pr])
                        critical_penalties.append(v_pr * 15000)
                        fatigue_override_records.append((n, f"Prior consecutive ({prior_days}) + Day {B+1} > max {max_consec}", v_pr))
        
        w_minus_1 = 1 if prior_days > 0 else 0
        if prior_days > 1:
            w_minus_2 = 1
        elif prior_days == -1:
            w_minus_2 = 1 
        else:
            w_minus_2 = 0
        
        def past_active(d_idx):
            if d_idx == -1: return w_minus_1
            if d_idx == -2: return w_minus_2
            return 0
        
        def past_duty(d_idx):
            return past_active(d_idx)
        
        allow_fragmented = df.iloc[n]["Allow_Fragmented_Shifts"]
        if not allow_fragmented:
            internal_starts = []
            for d in range(0, num_days):
                w_yest = past_active(d-1) if d-1 < 0 else is_active_vars[d-1]
                w_tod = is_active_vars[d]
                is_start = model.NewBoolVar(f'internal_start_{n}_day_{d}')
                model.Add(w_tod - w_yest <= is_start)
                internal_starts.append(is_start)
            
            extra_blocks = model.NewIntVar(0, num_days, f'extra_blocks_{n}')
            model.Add(sum(internal_starts) - 1 <= extra_blocks)
            soft_fatigue_penalties.append(extra_blocks * 400)
                
            for d_idx in range(-1, num_days - 1):
                w0_duty = past_duty(d_idx-1) if d_idx-1 < 0 else is_duty_vars[d_idx-1]
                w1_duty = past_duty(d_idx) if d_idx < 0 else is_duty_vars[d_idx]
                w2_duty = past_duty(d_idx+1) if d_idx+1 < 0 else is_duty_vars[d_idx+1]
                
                w1_active = past_active(d_idx) if d_idx < 0 else is_active_vars[d_idx]
                
                iso_off = model.NewBoolVar(f'iso_off_n{n}_d{d_idx}')
                model.Add(w0_duty - w1_duty + w2_duty - 1 <= iso_off)
                critical_penalties.append(iso_off * 20000)
                iso_off_records.append((n, d_idx, iso_off))
                
                iso_on = model.NewBoolVar(f'iso_on_n{n}_d{d_idx}')
                model.Add(w1_active - w0_duty - w2_duty <= iso_on)
                critical_penalties.append(iso_on * 20000)
                iso_on_records.append((n, d_idx, iso_on))

        if not is_night_pool:
            for d in range(0, num_days):
                w_yest = past_active(d-1) if d-1 < 0 else is_active_vars[d-1]
                am_tod = roster[(n, d, 0)]
                bad_start = model.NewBoolVar(f'bad_start_n{n}_d{d}')
                model.Add(am_tod - w_yest <= bad_start)
                soft_fatigue_penalties.append(bad_start * 8)
                
                w_tom = 0 if d+1 >= num_days else is_active_vars[d+1]
                pm_tod = roster[(n, d, 1)]
                bad_end = model.NewBoolVar(f'bad_end_n{n}_d{d}')
                model.Add(pm_tod - w_tom <= bad_end)
                soft_fatigue_penalties.append(bad_end * 8)

    shift_mix_penalties = []
    granular_penalties = []
    penalties = []
    
    for n in all_staff:
        late_earlies = []
        last_shift = str(df.iloc[n].get("Last_Shift_Type", "")).strip().upper()
        if last_shift == "PM" and (n, 0, 0) in roster:
            late_earlies.append(roster[(n, 0, 0)])

        for d in range(num_days - 1):
            is_late_early = model.NewBoolVar(f'late_early_staff_{n}_day_{d}')
            model.Add(roster[(n, d, 1)] + roster[(n, d+1, 0)] - 1 <= is_late_early)
            late_earlies.append(is_late_early)
            
        pd_days_set = set(parse_days(str(df.iloc[n].get("PD_Leave_Days", ""))))
        study_days_set = set(parse_days(str(df.iloc[n].get("Study_Leave_Days", ""))))
        
        for sd in (pd_days_set | study_days_set):
            if sd - 1 >= 0:
                is_le_study = model.NewBoolVar(f'le_study_{n}_d{sd}')
                model.Add(roster[(n, sd-1, 1)] <= is_le_study)
                late_earlies.append(is_le_study)
            
        excess_le = model.NewIntVar(0, num_days, f'excess_le_{n}')
        model.Add(sum(late_earlies) - (num_days // 14) <= excess_le)
        penalties.append(excess_le * 40)
        penalties.extend(late_earlies)

    day_map = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
    shift_map = {"am": 0, "pm": 1, "night": 2}

    for n in all_staff:
        rdo_str = str(df.iloc[n]["Requested_RDOs"])
        req_rdos = []
        if rdo_str and rdo_str.lower() != 'nan':
            for val in rdo_str.split(","):
                try:
                    d = int(val.strip()) - 1
                    if 0 <= d < num_days: req_rdos.append(d)
                except ValueError: pass
                
        if req_rdos:
            rdo_missed_count = model.NewIntVar(0, len(req_rdos), f'rdo_miss_{n}')
            worked_on_rdos = sum(roster[(n, d, s)] for s in range(3) for d in req_rdos if (n, d, s) in roster)
            model.Add(rdo_missed_count == worked_on_rdos) 
            
            rdo_miss_sq = model.NewIntVar(0, len(req_rdos)**2, f'rdo_sq_{n}')
            model.AddMultiplicationEquality(rdo_miss_sq, [rdo_missed_count, rdo_missed_count])
            granular_penalties.append(rdo_miss_sq * 100)

        pref_reqs = get_pref_requests(df.iloc[n].get("W1_Preferences", ""), df.iloc[n].get("W2_Preferences", ""))
        if pref_reqs:
            pref_missed_count = model.NewIntVar(0, len(pref_reqs), f'pref_miss_{n}')
            
            granted_vars = []
            for t_day, t_shift in pref_reqs:
                if t_shift == "any":
                    worked_any = model.NewBoolVar(f'worked_any_{n}_{t_day}')
                    model.Add(worked_any == sum(roster[(n, t_day, s)] for s in range(3) if (n, t_day, s) in roster))
                    granted_vars.append(worked_any)
                else:
                    if (n, t_day, t_shift) in roster:
                        granted_vars.append(roster[(n, t_day, t_shift)])
                        
            granted_prefs = sum(granted_vars)
            model.Add(pref_missed_count == len(pref_reqs) - granted_prefs)
            
            pref_miss_sq = model.NewIntVar(0, len(pref_reqs)**2, f'pref_sq_{n}')
            model.AddMultiplicationEquality(pref_miss_sq, [pref_missed_count, pref_missed_count])
            granular_penalties.append(pref_miss_sq * 100)

        if not df.iloc[n].get("Night_Pool", False):
            pref = str(df.iloc[n].get("Preferred_Shift", "None")).strip()
            am_shifts = sum(roster[(n, d, 0)] for d in range(num_days) if (n, d, 0) in roster)
            pm_shifts = sum(roster[(n, d, 1)] for d in range(num_days) if (n, d, 1) in roster)
            dev = model.NewIntVar(0, 100, f'shift_balance_dev_{n}')
            if pref.upper() == "PM":
                model.Add(dev >= pm_shifts - (3 * am_shifts))
                model.Add(dev >= -(pm_shifts - (3 * am_shifts)))
                shift_mix_penalties.append(dev * 2) 
            elif pref.upper() == "AM":
                model.Add(dev >= am_shifts - (3 * pm_shifts))
                model.Add(dev >= -(am_shifts - (3 * pm_shifts)))
                shift_mix_penalties.append(dev * 2)
            else:
                model.Add(dev >= am_shifts - pm_shifts)
                model.Add(dev >= -(am_shifts - pm_shifts))
                shift_mix_penalties.append(dev * 4) 

    # --- TWO-STAGE SOLVER: PROTECT PSEUDO-HARD RULES FIRST, THEN OPTIMIZE PREFERENCES ---
    critical_expr = sum(critical_penalties) if critical_penalties else 0
    full_objective = (
        critical_expr
        + sum(shift_mix_penalties)
        + sum(penalties)
        + sum(granular_penalties)
        + sum(leadership_penalties)
        + sum(staffing_level_penalties)
        + sum(soft_fatigue_penalties)
    )

    solver = None
    status = cp_model.UNKNOWN

    if critical_penalties:
        # Stage 1: Drive EFT, 2-day rest, no single-day shifts, and any active overrides to their true minimum
        model.Minimize(critical_expr)
        solver1 = cp_model.CpSolver()
        solver1.parameters.max_time_in_seconds = 6.0
        status1 = solver1.Solve(model)

        if status1 not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            return None, None, solver1.StatusName(status1), {}

        best_critical = int(round(solver1.ObjectiveValue()))
        model.Add(critical_expr <= best_critical)

        # Warm-start Stage 2 from Stage 1's clean structural solution
        for var in roster.values():
            model.AddHint(var, solver1.Value(var))
        for var in role_primary.values():
            model.AddHint(var, solver1.Value(var))
        for var in role_secondary.values():
            model.AddHint(var, solver1.Value(var))

        # Stage 2: Optimize coverage priority, leadership, forward rotation, late-earlies, RDOs, and W1/W2 prefs
        model.Minimize(full_objective)
        solver2 = cp_model.CpSolver()
        solver2.parameters.max_time_in_seconds = 12.0
        status2 = solver2.Solve(model)

        if status2 in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            solver, status = solver2, status2
        else:
            solver, status = solver1, status1
    else:
        model.Minimize(full_objective)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 15.0
        status = solver.Solve(model)
    
    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        acting_leaders = set()
        for d in all_days:
            for s in range(3):
                for n in all_staff:
                    if (n, d, s) in is_leader and solver.Value(is_leader[(n, d, s)]) == 1:
                        active_role = df.iloc[n]["Role"]
                        if (n, d, s) in role_secondary and solver.Value(role_secondary[(n, d, s)]) == 1:
                            active_role = df.iloc[n]["Secondary_Role"]
                        if active_role != "ANUM":
                            acting_leaders.add((n, d, s))

        roster_output = []
        tally_output = []
        day_headers = []
        am_totals = []
        pm_totals = []
        night_totals = []
        
        for d in all_days:
            current_date = start_date + datetime.timedelta(days=d)
            header = current_date.strftime("%a %d-%b") 
            if current_date in vic_holidays: header += " (PH)"
            day_headers.append(header)
            
            am_totals.append(sum(1 for n in all_staff if (n, d, 0) in roster and solver.Value(roster[(n, d, 0)]) == 1))
            pm_totals.append(sum(1 for n in all_staff if (n, d, 1) in roster and solver.Value(roster[(n, d, 1)]) == 1))
            night_totals.append(sum(1 for n in all_staff if (n, d, 2) in roster and solver.Value(roster[(n, d, 2)]) == 1))
            
        summary_row_am_count = {"Staff ID": "📊 Ward AM Total", "Role": ""}
        summary_row_pm_count = {"Staff ID": "📊 Ward PM Total", "Role": ""}
        summary_row_night_count = {"Staff ID": "📊 Ward Night Total", "Role": ""}
        for idx, h in enumerate(day_headers):
            summary_row_am_count[h] = str(am_totals[idx])
            summary_row_pm_count[h] = str(pm_totals[idx])
            summary_row_night_count[h] = str(night_totals[idx])
        roster_output.extend([summary_row_am_count, summary_row_pm_count, summary_row_night_count])

        for n in all_staff:
            staff_row = {"Staff ID": df.iloc[n]["ID"], "Role": df.iloc[n]["Role"]}
            
            pd_days_list = parse_days(str(df.iloc[n].get("PD_Leave_Days", "")))
            study_days_list = parse_days(str(df.iloc[n].get("Study_Leave_Days", "")))
            ext_days_list = parse_days(str(df.iloc[n].get("External_Working_Days", "")))
            valid_leave_list = parse_days(str(df.iloc[n]["Approved_Leave_Days"]))
            
            actual_shifts_worked = 0
            
            for d in all_days:
                assigned_shift = ""
                worked_shift = None
                for s in range(3):
                    if (n, d, s) in roster and solver.Value(roster[(n, d, s)]) == 1:
                        worked_shift = s
                        break

                if worked_shift is not None:
                    actual_shifts_worked += 1
                    s = worked_shift
                    if (n, d, s) in role_secondary and solver.Value(role_secondary[(n, d, s)]) == 1:
                        assigned_shift = f"{shift_names[s]} ({df.iloc[n]['Secondary_Role']})"
                    else:
                        assigned_shift = shift_names[s]
                    if (n, d, s) in acting_leaders:
                        assigned_shift += " (Shift Leader)"
                    if d in valid_leave_list or d in pd_days_list or d in study_days_list or d in ext_days_list:
                        assigned_shift += " (Leave Override)"
                elif d in pd_days_list: assigned_shift = "--- PD Leave ---"
                elif d in study_days_list: assigned_shift = "--- Study ---"
                elif d in ext_days_list: assigned_shift = "--- External ---"
                elif df.iloc[n].get("Entire_Roster_Leave", False) or d in valid_leave_list: assigned_shift = "--- Leave ---"
                staff_row[day_headers[d]] = assigned_shift
            roster_output.append(staff_row)
            
            rdo_str = str(df.iloc[n]["Requested_RDOs"])
            req_rdos = []
            if rdo_str and rdo_str.lower() != 'nan':
                for val in rdo_str.split(","):
                    try:
                        d_rdo = int(val.strip()) - 1
                        if 0 <= d_rdo < num_days: req_rdos.append(d_rdo)
                    except ValueError: pass
            
            rdos_granted = 0
            granted_rdo_strings = []
            for d_rdo in req_rdos:
                worked = sum(solver.Value(roster[(n, d_rdo, s)]) for s in range(3) if (n, d_rdo, s) in roster)
                if worked == 0:
                    rdos_granted += 1
                    granted_rdo_strings.append(f"Day {d_rdo+1}")
            
            if req_rdos:
                if rdos_granted > 0: rdo_tally = f"{rdos_granted}/{len(req_rdos)} ({', '.join(granted_rdo_strings)})"
                else: rdo_tally = f"0/{len(req_rdos)}"
            else: rdo_tally = "N/A"
            
            pref_reqs = get_pref_requests(df.iloc[n].get("W1_Preferences", ""), df.iloc[n].get("W2_Preferences", ""))
            prefs_granted = 0
            granted_pref_strings = []
            for t_day, t_shift in pref_reqs:
                curr_date = start_date + datetime.timedelta(days=t_day)
                day_str = curr_date.strftime('%a')
                
                if t_shift == "any":
                    actual_worked_shifts = [s for s in range(3) if (n, t_day, s) in roster and solver.Value(roster[(n, t_day, s)]) == 1]
                    if actual_worked_shifts:
                        prefs_granted += 1
                        granted_pref_strings.append(f"{day_str} {shift_names[actual_worked_shifts[0]]}")
                else:
                    if (n, t_day, t_shift) in roster and solver.Value(roster[(n, t_day, t_shift)]) == 1:
                        prefs_granted += 1
                        granted_pref_strings.append(f"{day_str} {shift_names[t_shift]}")
            
            if pref_reqs:
                if prefs_granted > 0: pref_tally = f"{prefs_granted}/{len(pref_reqs)} ({', '.join(granted_pref_strings)})"
                else: pref_tally = f"0/{len(pref_reqs)}"
            else: pref_tally = "N/A"

            is_fully_absent = df.iloc[n].get("Entire_Roster_Leave", False)
            total_eft = df.iloc[n]["EFT"] + (df.iloc[n]["Secondary_EFT"] if df.iloc[n]["Secondary_Role"] != "None" else 0.0)
            if is_fully_absent:
                target_shifts = 0
            else:
                shift_length = 10.0 if df.iloc[n]["Night_Pool"] else 8.0
                base_shifts_raw = (total_eft * 80.0 * (num_days / 14.0)) / shift_length
                base_shifts_rounded = math.ceil(base_shifts_raw)
                
                valid_leave_days = len([d for d in valid_leave_list if 0 <= d < num_days])
                fraction_present = max(0.0, (num_days - valid_leave_days) / num_days)
                clinical_shifts = int(math.floor(base_shifts_rounded * fraction_present + 0.5))
                
                pd_count = len([d for d in pd_days_list if 0 <= d < num_days])
                study_count = len([d for d in study_days_list if 0 <= d < num_days])
                target_shifts = max(0, clinical_shifts - pd_count - study_count)
            
            tally_output.append({
                "Staff ID": df.iloc[n]["ID"],
                "EFT": total_eft,
                "Target Shifts": target_shifts,
                "Achieved Shifts": actual_shifts_worked,
                "Variance": actual_shifts_worked - target_shifts,
                "Leave Days": len([d for d in valid_leave_list if 0 <= d < num_days]) if not is_fully_absent else 14,
                "PD Days": len([d for d in pd_days_list if 0 <= d < num_days]),
                "Study Days": len([d for d in study_days_list if 0 <= d < num_days]),
                "External Days": len([d for d in ext_days_list if 0 <= d < num_days]),
                "RDOs Granted": rdo_tally,
                "Prefs Granted": pref_tally
            })
            
        result_df = pd.DataFrame(roster_output)
        tally_df = pd.DataFrame(tally_output)
        
        agency_am = []
        agency_pm = []
        agency_night = []
        overflow_shifts = []
        below_floor_shifts = []
        en_cap_breaches = []
        
        for d in all_days:
            current_date = start_date + datetime.timedelta(days=d)
            is_weekend = current_date.weekday() >= 5
            is_pub_hol = current_date in vic_holidays
            target_night = 4 if (is_weekend or is_pub_hol) else 3
            h = day_headers[d]
            
            if am_totals[d] > 5:
                agency_am.append(f"+{am_totals[d] - 5} Overflow ({am_totals[d]} Staff)")
                overflow_shifts.append(f"{h} AM ({am_totals[d]} staff)")
            else:
                short_am = max(0, 5 - am_totals[d])
                agency_am.append(f"Short {short_am} (Agency)" if short_am > 0 else "Fully Staffed")
            if am_totals[d] < 4:
                below_floor_shifts.append(f"{h} AM ({am_totals[d]}/4)")
            
            if pm_totals[d] > 5:
                agency_pm.append(f"+{pm_totals[d] - 5} Overflow ({pm_totals[d]} Staff)")
                overflow_shifts.append(f"{h} PM ({pm_totals[d]} staff)")
            else:
                short_pm = max(0, 5 - pm_totals[d])
                agency_pm.append(f"Short {short_pm} (Agency)" if short_pm > 0 else "Fully Staffed")
            if pm_totals[d] < 4:
                below_floor_shifts.append(f"{h} PM ({pm_totals[d]}/4)")
            
            if night_totals[d] > 4:
                agency_night.append(f"+{night_totals[d] - 4} Overflow ({night_totals[d]} Staff)")
                overflow_shifts.append(f"{h} Night ({night_totals[d]} staff)")
            else:
                short_night = max(0, 4 - night_totals[d])
                agency_night.append(f"Short {short_night} (Agency)" if short_night > 0 else "Fully Staffed")
            if night_totals[d] < target_night:
                below_floor_shifts.append(f"{h} Night ({night_totals[d]}/{target_night})")

            for s in range(3):
                en_actual = sum(
                    1 for n in all_staff
                    if df.iloc[n]["Role"] == "EN/Learner" and solver.Value(roster[(n, d, s)]) == 1
                )
                if en_actual > 2:
                    en_cap_breaches.append(f"{h} {shift_names[s]} ({en_actual} EN/Learners)")
            
        summary_row_am = {"Staff ID": "🚨 AM Shortfall", "Role": "AGENCY CHECK"}
        summary_row_pm = {"Staff ID": "🚨 PM Shortfall", "Role": "AGENCY CHECK"}
        summary_row_night = {"Staff ID": "🚨 Night Shortfall", "Role": "AGENCY CHECK"}
        
        for idx, h in enumerate(day_headers):
            summary_row_am[h] = agency_am[idx]
            summary_row_pm[h] = agency_pm[idx]
            summary_row_night[h] = agency_night[idx]
            
        summary_df = pd.DataFrame([summary_row_am, summary_row_pm, summary_row_night])

        # Build concise clinical audit summary of any rule exceptions used
        audit_info = {
            "overflow_shifts": overflow_shifts,
            "below_floor_shifts": below_floor_shifts,
            "en_cap_breaches": en_cap_breaches,
            "cross_pool_shifts": [
                f"{df.iloc[n]['ID']} on {day_headers[d]} {shift_names[s]}"
                for n, d, s, var in cross_pool_records if solver.Value(var) == 1
            ],
            "leave_overrides": [
                f"{df.iloc[n]['ID']} on {day_headers[d]} {shift_names[s]}"
                for n, d, s, var in leave_override_records if solver.Value(var) == 1
            ],
            "fatigue_overrides": [
                f"{df.iloc[n]['ID']}: {desc}"
                for n, desc, var in fatigue_override_records if solver.Value(var) == 1
            ],
            "iso_on_list": [
                f"{df.iloc[n]['ID']} (Day {d_idx + 1})"
                for n, d_idx, var in iso_on_records if solver.Value(var) == 1
            ],
            "iso_off_list": [
                f"{df.iloc[n]['ID']} (Day {d_idx + 1})"
                for n, d_idx, var in iso_off_records if solver.Value(var) == 1
            ],
            "eft_variance_staff": [
                f"{row['Staff ID']} ({row['Variance']:+d})"
                for _, row in tally_df.iterrows() if row["Variance"] != 0
            ],
        }
        return pd.concat([result_df, summary_df], ignore_index=True), tally_df, solver.StatusName(status), audit_info
    else:
        return None, None, solver.StatusName(status), {}


# ----------------------------------------
# 2B. INFEASIBILITY DIAGNOSTIC ENGINE
# ----------------------------------------
def diagnose_infeasibility(df, num_days, start_date, debug_flags, solver_status="INFEASIBLE"):
    """Analyze why solve_roster failed and return plain-English explanations pinpointing
    which specific staff member(s) and/or day(s) caused the conflict."""
    df = df.reset_index(drop=True)
    num_staff = len(df)
    all_staff = range(num_staff)
    all_days = range(num_days)
    shift_names = ["AM", "PM", "Night"]

    def parse_days_local(day_string):
        if pd.isna(day_string) or str(day_string).strip() == "" or str(day_string).strip().lower() == "nan":
            return []
        try:
            return [int(x.strip()) - 1 for x in str(day_string).split(",") if x.strip() != ""]
        except ValueError:
            return []

    end_date = start_date + datetime.timedelta(days=num_days)
    vic_holidays = holidays.AU(subdiv="VIC", years=[start_date.year, end_date.year])

    def fmt_day(d):
        dt = start_date + datetime.timedelta(days=d)
        tag = " - Public Holiday" if dt in vic_holidays else ""
        return f"Day {d + 1} ({dt.strftime('%a %d-%b')}{tag})"

    staff_conflicts = []
    day_conflicts = []
    core_days = []
    core_staff = []
    core_rules = []
    suggestions = []

    if solver_status == "UNKNOWN":
        summary = (
            "The solver hit its 15-second time limit before finding a valid roster. "
            "This usually means the roster is very tightly constrained rather than strictly impossible."
        )
    elif solver_status == "MODEL_INVALID":
        summary = "The roster model received an invalid value. Please check the staff table inputs."
    else:
        summary = "No mathematically valid roster exists with the current rules and staff availability."

    # Precompute per-staff parsed properties matching solve_roster exactly
    staff_info = []
    for n in all_staff:
        row = df.iloc[n]
        sid = str(row["ID"]).strip() or f"Row {n + 1}"
        role = str(row["Role"]).strip()
        is_night_pool = bool(row["Night_Pool"])
        entire_leave = bool(row.get("Entire_Roster_Leave", False))
        raw_prior = row["Prior_Consecutive_Days"]
        prior_days = int(raw_prior) if pd.notna(raw_prior) else 0
        last_shift = str(row["Last_Shift_Type"]).strip().upper()

        approved_set = {d for d in parse_days_local(row["Approved_Leave_Days"]) if 0 <= d < num_days}
        pd_set = {d for d in parse_days_local(row.get("PD_Leave_Days", "")) if 0 <= d < num_days}
        study_set = {d for d in parse_days_local(row.get("Study_Leave_Days", "")) if 0 <= d < num_days}
        ext_set = {d for d in parse_days_local(row.get("External_Working_Days", "")) if 0 <= d < num_days}
        unavail_dow_days, _ = parse_unavailable_dow(row.get("Unavailable_DOW", ""), num_days, start_date)

        shift_length = 10.0 if is_night_pool else 8.0
        total_eft_fatigue = float(row["EFT"]) + (
            float(row["Secondary_EFT"]) if str(row["Secondary_Role"]) != "None" else 0.0
        )
        base_shifts_fatigue = math.ceil((total_eft_fatigue * 80.0) / shift_length)
        total_shifts_for_fatigue = base_shifts_fatigue + len(ext_set) + len(pd_set)
        max_consec = int((total_shifts_for_fatigue / 2) + 1)

        staff_info.append({
            "n": n,
            "id": sid,
            "role": role,
            "label": f"{sid} ({role})",
            "is_night_pool": is_night_pool,
            "entire_leave": entire_leave,
            "prior_days": prior_days,
            "last_shift": last_shift,
            "approved_set": approved_set,
            "pd_set": pd_set,
            "study_set": study_set,
            "ext_set": ext_set,
            "unavail_dow_days": unavail_dow_days,
            "unavail_dow_raw": str(row.get("Unavailable_DOW", "")).strip(),
            "max_consec": max_consec,
        })

    allow_ceiling_overflow = bool(debug_flags.get("allow_ceiling_overflow", False))
    relax_floor_limits = bool(debug_flags.get("relax_floor_limits") or debug_flags.get("ignore_coverage"))
    relax_en_cap = bool(debug_flags.get("relax_en_cap", False))
    relax_night_pool = bool(debug_flags.get("relax_night_pool") or debug_flags.get("ignore_night_pool"))
    relax_leave = bool(debug_flags.get("relax_leave") or debug_flags.get("ignore_leave"))
    relax_fatigue = bool(debug_flags.get("relax_fatigue") or debug_flags.get("ignore_fatigue"))

    am_cap = 6 if allow_ceiling_overflow else 5
    pm_cap = 6 if allow_ceiling_overflow else 5
    night_cap = 5 if allow_ceiling_overflow else 4

    # --- LAYER 1A: SINGLE-STAFF HARD PARADOX CHECKS ---
    if not relax_fatigue:
        for info in staff_info:
            fixed_active = info["pd_set"] | info["ext_set"]
            fixed_duty = fixed_active | info["study_set"]
            max_c = info["max_consec"]
            prior_days = info["prior_days"]

            found_prior_paradox = False
            if prior_days > 0:
                for b_day in sorted(fixed_active):
                    if b_day + prior_days >= max_c and all(k in fixed_duty for k in range(0, b_day)):
                        fixed_span = ", ".join(fmt_day(k) for k in range(0, b_day + 1))
                        staff_conflicts.append(
                            f"**{info['label']}**: Prior Consecutive Days ({prior_days}) combined with fixed "
                            f"PD/Study/External days ({fixed_span}) results in {b_day + prior_days + 1} consecutive "
                            f"duty days, exceeding their maximum consecutive limit of {max_c} days."
                        )
                        found_prior_paradox = True
                        break

            if not found_prior_paradox:
                for a_day in sorted(fixed_active):
                    triggered = False
                    for b_day in sorted(fixed_active):
                        if b_day >= a_day + max_c and all(k in fixed_duty for k in range(a_day + 1, b_day)):
                            staff_conflicts.append(
                                f"**{info['label']}**: Fixed PD/Study/External days from {fmt_day(a_day)} to "
                                f"{fmt_day(b_day)} form a {b_day - a_day + 1}-day unbroken block, exceeding "
                                f"their maximum consecutive limit of {max_c} days."
                            )
                            triggered = True
                            break
                    if triggered:
                        break

    # --- LAYER 1B: PER-DAY COVERAGE & AVAILABILITY CHECKS ---
    if not relax_floor_limits:
        for d in all_days:
            current_date = start_date + datetime.timedelta(days=d)
            is_weekend = current_date.weekday() >= 5
            is_pub_hol = current_date in vic_holidays
            target_night = 4 if (is_weekend or is_pub_hol) else 3

            avail_day_non_en, avail_day_en = [], []
            avail_night_non_en, avail_night_en = [], []
            blocked_day_reasons = []
            blocked_night_reasons = []

            for info in staff_info:
                day_reason = None
                night_reason = None

                if info["entire_leave"]:
                    day_reason = night_reason = "Entire Roster Leave"
                elif not relax_leave:
                    if d in info["approved_set"]:
                        day_reason = night_reason = "Approved Leave"
                    elif d in info["pd_set"]:
                        day_reason = night_reason = "PD Leave"
                    elif d in info["study_set"]:
                        day_reason = night_reason = "Study Leave"
                    elif d in info["ext_set"]:
                        day_reason = night_reason = "External/CNM Day"
                    elif d in info["unavail_dow_days"]:
                        day_reason = night_reason = f"Unavailable Days ({info['unavail_dow_raw']})"

                if not relax_fatigue:
                    fixed_duty = info["pd_set"] | info["ext_set"] | info["study_set"]
                    # Check if prior consecutive days + unbroken fixed duty block day d completely
                    if info["prior_days"] > 0 and d + info["prior_days"] >= info["max_consec"]:
                        if all(k in fixed_duty for k in range(0, d)):
                            consec_reason = (
                                f"Prior Consecutive Days ({info['prior_days']}/{info['max_consec']} limit)"
                            )
                            day_reason = day_reason or consec_reason
                            night_reason = night_reason or consec_reason

                    if info["last_shift"] == "NIGHT" and not info["is_night_pool"] and d in (0, 1):
                        day_reason = day_reason or "48h post-Night recovery"
                        night_reason = night_reason or "48h post-Night recovery"

                    if d == 0 and info["last_shift"] in ("AM", "PM"):
                        night_reason = night_reason or f"29h rest ban after prior {info['last_shift']} shift"

                    for sd in sorted(info["pd_set"] | info["study_set"]):
                        if d in (sd - 1, sd - 2):
                            night_reason = night_reason or f"48h no-Night ban before PD/Study on Day {sd + 1}"
                            break

                is_en = info["role"] == "EN/Learner"
                if not relax_night_pool:
                    if info["is_night_pool"]:
                        if night_reason is None:
                            (avail_night_en if is_en else avail_night_non_en).append(info["id"])
                        else:
                            blocked_night_reasons.append(f"{info['id']} ({night_reason})")
                    else:
                        if day_reason is None:
                            (avail_day_en if is_en else avail_day_non_en).append(info["id"])
                        else:
                            blocked_day_reasons.append(f"{info['id']} ({day_reason})")
                else:
                    if day_reason is None:
                        (avail_day_en if is_en else avail_day_non_en).append(info["id"])
                    if night_reason is None:
                        (avail_night_en if is_en else avail_night_non_en).append(info["id"])

            if not relax_night_pool:
                total_day_avail = len(avail_day_non_en) + len(avail_day_en)
                eff_day_cap = total_day_avail if relax_en_cap else (len(avail_day_non_en) + min(len(avail_day_en), 4))
                if eff_day_cap < 8:
                    reason_txt = ", ".join(blocked_day_reasons[:6])
                    if len(blocked_day_reasons) > 6:
                        reason_txt += f", and {len(blocked_day_reasons) - 6} more"
                    if total_day_avail < 8:
                        day_conflicts.append(
                            f"**{fmt_day(d)} — Day shifts (AM + PM)**: Needs at least 8 Day staff "
                            f"(4 AM + 4 PM), but only **{total_day_avail}** are available."
                            + (f" Unavailable Day staff: {reason_txt}." if reason_txt else "")
                        )
                    else:
                        day_conflicts.append(
                            f"**{fmt_day(d)} — Day shifts (AM + PM)**: {total_day_avail} Day staff are available, "
                            f"but {len(avail_day_en)} are EN/Learner and only {len(avail_day_non_en)} are RN/ANUM. "
                            f"With the max 2 EN/Learner per shift rule, at least 4 RN/ANUM staff are required."
                        )

                total_night_avail = len(avail_night_non_en) + len(avail_night_en)
                eff_night_cap = total_night_avail if relax_en_cap else (len(avail_night_non_en) + min(len(avail_night_en), 2))
                if eff_night_cap < target_night:
                    reason_txt = ", ".join(blocked_night_reasons[:6])
                    if len(blocked_night_reasons) > 6:
                        reason_txt += f", and {len(blocked_night_reasons) - 6} more"
                    wknd_note = " (weekend/public holiday floor)" if target_night == 4 else ""
                    if total_night_avail < target_night:
                        day_conflicts.append(
                            f"**{fmt_day(d)} — Night shift**: Needs at least {target_night} Night staff{wknd_note}, "
                            f"but only **{total_night_avail}** Night Pool staff are available."
                            + (f" Blocked Night Pool staff: {reason_txt}." if reason_txt else "")
                        )
                    else:
                        day_conflicts.append(
                            f"**{fmt_day(d)} — Night shift**: {total_night_avail} Night Pool staff are available, "
                            f"but only {len(avail_night_non_en)} are RN/ANUM (max 2 EN/Learner per shift prevents "
                            f"reaching {target_night})."
                        )
            else:
                total_needed = 8 + target_night
                avail_union_non_en = set(avail_day_non_en) | set(avail_night_non_en)
                avail_union_en = set(avail_day_en) | set(avail_night_en)
                eff_total = (
                    len(avail_union_non_en) + len(avail_union_en)
                    if relax_en_cap
                    else len(avail_union_non_en) + min(len(avail_union_en), 6)
                )
                if eff_total < total_needed:
                    day_conflicts.append(
                        f"**{fmt_day(d)} — All shifts**: Needs at least {total_needed} total staff "
                        f"(4 AM + 4 PM + {target_night} Night), but effective available capacity is only **{eff_total}**."
                    )

    # --- LAYER 2: CP-SAT UNSAT CORE EXTRACTION (EXACT MULTI-DAY / CROSS-RULE CONFLICTS) ---
    if solver_status == "INFEASIBLE":
        diag_model = cp_model.CpModel()
        roster = {}
        for n in all_staff:
            for d in all_days:
                for s in range(3):
                    roster[(n, d, s)] = diag_model.NewBoolVar(f"d_r_{n}_{d}_{s}")
                diag_model.AddAtMostOne(roster[(n, d, s)] for s in range(3))

        # Assumptions registry: var_index -> (category, human_text, troubleshooter_hint)
        assumptions = []
        assumption_meta = {}

        def add_assumption(name, category, text, hint=None):
            lit = diag_model.NewBoolVar(name)
            assumptions.append(lit)
            assumption_meta[lit.Index()] = (category, text, hint)
            return lit

        # Ceilings (always hard) + Floors & EN caps (assumption-guarded)
        for d in all_days:
            current_date = start_date + datetime.timedelta(days=d)
            is_weekend = current_date.weekday() >= 5
            is_pub_hol = current_date in vic_holidays
            target_night = 4 if (is_weekend or is_pub_hol) else 3

            am_sum = sum(roster[(n, d, 0)] for n in all_staff)
            pm_sum = sum(roster[(n, d, 1)] for n in all_staff)
            night_sum = sum(roster[(n, d, 2)] for n in all_staff)

            diag_model.Add(am_sum <= am_cap)
            diag_model.Add(pm_sum <= pm_cap)
            diag_model.Add(night_sum <= night_cap)

            if not relax_floor_limits:
                lit_am = add_assumption(
                    f"a_am_{d}", "day",
                    f"{fmt_day(d)} — AM shift minimum floor (needs at least 4 staff)",
                    "Allow Shifts Below Floor (Short-Staffed Mode)",
                )
                diag_model.Add(am_sum >= 4).OnlyEnforceIf(lit_am)

                lit_pm = add_assumption(
                    f"a_pm_{d}", "day",
                    f"{fmt_day(d)} — PM shift minimum floor (needs at least 4 staff)",
                    "Allow Shifts Below Floor (Short-Staffed Mode)",
                )
                diag_model.Add(pm_sum >= 4).OnlyEnforceIf(lit_pm)

                wknd_note = " — weekend/public holiday" if target_night == 4 else ""
                lit_nt = add_assumption(
                    f"a_nt_{d}", "day",
                    f"{fmt_day(d)} — Night shift minimum floor (needs at least {target_night} staff{wknd_note})",
                    "Allow Shifts Below Floor (Short-Staffed Mode)",
                )
                diag_model.Add(night_sum >= target_night).OnlyEnforceIf(lit_nt)

            if not relax_en_cap:
                for s in range(3):
                    en_vars = [roster[(n, d, s)] for n in all_staff if staff_info[n]["role"] == "EN/Learner"]
                    if len(en_vars) > 2:
                        lit_en = add_assumption(
                            f"a_en_{d}_{s}", "day",
                            f"{fmt_day(d)} — {shift_names[s]} shift max 2 EN/Learner limit",
                            "Allow >2 EN/Learner per Shift",
                        )
                        diag_model.Add(sum(en_vars) <= 2).OnlyEnforceIf(lit_en)

        # Night pool separation (grouped into 2 clean assumptions)
        if not relax_night_pool:
            lit_day_no_nt = add_assumption(
                "a_pool_day_no_night", "rule",
                "Night Pool separation: Day staff cannot be assigned to Night shifts",
                "Allow Cross-Pool Shifts (Emergency Cover)",
            )
            lit_nt_no_day = add_assumption(
                "a_pool_night_no_day", "rule",
                "Night Pool separation: Night Pool staff cannot be assigned to AM/PM shifts",
                "Allow Cross-Pool Shifts (Emergency Cover)",
            )
            for info in staff_info:
                n = info["n"]
                for d in all_days:
                    if info["is_night_pool"]:
                        diag_model.Add(roster[(n, d, 0)] == 0).OnlyEnforceIf(lit_nt_no_day)
                        diag_model.Add(roster[(n, d, 1)] == 0).OnlyEnforceIf(lit_nt_no_day)
                    else:
                        diag_model.Add(roster[(n, d, 2)] == 0).OnlyEnforceIf(lit_day_no_nt)

        # Entire Roster Leave (always enforced in solve_roster) + Leave / Unavailability
        for info in staff_info:
            n = info["n"]
            if info["entire_leave"]:
                lit_full = add_assumption(
                    f"a_full_leave_{n}", "staff",
                    f"**{info['label']}**: Marked as On Leave (Entire Roster)",
                    None,
                )
                for d in all_days:
                    for s in range(3):
                        diag_model.Add(roster[(n, d, s)] == 0).OnlyEnforceIf(lit_full)

            if not relax_leave:
                unavail_days = (
                    info["approved_set"]
                    | info["pd_set"]
                    | info["study_set"]
                    | info["ext_set"]
                    | info["unavail_dow_days"]
                )
                if unavail_days:
                    parts = []
                    if info["approved_set"]:
                        parts.append(f"Approved Leave: {', '.join(str(x + 1) for x in sorted(info['approved_set']))}")
                    if info["pd_set"]:
                        parts.append(f"PD Leave: {', '.join(str(x + 1) for x in sorted(info['pd_set']))}")
                    if info["study_set"]:
                        parts.append(f"Study Leave: {', '.join(str(x + 1) for x in sorted(info['study_set']))}")
                    if info["ext_set"]:
                        parts.append(f"External/CNM: {', '.join(str(x + 1) for x in sorted(info['ext_set']))}")
                    if info["unavail_dow_days"]:
                        parts.append(f"Unavailable DOW: {info['unavail_dow_raw']}")

                    lit_leave = add_assumption(
                        f"a_leave_{n}", "staff",
                        f"**{info['label']}**: Unavailable due to {'; '.join(parts)}",
                        "Allow Working on Leave / Unavailable Days (Last Resort)",
                    )
                    for d in unavail_days:
                        for s in range(3):
                            diag_model.Add(roster[(n, d, s)] == 0).OnlyEnforceIf(lit_leave)

        # Fatigue & Transitions (assumption-guarded per staff & rule)
        if not relax_fatigue:
            for info in staff_info:
                n = info["n"]
                prior_days = info["prior_days"]
                last_shift = info["last_shift"]
                is_night_pool = info["is_night_pool"]
                pd_study = info["pd_set"] | info["study_set"]
                virtual_active = info["pd_set"] | info["ext_set"]
                max_consec = info["max_consec"]

                # 29-hour rest ban across days
                if relax_night_pool:
                    lit_29h = add_assumption(
                        f"a_29h_{n}", "staff",
                        f"**{info['label']}**: 29-hour rest rule (cannot work Night the day after AM/PM)",
                        "Relax Hard Consecutive-Shift & Turnaround Caps (Keep 2-Day Rest)",
                    )
                    for d in range(num_days - 1):
                        diag_model.AddBoolOr([roster[(n, d, 0)].Not(), roster[(n, d + 1, 2)].Not()]).OnlyEnforceIf(lit_29h)
                        diag_model.AddBoolOr([roster[(n, d, 1)].Not(), roster[(n, d + 1, 2)].Not()]).OnlyEnforceIf(lit_29h)

                # 48-hour ban before PD/Study Leave
                if pd_study:
                    pd_study_txt = ", ".join(f"Day {sd + 1}" for sd in sorted(pd_study))
                    lit_48h = add_assumption(
                        f"a_48h_{n}", "staff",
                        f"**{info['label']}**: 48-hour no-Night ban before PD/Study Leave ({pd_study_txt})",
                        "Relax Hard Consecutive-Shift & Turnaround Caps (Keep 2-Day Rest)",
                    )
                    for sd in pd_study:
                        if sd - 1 >= 0:
                            diag_model.Add(roster[(n, sd - 1, 2)] == 0).OnlyEnforceIf(lit_48h)
                        if sd - 2 >= 0:
                            diag_model.Add(roster[(n, sd - 2, 2)] == 0).OnlyEnforceIf(lit_48h)

                # Max 4 consecutive Night shifts
                if num_days >= 5 and (is_night_pool or relax_night_pool):
                    lit_nt4 = add_assumption(
                        f"a_nt4_{n}", "staff",
                        f"**{info['label']}**: Max 4 consecutive Night shifts fatigue limit",
                        "Relax Hard Consecutive-Shift & Turnaround Caps (Keep 2-Day Rest)",
                    )
                    for d in range(num_days - 4):
                        diag_model.Add(sum(roster[(n, d + w, 2)] for w in range(5)) <= 4).OnlyEnforceIf(lit_nt4)

                # Active / Duty vars for max consecutive shifts & Sandwich Law
                is_active_vars = []
                is_duty_vars = []
                for d in all_days:
                    act_var = diag_model.NewBoolVar(f"d_act_{n}_{d}")
                    if d in virtual_active:
                        diag_model.Add(act_var == 1)
                    else:
                        diag_model.Add(act_var == sum(roster[(n, d, s)] for s in range(3)))
                    is_active_vars.append(act_var)

                    duty_var = diag_model.NewBoolVar(f"d_duty_{n}_{d}")
                    if d in info["study_set"]:
                        diag_model.Add(duty_var == 1)
                    else:
                        diag_model.Add(duty_var == act_var)
                    is_duty_vars.append(duty_var)

                # Within-roster max consecutive shifts
                if max_consec < num_days:
                    lit_mc = add_assumption(
                        f"a_mc_{n}", "staff",
                        f"**{info['label']}**: Max {max_consec} consecutive shifts limit (including PD/External & sandwiched Study days)",
                        "Relax Hard Consecutive-Shift & Turnaround Caps (Keep 2-Day Rest)",
                    )
                    for a_day in range(num_days):
                        for b_day in range(a_day + max_consec, num_days):
                            diag_model.AddBoolOr(
                                [is_active_vars[a_day].Not(), is_active_vars[b_day].Not()]
                                + [is_duty_vars[k].Not() for k in range(a_day + 1, b_day)]
                            ).OnlyEnforceIf(lit_mc)

                # Prior handover rules (prior_days > 0, last_shift AM/PM -> no Night Day 0, last_shift NIGHT recovery)
                has_prior_rule = (
                    prior_days > 0
                    or last_shift in ("AM", "PM")
                    or (last_shift == "NIGHT" and not is_night_pool)
                )
                if has_prior_rule:
                    lit_prior = add_assumption(
                        f"a_prior_{n}", "staff",
                        f"**{info['label']}**: Handover rule (Prior Consecutive Days = {prior_days}, Last Shift = {last_shift or 'None'})",
                        "Relax Hard Consecutive-Shift & Turnaround Caps (Keep 2-Day Rest)",
                    )
                    if last_shift in ("AM", "PM"):
                        diag_model.Add(roster[(n, 0, 2)] == 0).OnlyEnforceIf(lit_prior)
                    if last_shift == "NIGHT" and not is_night_pool:
                        if num_days > 0:
                            for s in range(3):
                                diag_model.Add(roster[(n, 0, s)] == 0).OnlyEnforceIf(lit_prior)
                        if num_days > 1:
                            for s in range(3):
                                diag_model.Add(roster[(n, 1, s)] == 0).OnlyEnforceIf(lit_prior)
                    if prior_days > 0:
                        for b_day in range(num_days):
                            if b_day + prior_days >= max_consec:
                                diag_model.AddBoolOr(
                                    [is_active_vars[b_day].Not()]
                                    + [is_duty_vars[k].Not() for k in range(0, b_day)]
                                ).OnlyEnforceIf(lit_prior)

        diag_model.AddAssumptions(assumptions)
        diag_solver = cp_model.CpSolver()
        diag_solver.parameters.max_time_in_seconds = 3.0
        diag_status = diag_solver.Solve(diag_model)

        if diag_status == cp_model.INFEASIBLE:
            core_indices = list(diag_solver.SufficientAssumptionsForInfeasibility())
            hint_set = []
            for idx_lit in core_indices:
                meta = assumption_meta.get(idx_lit)
                if not meta:
                    continue
                cat, text, hint = meta
                if cat == "day":
                    core_days.append(text)
                elif cat == "staff":
                    core_staff.append(text)
                else:
                    core_rules.append(text)
                if hint and hint not in hint_set:
                    hint_set.append(hint)

            for hint in hint_set:
                suggestions.append(
                    f"To bend only this rule without breaking others, tick **\"{hint}\"** under **Flexible Rulesets** in the sidebar."
                )

    # Craft clear, helpful headline summary
    if staff_conflicts and not day_conflicts:
        summary = (
            f"Hard fatigue/leave conflict found for **{len(staff_conflicts)} staff member(s)** "
            f"(impossible even before filling ward shifts)."
        )
    elif day_conflicts and not staff_conflicts:
        summary = (
            f"Not enough available staff to meet minimum shift floors on **{len(day_conflicts)} day/shift slot(s)**."
        )
    elif staff_conflicts and day_conflicts:
        summary = (
            f"Found **{len(staff_conflicts)} staff handover/leave paradox(es)** and "
            f"**{len(day_conflicts)} understaffed day/shift slot(s)**."
        )
    elif core_days or core_staff:
        summary = (
            "A multi-day conflict between minimum staffing floors and staff leave/fatigue rules "
            "prevents a valid roster. The exact conflicting days and staff are listed below."
        )

    if not suggestions:
        if staff_conflicts:
            suggestions.append(
                "Double-check the listed staff member's **Prior Consecutive Days**, **PD Leave**, **Study Leave**, or **External/CNM Days**."
            )
        if day_conflicts:
            suggestions.append(
                "Review Approved Leave / Unavailable Days on the highlighted day(s), or tick **\"Allow Shifts Below Floor (Short-Staffed Mode)\"** in the sidebar to see where Agency cover is needed."
            )
        if not suggestions:
            suggestions.append(
                "Use the **Flexible Rulesets** checkboxes in the sidebar one by one to isolate which rule is blocking the roster."
            )

    return {
        "summary": summary,
        "staff_conflicts": staff_conflicts,
        "day_conflicts": day_conflicts,
        "core_days": core_days,
        "core_staff": core_staff,
        "core_rules": core_rules,
        "suggestions": suggestions,
    }


# ----------------------------------------
# 3. STREAMLIT USER INTERFACE
# ----------------------------------------
def check_password():
    # 1. CHANGE YOUR PASSWORD HERE
    APP_PASSWORD = st.secrets["app_password"]

    def password_entered():
        if st.session_state["password"] == APP_PASSWORD:
            st.session_state["password_correct"] = True
            del st.session_state["password"]  # Don't keep the password in memory
        else:
            st.session_state["password_correct"] = False

    if "password_correct" not in st.session_state:
        # First run, show input for password
        st.title("🔒 Ward Rostering Engine")
        st.text_input(
            "Please enter the password to access the engine:",
            type="password",
            on_change=password_entered,
            key="password",
        )
        return False
    elif not st.session_state["password_correct"]:
        # Password incorrect, show error
        st.title("🔒 Ward Rostering Engine")
        st.text_input(
            "Please enter the password to access the engine:",
            type="password",
            on_change=password_entered,
            key="password",
        )
        st.error("🚨 Incorrect password. Please try again.")
        return False
    else:
        # Password correct
        return True


def build_column_config():
    return {
        "ID": st.column_config.TextColumn("ID"),
        "Role": st.column_config.SelectboxColumn(
            "Role", options=["ANUM", "RN (In Charge)", "RN", "EN/Learner"]
        ),
        "Gender": st.column_config.SelectboxColumn("Gender", options=["Female", "Male"]),
        "Night_Pool": st.column_config.CheckboxColumn("Night Pool?", default=False),
        "Prefer_Not_In_Charge": st.column_config.CheckboxColumn("Prefer Not In Charge", default=False),
        "Approved_Leave_Days": st.column_config.TextColumn(
            "Approved Leave", help="Comma-separated day numbers (e.g. 1, 2, 3)"
        ),
        "Requested_RDOs": st.column_config.TextColumn(
            "RDOs", help="Comma-separated day numbers (e.g. 5, 6)"
        ),
        "EFT": st.column_config.NumberColumn("EFT", min_value=0.1, max_value=1.0, step=0.1),
        "Prior_Consecutive_Days": st.column_config.NumberColumn(
            "Prior Consec (Negative = Days Off)", min_value=-14, max_value=14, step=1
        ),
        "Last_Shift_Type": st.column_config.SelectboxColumn(
            "Last Shift Type", options=["None", "AM", "PM", "Night"]
        ),
        "Unavailable_DOW": st.column_config.TextColumn(
            "Unavailable Days",
            help="Day numbers 1-14 (e.g. 8 for W2 Mon), week-specific (e.g. W2 Mon), or recurring weekdays (e.g. Monday, Wed)",
        ),
        "Allow_Fragmented_Shifts": st.column_config.CheckboxColumn("Allow Fragmented Shifts", default=False),
        "Entire_Roster_Leave": st.column_config.CheckboxColumn("On Leave (Entire Roster)", default=False),
        "Secondary_Role": st.column_config.SelectboxColumn(
            "Secondary Role", options=["None", "ANUM", "RN (In Charge)", "RN", "EN/Learner"]
        ),
        "Secondary_EFT": st.column_config.NumberColumn("Secondary EFT", min_value=0.0, max_value=1.0, step=0.1),
        "No_AM_DOW": st.column_config.TextColumn(
            "No AM Days", help="Day numbers (1-14), week-specific (W2 Mon), or recurring weekdays (Monday)"
        ),
        "No_PM_DOW": st.column_config.TextColumn(
            "No PM Days", help="Day numbers (1-14), week-specific (W2 Mon), or recurring weekdays (Monday)"
        ),
        "Preferred_Shift": st.column_config.SelectboxColumn(
            "Preferred Shift", options=["None", "AM", "PM", "Night"]
        ),
        "PD_Leave_Days": st.column_config.TextColumn(
            "PD Leave", help="Comma-separated day numbers (e.g. 4)"
        ),
        "Study_Leave_Days": st.column_config.TextColumn(
            "Study Leave", help="Comma-separated day numbers (e.g. 8, 9)"
        ),
        "External_Working_Days": st.column_config.TextColumn(
            "External/CNM Days", help="Comma-separated day numbers (e.g. 3, 4, 5)"
        ),
        "W1_Preferences": st.column_config.TextColumn(
            "W1 Prefs", help="e.g. Mon AM, Wed PM, or Fri"
        ),
        "W2_Preferences": st.column_config.TextColumn(
            "W2 Prefs", help="e.g. Tue AM, Thu Night, or Sat"
        ),
    }


def render_diagnostic_report(diag):
    """Display plain-English solver conflict diagnostics in Streamlit."""
    st.error(f"🚨 **Roster Generation Failed:** {diag['summary']}")

    if diag["staff_conflicts"]:
        st.markdown("#### 👤 Specific Staff Member Conflicts")
        for msg in diag["staff_conflicts"]:
            st.markdown(f"- {msg}")

    if diag["day_conflicts"]:
        st.markdown("#### 📅 Specific Day / Shift Staffing Shortages")
        for msg in diag["day_conflicts"]:
            st.markdown(f"- {msg}")

    if diag["core_days"] or diag["core_staff"] or diag["core_rules"]:
        with st.expander("🔍 Detailed Solver Conflict Breakdown (Exact Clashing Rules)", expanded=not (diag["staff_conflicts"] or diag["day_conflicts"])):
            if diag["core_days"]:
                st.markdown("**Conflicting Days / Shift Floors:**")
                for msg in diag["core_days"]:
                    st.markdown(f"- {msg}")
            if diag["core_staff"]:
                st.markdown("**Conflicting Staff Member Rules:**")
                for msg in diag["core_staff"]:
                    st.markdown(f"- {msg}")
            if diag["core_rules"]:
                st.markdown("**Other Ward Rules Involved:**")
                for msg in diag["core_rules"]:
                    st.markdown(f"- {msg}")

    if diag["suggestions"]:
        st.info("**💡 Suggested Next Steps:**\n" + "\n".join(f"- {s}" for s in diag["suggestions"]))


def render_audit_summary(audit_info, debug_flags):
    """Display a transparent plain-English summary of any rule exceptions used in the generated roster."""
    any_override_enabled = any(debug_flags.values())
    exceptions = []

    if audit_info.get("overflow_shifts"):
        shifts = audit_info["overflow_shifts"]
        exceptions.append(
            f"**+1 Shift Ceiling Overflow ({len(shifts)} shift(s)):** {', '.join(shifts)}"
        )
    if audit_info.get("below_floor_shifts"):
        shifts = audit_info["below_floor_shifts"]
        exceptions.append(
            f"**Below Floor Limits ({len(shifts)} shift(s)):** {', '.join(shifts)}"
        )
    if audit_info.get("en_cap_breaches"):
        shifts = audit_info["en_cap_breaches"]
        exceptions.append(
            f"**>2 EN/Learner per Shift ({len(shifts)} shift(s)):** {', '.join(shifts)}"
        )
    if audit_info.get("cross_pool_shifts"):
        shifts = audit_info["cross_pool_shifts"]
        exceptions.append(
            f"**Cross-Pool Shifts ({len(shifts)}):** {', '.join(shifts)}"
        )
    if audit_info.get("leave_overrides"):
        shifts = audit_info["leave_overrides"]
        exceptions.append(
            f"**Leave / Unavailable Overrides ({len(shifts)}):** {', '.join(shifts)}"
        )
    if audit_info.get("fatigue_overrides"):
        items = audit_info["fatigue_overrides"]
        exceptions.append(
            f"**Hard Fatigue Cap Exceptions ({len(items)}):** {', '.join(items[:8])}"
            + (f", and {len(items) - 8} more" if len(items) > 8 else "")
        )

    iso_on = audit_info.get("iso_on_list", [])
    iso_off = audit_info.get("iso_off_list", [])
    eft_var = audit_info.get("eft_variance_staff", [])

    if exceptions or any_override_enabled or iso_on or iso_off or eft_var:
        lines = []
        if exceptions:
            lines.extend(f"- {e}" for e in exceptions)
        elif any_override_enabled:
            lines.append("- No rule exceptions were needed — all standard clinical rules were met!")

        rest_parts = []
        rest_parts.append(f"Single-day shifts: **{len(iso_on)}**" + (f" ({', '.join(iso_on[:5])})" if iso_on else ""))
        rest_parts.append(f"1-day rest breaks: **{len(iso_off)}**" + (f" ({', '.join(iso_off[:5])})" if iso_off else ""))
        rest_parts.append(f"EFT variance staff: **{len(eft_var)}**" + (f" ({', '.join(eft_var[:5])})" if eft_var else ""))
        lines.append(f"- **Core Rule Integrity Check:** {' | '.join(rest_parts)}")

        if exceptions or iso_on or iso_off or eft_var:
            st.info("**📋 Rule Exceptions & Clinical Integrity Summary:**\n" + "\n".join(lines))
        else:
            st.success("**✅ Clinical Integrity Summary:**\n" + "\n".join(lines))


def run_app():
    st.set_page_config(layout="wide", page_title="Ward Rostering Engine")

    # Stop the app from loading the rest of the code if the password is wrong
    if not check_password():
        st.stop()

    st.title("Automated Ward Rostering Engine")

    conn = st.connection("gsheets", type=GSheetsConnection)
    SHEET_URL = "Ward Staff Profiles"

    if "editor_version" not in st.session_state:
        st.session_state.editor_version = 0

    if "staff_df" not in st.session_state:
        try:
            pulled_df = conn.read(spreadsheet=SHEET_URL, ttl=0).dropna(how="all")
            st.session_state.staff_df = normalize_staff_df(pulled_df)
        except Exception:
            st.session_state.staff_df = normalize_staff_df(load_initial_staff())
    else:
        st.session_state.staff_df = normalize_staff_df(st.session_state.staff_df)

    base_df = st.session_state.staff_df.reset_index(drop=True)
    fortnight_key = f"fortnight_editor_{st.session_state.editor_version}"
    profile_key = f"profile_editor_{st.session_state.editor_version}"

    # Preview merged edits for live Ward Capacity Dashboard metrics
    live_df = merge_tab_edits(
        base_df,
        st.session_state.get(fortnight_key),
        st.session_state.get(profile_key),
    )

    with st.sidebar:
        st.header("Roster Settings")
        start_date = st.date_input("Roster Start Date", datetime.date.today())
        roster_days = st.slider("Roster Length (Days)", min_value=14, max_value=182, value=14, step=7)

        st.markdown("---")
        st.header("🛠️ Flexible Rulesets")
        st.caption(
            "Each option bends **only** that specific rule by the minimum amount needed, "
            "while keeping 2-day minimum rest, block cohesion, and all other rules intact."
        )
        debug_flags = {
            "allow_ceiling_overflow": st.checkbox(
                "Allow +1 Shift Overflow (Max 6 AM/PM, 5 Night)",
                help="Use when the ward is over-contracted (low leave). Heavily penalized so 6-staff shifts only occur on the exact 1-2 days needed.",
            ),
            "relax_floor_limits": st.checkbox(
                "Allow Shifts Below Floor (Short-Staffed Mode)",
                help="Spreads unavoidable shortages gently (avoiding 0/1-staff shifts) while keeping EN/Learner caps and 2-day rest intact.",
            ),
            "relax_en_cap": st.checkbox(
                "Allow >2 EN/Learner per Shift",
                help="Only allows a 3rd EN/Learner on the exact shift(s) where RN/ANUM cover is unavailable.",
            ),
            "relax_night_pool": st.checkbox(
                "Allow Cross-Pool Shifts (Emergency Cover)",
                help="Heavily penalized so only the minimum cross-pool shifts needed are scheduled.",
            ),
            "relax_fatigue": st.checkbox(
                "Relax Hard Consecutive-Shift & Turnaround Caps (Keep 2-Day Rest)",
                help="Softens hard consecutive/turnaround caps only where unavoidable, while still enforcing 2-day minimum rest and no single-day shifts.",
            ),
            "relax_eft": st.checkbox(
                "Allow Flexible EFT Targets (Softened)",
                help="Softens EFT from strict to flexible while still keeping staff close to contracted shifts.",
            ),
            "relax_leave": st.checkbox(
                "Allow Working on Leave / Unavailable Days (Last Resort)",
                help="Heavily penalized (60,000 pts) so leave is only overridden if mathematically unavoidable.",
            ),
            "ignore_leadership": st.checkbox(
                "Relax Leadership & Gender Mix Penalties",
                help="Disables soft leadership and female-on-shift penalties.",
            ),
        }

    # --- WARD CAPACITY DASHBOARD ---
    def parse_days_length(day_string):
        if pd.isna(day_string) or str(day_string).strip() == "" or str(day_string).strip().lower() == "nan":
            return 0
        try:
            return len([int(x.strip()) - 1 for x in str(day_string).split(",")])
        except ValueError:
            return 0

    total_day_shifts_needed = 0
    total_night_shifts_needed = 0
    total_night_eft = 0.0

    for _, row in live_df.iterrows():
        if row["Entire_Roster_Leave"]:
            continue

        primary_eft = float(row["EFT"])
        secondary_eft = float(row["Secondary_EFT"])
        total_eft = primary_eft + secondary_eft

        if row["Night_Pool"]:
            total_night_eft += total_eft
            shift_len = 10.0
        else:
            shift_len = 8.0

        base_shifts_raw = (total_eft * 80.0) / shift_len
        base_shifts_rounded = math.ceil(base_shifts_raw)

        valid_leave = parse_days_length(row["Approved_Leave_Days"])
        pd_leave = parse_days_length(row["PD_Leave_Days"])
        study_leave_new = parse_days_length(row["Study_Leave_Days"])

        fraction = max(0.0, (14 - valid_leave) / 14)
        clinical = int(math.floor(base_shifts_rounded * fraction + 0.5))
        target = max(0, clinical - pd_leave - study_leave_new)

        if row["Night_Pool"]:
            total_night_shifts_needed += target
        else:
            total_day_shifts_needed += target

    day_capacity = 168 if debug_flags["allow_ceiling_overflow"] else 140
    night_capacity = 70 if debug_flags["allow_ceiling_overflow"] else 56

    col_a, col_b, col_c = st.columns(3)
    col_a.metric(
        "Total Day Shifts Contracted",
        total_day_shifts_needed,
        delta=f"{day_capacity - total_day_shifts_needed} Empty Ward Slots"
        + (" (Overflow Cap)" if debug_flags["allow_ceiling_overflow"] else ""),
        delta_color="normal" if day_capacity >= total_day_shifts_needed else "inverse",
    )
    col_b.metric(
        "Total Night Shifts Contracted",
        total_night_shifts_needed,
        delta=f"{night_capacity - total_night_shifts_needed} Empty Ward Slots"
        + (" (Overflow Cap)" if debug_flags["allow_ceiling_overflow"] else ""),
        delta_color="normal" if night_capacity >= total_night_shifts_needed else "inverse",
    )

    if total_night_eft > 6.3:
        eft_color = "🟢"
        eft_status = "Optimal"
    elif total_night_eft >= 5.5:
        eft_color = "🟠"
        eft_status = "Borderline"
    else:
        eft_color = "🔴"
        eft_status = "Critical Shortage"

    col_c.metric(f"{eft_color} Night Pool Capacity", f"{total_night_eft:.2f} EFT", delta=eft_status, delta_color="off")

    if total_day_shifts_needed > 140 or total_night_shifts_needed > 56:
        if not debug_flags["allow_ceiling_overflow"]:
            st.warning(
                "⚠️ **Ward Over-Contracted:** Contracted shifts exceed the standard ward cap (140 Day / 56 Night). "
                "Tick **\"Allow +1 Shift Overflow (Max 6 AM/PM, 5 Night)\"** under **Flexible Rulesets** in the sidebar "
                "to permit 6-staff shifts only on the minimum days needed without breaking other rules."
            )
        elif total_day_shifts_needed <= 168 and total_night_shifts_needed <= 70:
            st.info(
                "ℹ️ **+1 Shift Overflow Mode Active:** Up to 6 AM/PM or 5 Night staff will be rostered only on the "
                "minimum shifts required to meet contracted EFT, while keeping all other clinical rules intact."
            )
        else:
            st.error(
                "🚨 **WARNING: Ward Over-Contracted Even With +1 Overflow!** Contracted shifts exceed the +1 overflow "
                "capacity (168 Day / 70 Night). Request additional leave or also tick **\"Allow Flexible EFT Targets (Softened)\"**."
            )
    # -----------------------------------

    st.markdown("---")

    st.subheader("Staff Pool Management")

    column_config = build_column_config()
    extra_sheet_cols = [
        c for c in base_df.columns if c not in FORTNIGHT_COLUMNS and c not in PROFILE_COLUMNS
    ]
    tab2_columns = PROFILE_COLUMNS + extra_sheet_cols

    tab1, tab2 = st.tabs(["Fortnight Roster Inputs", "Permanent Staff Profiles"])

    with tab1:
        st.caption(
            "Edit fortnightly leave, RDOs, W1/W2 preferences, and handover fields here. "
            "To add/remove staff or edit permanent details (ID, Role, EFT, Night Pool), use the **Permanent Staff Profiles** tab."
        )
        pending_profile_state = st.session_state.get(profile_key, {})
        if pending_profile_state.get("added_rows") or pending_profile_state.get("deleted_rows"):
            st.info(
                "ℹ️ You have unsaved staff additions or removals in **Permanent Staff Profiles**. "
                "Click **Save Staff Profiles** to sync them into this tab (all edits will be preserved)."
            )
        st.data_editor(
            base_df[FORTNIGHT_COLUMNS],
            key=fortnight_key,
            num_rows="fixed",
            disabled=["ID", "Role"],
            use_container_width=True,
            column_config=column_config,
        )

    with tab2:
        st.caption(
            "Manage permanent staff contracts, roles, Night Pool status, recurring unavailable days, "
            "and add or remove staff rows."
        )
        st.data_editor(
            base_df[tab2_columns],
            key=profile_key,
            num_rows="dynamic",
            use_container_width=True,
            column_config=column_config,
        )

    # Combine all edits from both tabs into a complete DataFrame preserving all Google Sheet columns
    edited_df = merge_tab_edits(
        base_df,
        st.session_state.get(fortnight_key),
        st.session_state.get(profile_key),
    )

    if st.session_state.get("save_flash_msg"):
        st.success(st.session_state.pop("save_flash_msg"))

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save Staff Profiles"):
            with st.spinner("Saving securely..."):
                save_df = edited_df.copy()
                for col in BOOL_COLS:
                    if col in save_df.columns:
                        save_df[col] = save_df[col].astype(str).str.upper()
                try:
                    conn.update(spreadsheet=SHEET_URL, data=save_df)
                    st.session_state.staff_df = edited_df.copy()
                    st.session_state.editor_version += 1
                    st.session_state.save_flash_msg = "Saved to Cloud! (All columns preserved safely.)"
                    st.rerun()
                except Exception as e:
                    st.error(f"🚨 Failed to save to Google Sheets: {e}")

    with col2:
        if st.button("🔄 Sync from Google Sheet"):
            if "staff_df" in st.session_state:
                del st.session_state["staff_df"]
            st.session_state.editor_version += 1
            st.rerun()

    if st.button("Generate Roster", type="primary"):
        # --- PRE-FLIGHT CHECK ---
        preflight_errors, preflight_warnings = validate_roster_inputs(edited_df, roster_days, start_date)

        if preflight_warnings:
            st.warning(
                "**⚠️ Pre-Flight Heads-Up (Roster will still run):**\n"
                + "\n".join(f"- {w}" for w in preflight_warnings)
            )

        if preflight_errors:
            st.error(
                f"🛑 **Pre-Flight Check Failed ({len(preflight_errors)} issue(s) found):** "
                "Please fix the typos or invalid entries below before generating the roster:\n"
                + "\n".join(f"- {err}" for err in preflight_errors)
            )
        else:
            with st.spinner("Calculating optimal shifts..."):
                result_df, tally_df, solver_status, audit_info = solve_roster(
                    edited_df, roster_days, start_date, debug_flags
                )
                if result_df is not None:
                    st.success("Roster Generated Successfully!")
                    render_audit_summary(audit_info, debug_flags)

                    st.subheader("📋 Staff Contract Tally")
                    st.dataframe(tally_df, use_container_width=True)

                    st.subheader("🏥 Final Ward Roster")
                    st.dataframe(result_df, use_container_width=True)

                    try:
                        buffer = io.BytesIO()
                        with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
                            result_df.to_excel(writer, sheet_name="Ward Roster", index=False)
                            tally_df.to_excel(writer, sheet_name="Staff Tally", index=False)

                        st.download_button(
                            label="📥 Download Complete Spreadsheet (Excel)",
                            data=buffer.getvalue(),
                            file_name="ward_roster_complete.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        )
                    except ImportError:
                        st.info(
                            "💡 Tip: Run `pip install xlsxwriter` in your terminal to get a multi-tab Excel file. "
                            "Falling back to a combined CSV."
                        )
                        csv_roster = result_df.to_csv(index=False)
                        csv_tally = tally_df.to_csv(index=False)
                        combined_csv = f"WARD ROSTER\n{csv_roster}\n\nSTAFF CONTRACT TALLY\n{csv_tally}"

                        st.download_button(
                            label="📥 Download Combined Spreadsheet (CSV)",
                            data=combined_csv.encode("utf-8"),
                            file_name="ward_roster_combined.csv",
                            mime="text/csv",
                        )
                else:
                    diag = diagnose_infeasibility(
                        edited_df, roster_days, start_date, debug_flags, solver_status=solver_status
                    )
                    render_diagnostic_report(diag)


if __name__ == "__main__":
    run_app()


