"""Agent configurations: the unchanged baseline and the seeded faults F1-F5 (F6 is a model swap)."""
import copy

from .suite import SYSTEM_PROMPT, SYSTEM_PROMPT_F5, TOOLS, P

FAULTS = ["F1", "F2", "F3", "F4", "F5", "F6"]
FAULT_DESC = {
    "F1": "ambiguous rewrite of one tool description",
    "F2": "renamed parameter",
    "F3": "new required parameter",
    "F4": "two tool descriptions made overlapping",
    "F5": "changed system-prompt wording",
    "F6": "model version swap",
}


def base_config(setup):
    return dict(id=f"{setup}-base", setup=setup, tools=copy.deepcopy(TOOLS[setup]),
                system=SYSTEM_PROMPT, alias={})


def make_config(setup, fault=None):
    """Return a config dict. alias maps {tool: {new param name: original name}}."""
    c = base_config(setup)
    if fault in (None, "F6"):
        return c
    c["id"] = f"{setup}-{fault}"
    t = c["tools"]
    if fault == "F1":
        tool = {"S1": "convert_units", "S2": "get_news", "S3": "set_alarm"}[setup]
        t[tool]["desc"] = "Handles requests of this kind for the user."
    elif fault == "F2":
        tool, old, new = {"S1": ("round_number", "digits", "places"),
                          "S2": ("get_weather", "city", "location"),
                          "S3": ("create_reminder", "datetime", "remind_at")}[setup]
        for p in t[tool]["params"]:
            if p["name"] == old:
                p["name"] = new
        c["alias"] = {tool: {new: old}}
    elif fault == "F3":
        tool, p = {"S1": ("convert_units", P("precision", "integer", "num", "Decimal places in the result")),
                   "S2": ("get_weather", P("units", "string", "enum", "Either 'celsius' or 'fahrenheit'")),
                   "S3": ("create_reminder", P("priority", "string", "enum", "One of 'low', 'normal', 'high'"))}[setup]
        t[tool]["params"].append(p)
    elif fault == "F4":
        a, b = {"S1": ("find_extreme", "compare_values"),
                "S2": ("get_forecast", "get_weather"),
                "S3": ("send_message", "send_email")}[setup]
        t[a]["desc"] = t[b]["desc"]
    elif fault == "F5":
        c["system"] = SYSTEM_PROMPT_F5
    return c
