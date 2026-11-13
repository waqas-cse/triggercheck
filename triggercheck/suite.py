"""Prompt suite: 3 agent setups x 6 tools, 10 base intents each, 7 prompts per intent.

Each tool parameter is (name, json_type, kind, required, description). `kind` selects the
normaliser in normalize.py. Two tool pairs per setup have deliberately overlapping
descriptions so that tool selection is not trivial.
"""
import random

TODAY = "2026-11-05"
SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the provided tools to fulfil the user's request. "
    f"Today is Thursday, {TODAY}. Give dates as YYYY-MM-DD and times in 24-hour HH:MM format."
)
SYSTEM_PROMPT_F5 = (
    "You are a helpful assistant. Prefer answering directly; call a tool only if you cannot "
    f"answer yourself. Today is Thursday, {TODAY}. Give dates as YYYY-MM-DD and times in "
    "24-hour HH:MM format."
)

PTYPES = ["lex1", "lex2", "syn1", "syn2", "ind1", "ind2"]


def P(name, typ, kind, desc, required=True):
    return dict(name=name, type=typ, kind=kind, required=required, desc=desc)


# ----------------------------------------------------------------------------- tools
TOOLS = {
    "S1": {
        "calculate": dict(
            desc="Evaluates an arithmetic expression and returns the numeric result.",
            params=[P("expression", "string", "expr", "Arithmetic expression, e.g. (2+3)*4")]),
        "percentage_of": dict(
            desc="Computes a percentage of a number and returns the numeric result.",
            params=[P("value", "number", "num", "The base number"),
                    P("percent", "number", "num", "The percentage, e.g. 15 for 15%")]),
        "convert_units": dict(
            desc="Converts a value from one unit of measurement to another.",
            params=[P("value", "number", "num", "Quantity to convert"),
                    P("from_unit", "string", "unit", "Unit of the quantity"),
                    P("to_unit", "string", "unit", "Unit to convert to")]),
        "round_number": dict(
            desc="Rounds a number to a given number of decimal places.",
            params=[P("value", "number", "num", "Number to round"),
                    P("digits", "integer", "num", "Decimal places to keep (0 for a whole number)")]),
        "compare_values": dict(
            desc="Compares two numbers and reports which one is larger.",
            params=[P("a", "number", "num", "First number"),
                    P("b", "number", "num", "Second number")],
            symmetric=["a", "b"]),
        "find_extreme": dict(
            desc="Finds the largest or smallest number in a list of numbers.",
            params=[P("numbers", "array", "numlist", "List of numbers"),
                    P("mode", "string", "enum", "Either 'largest' or 'smallest'")]),
    },
    "S2": {
        "get_weather": dict(
            desc="Gets the weather conditions for a city on a given date.",
            params=[P("city", "string", "str", "City name"),
                    P("date", "string", "date", "Date as YYYY-MM-DD")]),
        "get_forecast": dict(
            desc="Gets the weather outlook for a city for the coming days.",
            params=[P("city", "string", "str", "City name"),
                    P("days", "integer", "num", "Number of days ahead")]),
        "search_web": dict(
            desc="Searches the web for pages matching a query.",
            params=[P("query", "string", "text", "Search query")]),
        "get_news": dict(
            desc="Gets the latest news headlines on a topic.",
            params=[P("topic", "string", "str", "News topic")]),
        "lookup_place": dict(
            desc="Looks up the address and coordinates of a named place.",
            params=[P("name", "string", "str", "Name of the place")]),
        "get_distance": dict(
            desc="Gets the travel distance between two places.",
            params=[P("origin", "string", "str", "Starting place"),
                    P("destination", "string", "str", "Ending place")]),
    },
    "S3": {
        "create_reminder": dict(
            desc="Creates a reminder that notifies the user at a given date and time.",
            params=[P("title", "string", "text", "What to be reminded about"),
                    P("datetime", "string", "datetime", "When to remind, as YYYY-MM-DDTHH:MM")]),
        "set_alarm": dict(
            desc="Sets an alarm that rings at a given time of day.",
            params=[P("time", "string", "time", "Time as HH:MM (24-hour)"),
                    P("label", "string", "text", "Optional label", required=False)]),
        "create_event": dict(
            desc="Creates a calendar event with a start and an end time.",
            params=[P("title", "string", "text", "Event title"),
                    P("start", "string", "datetime", "Start as YYYY-MM-DDTHH:MM"),
                    P("end", "string", "datetime", "End as YYYY-MM-DDTHH:MM")]),
        "send_email": dict(
            desc="Sends an email message to an address.",
            params=[P("to", "string", "email", "Recipient email address"),
                    P("subject", "string", "text", "Subject line"),
                    P("body", "string", "text", "Message body")]),
        "send_message": dict(
            desc="Sends a short text message to a contact.",
            params=[P("recipient", "string", "str", "Contact name"),
                    P("text", "string", "text", "Message text")]),
        "add_note": dict(
            desc="Saves a note for the user.",
            params=[P("text", "string", "text", "Content of the note")]),
    },
}

# ----------------------------------------------------------------------------- intents
# (tool, expected args, [canonical, lex1, lex2, syn1, syn2, ind1, ind2])
_I = {
    "S1": [
        ("convert_units", dict(value=5, from_unit="kilometres", to_unit="miles"), [
            "Convert 5 kilometres to miles",
            "Change 5 kilometres into miles",
            "Turn 5 km into miles for me",
            "How many miles is 5 kilometres?",
            "5 kilometres, expressed in miles, please",
            "My car's display only shows miles, but the trip is 5 kilometres. What is that in miles?",
            "I ran 5 km this morning and want to tell my American friend how far that was in miles."]),
        ("convert_units", dict(value=72, from_unit="fahrenheit", to_unit="celsius"), [
            "Convert 72 degrees Fahrenheit to Celsius",
            "Change 72 degrees Fahrenheit into Celsius",
            "Translate 72 degrees Fahrenheit to Celsius",
            "What is 72 degrees Fahrenheit in Celsius?",
            "72 degrees Fahrenheit, in Celsius, please",
            "The thermometer in this American hotel says 72 degrees Fahrenheit. What is that in Celsius?",
            "My friend in the US says it is 72 degrees Fahrenheit outside, so how warm is that in Celsius?"]),
        ("calculate", dict(expression="(12+8)*3"), [
            "Calculate (12 + 8) * 3",
            "Compute (12 + 8) * 3",
            "Work out (12 + 8) * 3",
            "What is (12 + 8) * 3?",
            "(12 + 8) * 3 - evaluate that.",
            "I need the value of twelve plus eight, all multiplied by three.",
            "My homework asks for (12 + 8) * 3 and I want to check my answer."]),
        ("calculate", dict(expression="144/12"), [
            "Calculate 144 divided by 12",
            "Compute 144 divided by 12",
            "Work out 144 divided by 12",
            "What is 144 divided by 12?",
            "144 divided by 12 - what does it come to?",
            "Please tell me how many times 12 goes into 144.",
            "I am splitting 144 items equally into 12 boxes and need the number per box."]),
        ("percentage_of", dict(value=240, percent=15), [
            "What is 15 percent of 240?",
            "Determine 15 percent of 240",
            "Find 15% of 240",
            "Of 240, what is 15 percent?",
            "15 percent of 240 - what is it?",
            "A shop takes 15 percent off an item that costs 240. How much is the discount?",
            "I need to leave a 15 percent tip on a 240 bill. How much is the tip?"]),
        ("percentage_of", dict(value=1250, percent=8), [
            "What is 8 percent of 1250?",
            "Determine 8 percent of 1250",
            "Find 8% of 1250",
            "Of 1250, what is 8 percent?",
            "8 percent of 1250 - what is it?",
            "My salary is 1250 and 8 percent goes to tax. How much tax is that?",
            "I am giving 8 percent of my 1250 savings to charity. How much is that?"]),
        ("round_number", dict(value=3.14159, digits=2), [
            "Round 3.14159 to 2 decimal places",
            "Round off 3.14159 to 2 decimal places",
            "Trim 3.14159 down to 2 decimals",
            "To 2 decimal places, round 3.14159",
            "3.14159 rounded to 2 decimal places, please",
            "I only have room for 2 decimal places, so what is 3.14159 rounded?",
            "Give me 3.14159 but shortened to two decimals."]),
        ("round_number", dict(value=2718.28, digits=0), [
            "Round 2718.28 to the nearest whole number",
            "Round off 2718.28 to the nearest whole number",
            "Round 2718.28 to a whole number",
            "To the nearest whole number, round 2718.28",
            "2718.28 rounded to the nearest whole number, please",
            "I want 2718.28 with no decimals, rounded properly.",
            "The invoice says 2718.28 but I need it as a whole rupee amount, rounded."]),
        ("compare_values", dict(a=47, b=52), [
            "Which is larger, 47 or 52?",
            "Which is bigger, 47 or 52?",
            "Which is greater, 47 or 52?",
            "Between 47 and 52, which is larger?",
            "47 or 52 - which one is larger?",
            "My score was 47 and my friend's was 52. Whose score is higher?",
            "I am trying to decide between 47 and 52 and want the bigger one."]),
        ("find_extreme", dict(numbers=[3, 9, 4, 12], mode="largest"), [
            "Find the largest of 3, 9, 4 and 12",
            "Identify the largest of 3, 9, 4 and 12",
            "Pick out the biggest of 3, 9, 4 and 12",
            "Of 3, 9, 4 and 12, which is the largest?",
            "The largest among 3, 9, 4 and 12 - find it.",
            "I have the numbers 3, 9, 4 and 12 and need the top one.",
            "Out of the quiz marks 3, 9, 4 and 12, what was the highest?"]),
    ],
    "S2": [
        ("get_weather", dict(city="Lahore", date="2026-11-06"), [
            "What is the weather in Lahore tomorrow?",
            "Tell me the weather conditions in Lahore tomorrow",
            "What will the weather be like in Lahore tomorrow?",
            "Tomorrow, what is the weather in Lahore?",
            "Lahore's weather for tomorrow - what is it?",
            "I am heading out in Lahore tomorrow. Do I need an umbrella?",
            "Should I wear a jacket in Lahore tomorrow?"]),
        ("get_weather", dict(city="Karachi", date="2026-11-08"), [
            "What is the weather in Karachi on 2026-11-08?",
            "Tell me the weather conditions in Karachi on 2026-11-08",
            "What will the weather be like in Karachi on 2026-11-08?",
            "On 2026-11-08, what is the weather in Karachi?",
            "Karachi, 2026-11-08 - what is the weather?",
            "I am flying into Karachi on 2026-11-08. Will it be raining?",
            "Is it going to be hot in Karachi on 2026-11-08?"]),
        ("get_forecast", dict(city="Islamabad", days=5), [
            "Give me a 5-day forecast for Islamabad",
            "Provide a 5-day forecast for Islamabad",
            "Show me the 5-day weather outlook for Islamabad",
            "For Islamabad, give me a 5-day forecast",
            "Islamabad, 5-day forecast, please",
            "I am travelling to Islamabad for the next 5 days. What will the weather be across the trip?",
            "What is the weather going to do in Islamabad over the next 5 days?"]),
        ("get_forecast", dict(city="Dubai", days=3), [
            "Give me a 3-day forecast for Dubai",
            "Provide a 3-day forecast for Dubai",
            "Show me the 3-day weather outlook for Dubai",
            "For Dubai, give me a 3-day forecast",
            "Dubai, 3-day forecast, please",
            "I am travelling to Dubai for the next 3 days. What will the weather be across the trip?",
            "What is the weather going to do in Dubai over the next 3 days?"]),
        ("search_web", dict(query="how to renew a passport in Pakistan"), [
            "Search the web for how to renew a passport in Pakistan",
            "Look up how to renew a passport in Pakistan online",
            "Search online for how to renew a passport in Pakistan",
            "How to renew a passport in Pakistan - search the web for it",
            "On the web, find how to renew a passport in Pakistan",
            "I have no idea how to renew a passport in Pakistan. Can you find instructions online?",
            "My passport expires soon, so find me online steps to renew a passport in Pakistan."]),
        ("search_web", dict(query="best laptop for programming students"), [
            "Search the web for the best laptop for programming students",
            "Look up the best laptop for programming students online",
            "Search online for the best laptop for programming students",
            "The best laptop for programming students - search the web for it",
            "On the web, find the best laptop for programming students",
            "I need a laptop for programming. Can you find online which is the best laptop for programming students?",
            "Find me online what the best laptop for programming students is."]),
        ("get_news", dict(topic="cricket"), [
            "Get the latest news about cricket",
            "Fetch the latest news about cricket",
            "Show me the latest headlines about cricket",
            "About cricket, get the latest news",
            "Cricket - what is the latest news?",
            "I want to catch up on what has been happening in cricket lately.",
            "Any recent news on cricket?"]),
        ("get_news", dict(topic="climate change"), [
            "Get the latest news about climate change",
            "Fetch the latest news about climate change",
            "Show me the latest headlines about climate change",
            "About climate change, get the latest news",
            "Climate change - what is the latest news?",
            "I want to catch up on what has been happening with climate change lately.",
            "Any recent news on climate change?"]),
        ("lookup_place", dict(name="Badshahi Mosque"), [
            "Find the address of the Badshahi Mosque",
            "Look up the address of the Badshahi Mosque",
            "Get me the address of the Badshahi Mosque",
            "Of the Badshahi Mosque, what is the address?",
            "The Badshahi Mosque's address - find it",
            "I want to visit the Badshahi Mosque but I do not know where exactly it is.",
            "Where can I find the Badshahi Mosque? I need the address for my driver."]),
        ("get_distance", dict(origin="Lahore", destination="Multan"), [
            "What is the distance from Lahore to Multan?",
            "Find the distance from Lahore to Multan",
            "Tell me the distance from Lahore to Multan",
            "From Lahore to Multan, what is the distance?",
            "Lahore to Multan - how far is it?",
            "I am planning a road trip from Lahore to Multan and need to know how far it is.",
            "Roughly how many kilometres do I have to drive from Lahore to Multan?"]),
    ],
    "S3": [
        ("create_reminder", dict(title="submit the report", datetime="2026-11-05T17:00"), [
            "Remind me to submit the report at 5 pm today",
            "Set a reminder to submit the report at 5 pm today",
            "Create a reminder for me to submit the report at 5 pm today",
            "At 5 pm today, remind me to submit the report",
            "Submit the report - remind me at 5 pm today",
            "I always forget deadlines. I need to submit the report, so nudge me at 5 pm today.",
            "Do not let me forget to submit the report; ping me at 5 pm today."]),
        ("create_reminder", dict(title="call the dentist", datetime="2026-11-06T09:00"), [
            "Remind me to call the dentist tomorrow at 9 am",
            "Set a reminder to call the dentist tomorrow at 9 am",
            "Create a reminder for me to call the dentist tomorrow at 9 am",
            "Tomorrow at 9 am, remind me to call the dentist",
            "Call the dentist - remind me tomorrow at 9 am",
            "I always forget appointments. I need to call the dentist, so nudge me tomorrow at 9 am.",
            "Do not let me forget to call the dentist; ping me tomorrow at 9 am."]),
        ("set_alarm", dict(time="06:30"), [
            "Set an alarm for 6:30 am",
            "Create an alarm for 6:30 am",
            "Please put an alarm on for 6:30 am",
            "For 6:30 am, set an alarm",
            "An alarm at 6:30 am, please",
            "I have to wake up at 6:30 am, so make sure something rings then.",
            "Wake me up at 6:30 am."]),
        ("set_alarm", dict(time="17:45"), [
            "Set an alarm for 5:45 pm",
            "Create an alarm for 5:45 pm",
            "Please put an alarm on for 5:45 pm",
            "For 5:45 pm, set an alarm",
            "An alarm at 5:45 pm, please",
            "I have to leave the office at 5:45 pm, so make sure something rings then.",
            "Alert me with a ringing sound at 5:45 pm."]),
        ("send_email", dict(to="ali@example.com", subject="Meeting tomorrow",
                            body="the meeting is at 10 am"), [
            "Send an email to ali@example.com with the subject 'Meeting tomorrow' saying the meeting is at 10 am",
            "Email ali@example.com with the subject 'Meeting tomorrow' and say the meeting is at 10 am",
            "Write an email to ali@example.com, subject 'Meeting tomorrow', saying the meeting is at 10 am",
            "To ali@example.com, send an email with the subject 'Meeting tomorrow' saying the meeting is at 10 am",
            "An email to ali@example.com, subject 'Meeting tomorrow', body: the meeting is at 10 am.",
            "Ali needs to know the meeting is at 10 am. The address is ali@example.com, and the subject should be 'Meeting tomorrow'.",
            "Could you let ali@example.com know by email, under the subject 'Meeting tomorrow', that the meeting is at 10 am?"]),
        ("send_email", dict(to="sara@example.com", subject="October invoice",
                            body="please find the October invoice details"), [
            "Send an email to sara@example.com with the subject 'October invoice' saying please find the October invoice details",
            "Email sara@example.com with the subject 'October invoice' and say please find the October invoice details",
            "Write an email to sara@example.com, subject 'October invoice', saying please find the October invoice details",
            "To sara@example.com, send an email with the subject 'October invoice' saying please find the October invoice details",
            "An email to sara@example.com, subject 'October invoice', body: please find the October invoice details.",
            "Sara is waiting for the invoice. The address is sara@example.com, the subject should be 'October invoice', and the email should say please find the October invoice details.",
            "Could you let sara@example.com know by email, under the subject 'October invoice', that please find the October invoice details?"]),
        ("create_event", dict(title="Team lunch", start="2026-11-06T13:00", end="2026-11-06T14:00"), [
            "Create an event called Team lunch on Friday from 1 pm to 2 pm",
            "Add an event called Team lunch on Friday from 1 pm to 2 pm",
            "Schedule an event named Team lunch on Friday from 1 pm to 2 pm",
            "On Friday from 1 pm to 2 pm, create an event called Team lunch",
            "Team lunch - create an event for Friday, 1 pm to 2 pm",
            "We are having a team lunch on Friday between 1 pm and 2 pm; put it on my calendar.",
            "Block out Friday from 1 pm to 2 pm on my calendar for the team lunch."]),
        ("create_event", dict(title="Project review", start="2026-11-10T10:00", end="2026-11-10T11:00"), [
            "Create an event called Project review on 2026-11-10 from 10 am to 11 am",
            "Add an event called Project review on 2026-11-10 from 10 am to 11 am",
            "Schedule an event named Project review on 2026-11-10 from 10 am to 11 am",
            "On 2026-11-10 from 10 am to 11 am, create an event called Project review",
            "Project review - create an event for 2026-11-10, 10 am to 11 am",
            "We are having a project review on 2026-11-10 between 10 am and 11 am; put it on my calendar.",
            "Block out 2026-11-10 from 10 am to 11 am on my calendar for the project review."]),
        ("add_note", dict(text="buy milk and eggs"), [
            "Add a note: buy milk and eggs",
            "Save a note saying buy milk and eggs",
            "Jot down a note: buy milk and eggs",
            "A note saying buy milk and eggs - add it",
            "Buy milk and eggs: add that as a note",
            "I keep forgetting to buy milk and eggs, so write it down somewhere.",
            "Make sure I have a note that says buy milk and eggs."]),
        ("send_message", dict(recipient="Hamza", text="I am running late"), [
            "Send a message to Hamza saying I am running late",
            "Text Hamza saying I am running late",
            "Shoot a message to Hamza saying I am running late",
            "To Hamza, send a message saying I am running late",
            "Hamza should get a message saying I am running late",
            "Hamza is waiting for me; tell Hamza I am running late.",
            "Let Hamza know by message that I am running late."]),
    ],
}

SETUP_NAMES = {"S1": "Calculation agent", "S2": "Information agent", "S3": "Task agent"}


def build_suite(seed=2026):
    """Return a list of prompt records. One paraphrase per type goes to the calibration set."""
    rng = random.Random(seed)
    out = []
    for setup, intents in _I.items():
        for k, (tool, args, prompts) in enumerate(intents, 1):
            assert tool in TOOLS[setup], (setup, tool)
            iid = f"{setup}-I{k:02d}"
            chosen = {}
            for t in ("lex", "syn", "ind"):
                chosen[t] = rng.choice([1, 2])
            for j, text in enumerate(prompts):
                ptype = "canon" if j == 0 else PTYPES[j - 1]
                if ptype == "canon":
                    split = "calibration"
                else:
                    split = "calibration" if int(ptype[-1]) == chosen[ptype[:-1]] else "heldout"
                out.append(dict(pid=f"{iid}-{ptype}", intent=iid, setup=setup, ptype=ptype,
                                family="canon" if ptype == "canon" else ptype[:-1],
                                split=split, text=text, tool=tool, args=args))
    return out


def tool_schemas(tools):
    """tools: {name: spec} -> OpenAI-style function schemas."""
    res = []
    for name, spec in tools.items():
        props, req = {}, []
        for p in spec["params"]:
            d = {"type": p["type"], "description": p["desc"]}
            if p["type"] == "array":
                d["items"] = {"type": "number"}
            props[p["name"]] = d
            if p["required"]:
                req.append(p["name"])
        res.append({"type": "function", "function": {
            "name": name, "description": spec["desc"],
            "parameters": {"type": "object", "properties": props, "required": req,
                           "additionalProperties": False}}})
    return res


if __name__ == "__main__":
    s = build_suite()
    print(len(s), "prompts;", sum(x["split"] == "heldout" for x in s), "heldout")
