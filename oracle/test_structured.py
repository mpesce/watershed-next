#!/usr/bin/env python3
"""Structured-output measurement: valid-JSON rate and valid-tool-call rate over 50
prompts, greedy, at the engine's 4-bit weights.

  json   25 prompts: a system line asks for one JSON object matching a schema, effort "off".
         valid JSON   = the answer parses with json.loads (strict: nothing but the object; also
                        reported after stripping a ``` fence)
         schema-valid = it also satisfies the schema (types, required, enum, no extra keys, items)
  tool   25 prompts: six tools offered, each question needs exactly one call, effort "low".
         valid call   = parse_assistant_response_ids finds a call, the name is an offered tool and
                        the arguments are a JSON object that satisfies that tool's schema
         right tool   = the call is to the tool the question needs

Replies are parsed by id with the official parser (never re-encoded), as in test_generation.py.
Usage: test_structured.py --model DIR --engine PATH --encoder encoding_qwen4.py [--engine-args=--gpu]
                          [--keep DIR] [--only json|tool]
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_chat_encode import HFTok  # noqa: E402
from test_generation import generate, load_encoder, parse  # noqa: E402


def check_schema(v, s, path="$"):
    """Errors of v against the JSON Schema subset used here."""
    t = s.get("type")
    tmap = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}

    def is_type(tt):
        if tt == "integer":
            return isinstance(v, int) and not isinstance(v, bool)
        if tt == "number":
            return isinstance(v, (int, float)) and not isinstance(v, bool)
        return isinstance(v, tmap[tt])
    ok = not t or (any(is_type(x) for x in t) if isinstance(t, list) else is_type(t))
    if isinstance(t, list):
        t = next((x for x in t if is_type(x)), t)
    if not ok:
        return [f"{path}: expected {t}, got {type(v).__name__}"]
    err = []
    if "enum" in s and v not in s["enum"]:
        err.append(f"{path}: {v!r} not in enum")
    if t == "object":
        props = s.get("properties", {})
        err += [f"{path}: missing {k}" for k in s.get("required", []) if k not in v]
        if s.get("additionalProperties") is False:
            err += [f"{path}: unexpected key {k}" for k in v if k not in props]
        for k, sub in props.items():
            if k in v:
                err += check_schema(v[k], sub, f"{path}.{k}")
    if t == "array":
        if len(v) < s.get("minItems", 0):
            err.append(f"{path}: fewer than {s['minItems']} items")
        if "items" in s:
            for i, x in enumerate(v):
                err += check_schema(x, s["items"], f"{path}[{i}]")
    return err


def obj(props, required=None):
    return {"type": "object", "properties": props, "required": required or list(props), "additionalProperties": False}


S, I, N, B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}


def arr(items, min_items=1):
    return {"type": "array", "items": items, "minItems": min_items}


def enum(*v):
    return {"type": "string", "enum": list(v)}


JSON_TASKS = [
    ("contact", obj({"name": S, "email": S, "phone": S}),
     "Extract the contact: 'Hi, I'm Priya Natarajan - reach me at priya.n@example.org or on +61 2 9876 5432.'"),
    ("sentiment", obj({"sentiment": enum("positive", "negative", "neutral"), "confidence": N}),
     "Classify the sentiment of: 'The battery died after two days and support never answered.'"),
    ("recipe", obj({"title": S, "servings": I, "ingredients": arr(obj({"item": S, "quantity": S})), "vegetarian": B}),
     "Give a simple pancake recipe."),
    ("event", obj({"title": S, "date": S, "start_time": S, "location": S, "attendees": arr(S)}),
     "Turn this into an event: 'Design review next Tuesday 3 December at 2:30pm in Room 4B with Ana, Ben and Chloe.'"),
    ("quote_escape", obj({"speaker": S, "quote": S}),
     'Who said this, and what exactly did they say? He said: "Use \\"double quotes\\" and C:\\temp\\file.txt, then stop."'),
    ("multiline", obj({"language": S, "code": S}),
     "Write a Python function that returns the square of a number. Put the full code, with newlines, in the code field."),
    ("japanese", obj({"original": S, "english": S, "romaji": S}),
     "Translate: 東京は日本の首都です。"),
    ("math", obj({"expression": S, "result": N, "steps": arr(S)}),
     "Compute 17 * 23 + 4 and show the steps."),
    ("countries", obj({"countries": arr(obj({"name": S, "capital": S, "population_millions": N}), 3)}),
     "List three countries in South America with their capitals and approximate populations."),
    ("product", obj({"sku": S, "name": S, "price": N, "currency": enum("USD", "EUR", "AUD"), "in_stock": B, "tags": arr(S)}),
     "Make a product record for a stainless steel water bottle, 750 ml, priced at 34.95 Australian dollars, in stock."),
    ("ticket", obj({"category": enum("billing", "bug", "feature_request", "account"), "priority": enum("low", "medium", "high"),
                    "summary": S}),
     "Triage: 'I was charged twice for my March subscription, please refund one of them ASAP.'"),
    ("nested", obj({"user": obj({"id": I, "name": S}), "settings": obj({"theme": enum("light", "dark"), "notifications": B})}),
     "User 4182, Sam Okafor, prefers a dark theme and wants notifications off."),
    ("booleans", obj({"is_prime": B, "is_even": B, "is_perfect_square": B, "number": I}),
     "Describe the number 49."),
    ("dates", obj({"dates": arr(S, 3)}),
     "Give the dates of the next three Mondays after 1 January 2027, in YYYY-MM-DD format."),
    ("summary", obj({"title": S, "summary": S, "keywords": arr(S, 3)}),
     "Summarise: 'Mixture-of-experts models route each token to a few expert networks, so only a fraction of the "
     "parameters is active per token. This makes them cheaper to run than dense models of the same size.'"),
    ("null_field", obj({"name": S, "middle_name": {"type": ["string", "null"]}, "age": I}, ["name", "middle_name", "age"]),
     "Record a person named Lena Fischer, aged 38, who has no middle name. Use null where a value is missing."),
    ("sql", obj({"query": S, "tables": arr(S)}),
     "Write a SQL query that returns the ten customers with the highest total order value, from tables customers and orders."),
    ("unicode", obj({"word": S, "language": S, "meaning": S}),
     "What does the German word 'Größenwahn' mean?"),
    ("emoji", obj({"text": S, "emojis": arr(S)}),
     "Write a one-line birthday message with two emojis, and list the emojis separately."),
    ("units", obj({"celsius": N, "fahrenheit": N, "kelvin": N}),
     "Convert 100 degrees Fahrenheit to Celsius and Kelvin."),
    ("schedule", obj({"days": arr(obj({"day": enum("Mon", "Tue", "Wed", "Thu", "Fri"), "task": S}), 5)}),
     "Plan a five-day study schedule for learning basic Spanish, one task per weekday."),
    ("chess", obj({"opening": S, "moves": arr(S, 4)}),
     "Give the first four moves (in algebraic notation, one move per entry) of the Ruy Lopez."),
    ("regex", obj({"pattern": S, "explanation": S}),
     "Give a regular expression that matches an ISO date like 2026-12-04, with backslashes as needed."),
    ("http", obj({"method": enum("GET", "POST", "PUT", "DELETE"), "url": S, "headers": obj({"Content-Type": S}),
                  "body": obj({"title": S, "done": B})}),
     "Build the HTTP request to create a todo item titled 'Buy milk', not done, at https://api.example.com/todos with a JSON body."),
    ("list_numbers", obj({"primes": arr(I, 10)}),
     "List the first ten prime numbers."),
]


def tool(name, desc, props, required=None):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required or list(props)}}}


TOOLS = [
    tool("get_weather", "Get the weather forecast for a city on a given day.",
         {"city": {"type": "string"}, "day": {"type": "string", "enum": ["today", "tomorrow"]},
          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city", "day"]),
    tool("search_flights", "Search one-way flights.",
         {"origin": {"type": "string", "description": "IATA code"}, "destination": {"type": "string", "description": "IATA code"},
          "date": {"type": "string", "description": "YYYY-MM-DD"}, "passengers": {"type": "integer"}},
         ["origin", "destination", "date"]),
    tool("create_event", "Create a calendar event.",
         {"title": {"type": "string"}, "start": {"type": "string", "description": "ISO 8601 date-time"},
          "duration_minutes": {"type": "integer"}, "attendees": {"type": "array", "items": {"type": "string"}}},
         ["title", "start"]),
    tool("send_email", "Send an email.",
         {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}),
    tool("convert_currency", "Convert an amount between currencies.",
         {"amount": {"type": "number"}, "from": {"type": "string", "description": "ISO 4217 code"},
          "to": {"type": "string", "description": "ISO 4217 code"}}),
    tool("get_stock_price", "Latest price of a stock.",
         {"ticker": {"type": "string"}, "exchange": {"type": "string", "enum": ["NASDAQ", "NYSE", "ASX", "LSE"]}}, ["ticker"]),
]

TOOL_TASKS = [
    ("get_weather", "Will it rain in Sydney today?"),
    ("get_weather", "What's tomorrow's forecast for Denver, in Fahrenheit?"),
    ("get_weather", "大阪の明日の天気を教えてください。"),
    ("get_weather", "Is it going to be hot in Perth today? Celsius please."),
    ("search_flights", "Find me a flight from Melbourne (MEL) to Auckland (AKL) on 2027-02-14 for two people."),
    ("search_flights", "Any flights SFO to JFK on 2027-01-09?"),
    ("search_flights", "I need to get from Heathrow (LHR) to Singapore (SIN) on 2027-03-01, just me."),
    ("search_flights", "Search flights from Brisbane BNE to Tokyo Haneda HND on 2027-04-20 for a family of four."),
    ("create_event", "Put a 45-minute 'Quarterly planning' meeting on my calendar for 2027-01-12 at 10:00 with ana@example.com and raj@example.com."),
    ("create_event", "Schedule 'Dentist' on 2027-02-03 at 08:30."),
    ("create_event", "Book a one-hour 'Code review' at 2027-01-20T15:00 with dev-team@example.com."),
    ("create_event", "Add a 'Lunch with Mia' event for 2027-03-07 at 12:30, 90 minutes."),
    ("send_email", "Email bob@example.com with subject 'Invoice 1042' saying the invoice is attached and due in 30 days."),
    ("send_email", "Tell sara@example.org, subject \"Re: \"launch\" plan\", that I'll send the \"final\" deck tomorrow."),
    ("send_email", "Send a short thank-you note to the hiring team at jobs@example.com, subject 'Thank you'."),
    ("send_email", "Write to ops@example.net, subject 'Disk alert', body: Disk on db-2 is at 91%, please check C:\\logs and /var/log."),
    ("convert_currency", "How much is 250 US dollars in euros?"),
    ("convert_currency", "Convert 1,200.50 AUD to JPY."),
    ("convert_currency", "What are 99.99 British pounds in Swiss francs?"),
    ("convert_currency", "Change 5000 Indian rupees into Singapore dollars."),
    ("get_stock_price", "What's Apple trading at on NASDAQ?"),
    ("get_stock_price", "Price of BHP on the ASX?"),
    ("get_stock_price", "Check the latest IBM share price on the NYSE."),
    ("get_stock_price", "How is Vodafone (VOD) doing on the LSE right now?"),
    ("get_weather", "Do I need an umbrella in London tomorrow?"),
]

SCHEMA_SYSTEM = ("Reply with a single JSON object that satisfies the following JSON Schema, and nothing else: "
                 "no prose, no code fence.\nSchema: ")


def strip_fence(t):
    t = t.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--only", choices=["json", "tool"])
    ap.add_argument("--max", type=int, default=600)
    ap.add_argument("--keep")
    ap.add_argument("--engine-args", default="")
    a = ap.parse_args()
    mod = load_encoder(a.encoder)
    tok = HFTok(os.path.join(a.model, "tokenizer.json"))
    td_obj = None if a.keep else tempfile.TemporaryDirectory()
    td = a.keep or td_obj.name
    os.makedirs(td, exist_ok=True)
    rows = []

    if a.only in (None, "json"):
        strict = fenced = valid = 0
        for name, schema, q in JSON_TASKS:
            msgs = [{"role": "system", "content": SCHEMA_SYSTEM + json.dumps(schema)}, {"role": "user", "content": q}]
            g, st = generate(a, td, "json_" + name, "off", msgs, None)
            p = parse(mod, tok, g["prompt_ids"], g["generated"])
            text = (p["content"] or "").strip()
            ok_s = ok_f = False
            errs = ["no JSON"]
            try:
                v = json.loads(text)
                ok_s = ok_f = True
            except ValueError:
                try:
                    v = json.loads(strip_fence(text))
                    ok_f = True
                except ValueError:
                    v = None
            if ok_f:
                errs = check_schema(v, schema)
            strict += ok_s
            fenced += ok_f
            valid += ok_f and not errs
            print(f"json {name:14s} strict {'ok' if ok_s else '--'}  parse {'ok' if ok_f else '--'}  schema "
                  f"{'ok' if ok_f and not errs else '; '.join(errs)[:120]}  stop {g['stop']}  ({st})")
            rows.append({"kind": "json", "name": name, "strict": ok_s, "parses": ok_f, "schema_errors": errs,
                         "stop": g["stop"], "text": text})
        n = len(JSON_TASKS)
        print(f"JSON: strict {strict}/{n} = {100 * strict / n:.0f}%, parses after fence strip {fenced}/{n} = "
              f"{100 * fenced / n:.0f}%, schema-valid {valid}/{n} = {100 * valid / n:.0f}%")

    if a.only in (None, "tool"):
        byname = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
        valid = right = 0
        for i, (want, q) in enumerate(TOOL_TASKS):
            g, st = generate(a, td, f"tool_{i:02d}", "low", [{"role": "user", "content": q}], TOOLS)
            p = parse(mod, tok, g["prompt_ids"], g["generated"])
            calls = p.get("tool_calls") or []
            errs, name = [], None
            if len(calls) != 1:
                errs.append(f"{len(calls)} calls")
            if calls:
                fn = calls[0].get("function", calls[0])
                name, args = fn.get("name"), fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        errs.append("arguments are not JSON")
                        args = None
                if name not in byname:
                    errs.append(f"unknown tool {name!r}")
                elif isinstance(args, dict):
                    errs += check_schema(args, {**byname[name], "additionalProperties": False})
                elif args is not None:
                    errs.append("arguments are not an object")
            ok = not errs
            valid += ok
            right += ok and name == want
            print(f"tool {i:2d} want {want:16s} got {str(name):16s} {'valid' if ok else '; '.join(errs)[:100]}  "
                  f"stop {g['stop']}  ({st})")
            rows.append({"kind": "tool", "i": i, "want": want, "got": name, "errors": errs, "stop": g["stop"],
                         "calls": calls, "content": p.get("content")})
        n = len(TOOL_TASKS)
        print(f"tool calls: valid {valid}/{n} = {100 * valid / n:.0f}%, valid and the right tool {right}/{n} = {100 * right / n:.0f}%")

    if a.keep:
        json.dump(rows, open(os.path.join(a.keep, "structured_results.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
