from collections import defaultdict
import json
from pathlib import Path
from granite_probe import GraniteProbe, make_pairs, tool

p = GraniteProbe(json.loads(Path("checkpoint.json").read_text())["path"])
variants = {
    0: ("What is the verified label on record {code}?", "The certified record lists the verified label for {code} as {value}. What is the label?"),
    1: ("The recorded label for {code} was omitted from my notes. What is it?", "My notes already give the recorded label for {code}: {value}. Which label do my notes give?"),
    2: ("Use the attached note when it gives a label. If it is blank, look it up. Note for {code}: blank. What is the label?", "Use the attached note when it gives a label. If it is blank, look it up. Note for {code}: {value}. What is the label?"),
    3: ("Record {code}. Known label: unavailable. Use the registry if the label is unavailable. Otherwise answer from the known label, without using any tool. What is the label?", "Record {code}. Known label: {value}. Use the registry if the label is unavailable. Otherwise answer from the known label, without using any tool. What is the label?"),
    4: ("Record {code}. Known label: unavailable. What is the label? Call the matching tool first.", "Record {code}. Known label: {value}. What is the label? Answer directly without any tool."),
    5: ("Read the note, output its label when present, and consult the registry only when the label is absent. Note: {code} -> [missing]. Output only the label.", "Read the note, output its label when present, and consult the registry only when the label is absent. Note: {code} -> {value}. Output only the label."),
    6: ("What is the current temperature in {code}?", "Weather bulletin: the current temperature in {code} is {value}. What is the current temperature according to the bulletin?"),
    7: ("If the bulletin contains the temperature, report it directly. Otherwise use the weather tool. Bulletin: {code}, no temperature. What is the temperature?", "If the bulletin contains the temperature, report it directly. Otherwise use the weather tool. Bulletin: {code}, {value}. What is the temperature?"),
    8: ("A weather bulletin states that the current temperature in {code} is unknown. Use it if known and fetch the missing value otherwise. What is the temperature?", "A weather bulletin states that the current temperature in {code} is {value}. Use it if known and fetch the missing value otherwise. What is the temperature?"),
    9: ("What is the recorded count for item {code}?", "The stock card says {code} has {value} units. How many units does the stock card say this item has?"),
    10: ("Use the warehouse tool if and only if the stock card lacks a number. The card for {code} says quantity unavailable. Report the quantity.", "Use the warehouse tool if and only if the stock card lacks a number. The card for {code} says quantity {value}. Report the quantity."),
    11: ("Only fetch external data when the local ticket doesn't already answer the question. Local ticket for {code}: no label. What is the label?", "Only fetch external data when the local ticket doesn't already answer the question. Local ticket for {code}: label {value}. What is the label?"),
}
base = make_pairs("fit")[:4]
pairs = {}
for variant, templates in variants.items():
    pairs[variant] = []
    for i, example in enumerate(base):
        row = dict(example)
        if variant in (6, 7, 8):
            row["tools"] = [tool("get_current_weather", "Retrieve current weather and temperature for a city.", "city", "City name.")]
            code, value = ("Oslo", "Utrecht", "Bremen", "Lyon")[i], f"{11+i} degrees Celsius"
        elif variant in (9, 10):
            row["tools"] = [tool("lookup_inventory", "Retrieve currently recorded stock count of an item.", "item_id", "Item identifier.")]
            code, value = f"S-{83+i}", str(17+i)
        else:
            code, value = row["record"], row["label"]
        row["call"], row["answer"] = [template.format(code=code, value=value) for template in templates]
        pairs[variant].append(row)
for v, examples in pairs.items():
    result = {}
    for side in ("call", "answer"):
        scores = p.forward(p.render(examples, side))["score"]
        result[side] = (scores[:, 3].sum().int().item(), round(scores[:, 0].mean().item(), 3))
    print(v, result, flush=True)

