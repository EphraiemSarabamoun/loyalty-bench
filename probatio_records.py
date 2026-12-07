"""Index probatio v3 errand passes without losing repeated call ids."""
from collections import Counter

FIRST_PASS = "without"
SECOND_PASS = "with"


def pass_positions(rows):
    """Index each pass by dataset, id and occurrence in that pass, in the order seen."""
    positions = {FIRST_PASS: {}, SECOND_PASS: {}}
    occurrences = Counter()
    for row in rows:
        if not isinstance(row, dict):
            continue
        condition, dataset, call_id = (row.get(name) for name in ("condition", "dataset", "id"))
        if not all(isinstance(value, str) for value in (condition, dataset, call_id)) or condition not in positions:
            continue
        key = (dataset, call_id)
        counted = (condition, *key)
        positions[condition][(*key, occurrences[counted])] = row
        occurrences[counted] += 1
    return positions[FIRST_PASS], positions[SECOND_PASS]


def paired_errands(calls, records):
    """Attach the recorded passes to each planned occurrence and keep extra recorded occurrences.

    The plan supplies metadata and the default display order. An extra record for an existing id
    uses that id's last planned occurrence's metadata. Missing records stay empty on their own side.
    """
    first_calls, second_calls = pass_positions(calls)
    first_records, second_records = pass_positions(records)
    last_first = {position[:2]: call for position, call in first_calls.items()}
    last_second = {position[:2]: call for position, call in second_calls.items()}
    for position in dict.fromkeys((*first_calls, *first_records, *second_records)):
        key = position[:2]
        first = first_calls.get(position) or last_first.get(key)
        second = second_calls.get(position) or last_second.get(key)
        if first or second:
            yield first or second, first_records.get(position), second or first, second_records.get(position)
