"""Anonymization: placeholders for usernames and known first names.

Heuristic, documented (not NER): /u/ and @ handles are unambiguous; personal
names are matched only in their CAPITALIZED form against a bounded first-name
list so that common lowercase words ("will", "mark", "rob") survive unmasked.
Unlisted names can slip through - recorded as a caveat wherever this is used.
"""

from __future__ import annotations

import re

USER_TAG = "[USERNAME]"
NAME_TAG = "[NAME]"

# u/name, /u/name. Lookbehind: the handle start must not follow a word char,
# so "you/", "thru/" never match, while both "u/name" and "/u/name" do.
_USERNAME_SLASH = re.compile(r"(?<![\w/])(?:u/|/u/)([A-Za-z0-9_-]{2,32})\b")
# @handle mentions.
_USERNAME_AT = re.compile(r"@([A-Za-z0-9_-]{3,32})\b")

# Curated common English first names (case-sensitive match). Keep this list
# real and bounded; it is a documented heuristic, not NER.
_FIRST_NAMES = [
    "aaron", "adam", "alan", "albert", "alex", "alexander", "alice", "amanda", "amber", "amy",
    "andrea", "andrew", "angela", "anna", "anthony", "april", "ashley", "austin", "barbara", "becca",
    "becky", "ben", "benjamin", "beth", "betty", "bill", "billy", "bob", "bobby", "brad",
    "bradley", "brandon", "brenda", "brian", "bruce", "bryan", "carl", "carla", "carlos", "carol",
    "caroline", "cassie", "catherine", "charles", "charlie", "chris", "christina", "christine", "cindy", "claire",
    "clara", "craig", "cynthia", "dan", "daniel", "danielle", "danny", "dave", "david", "dawn",
    "debbie", "deborah", "dennis", "denise", "derek", "diane", "dick", "don", "donald", "donna",
    "dora", "doug", "douglas", "duane", "dylan", "ed", "eddie", "edward", "elaine", "elena",
    "elizabeth", "ellie", "emily", "emma", "eric", "erica", "erik", "ethan", "evan", "felix",
    "fiona", "frank", "fred", "gabe", "gary", "gavin", "george", "gina", "glen", "gloria",
    "greg", "gregory", "hannah", "harry", "heather", "helen", "henry", "holly", "howard", "ian",
    "irene", "isaac", "jack", "jacob", "jade", "jake", "james", "jamie", "jan", "jane",
    "janet", "janice", "jason", "jay", "jeff", "jeffrey", "jennifer", "jeremy", "jerry", "jesse",
    "jess", "jessica", "jill", "jim", "jimmy", "joan", "joanna", "joe", "joel", "john",
    "johnny", "jon", "jonathan", "jordan", "jose", "joseph", "josh", "joshua", "joyce", "juan",
    "judith", "judy", "julia", "julian", "julie", "justin", "karen", "kate", "katherine", "katie",
    "keith", "kelly", "ken", "kenneth", "kevin", "kim", "kyle", "larry", "laura", "lauren",
    "leah", "lee", "leo", "leon", "leslie", "lewis", "lily", "linda", "lisa", "logan",
    "lois", "lori", "lou", "lucas", "lucy", "luke", "lydia", "lynn", "maggie", "maria",
    "marie", "marilyn", "mark", "martha", "martin", "mary", "mason", "matt", "matthew", "megan",
    "melanie", "melissa", "michael", "michelle", "mike", "miles", "milton", "miranda", "mitch", "molly",
    "monica", "morgan", "nancy", "natalie", "nathan", "neil", "nick", "nicole", "noah", "norm",
    "oliver", "olivia", "oscar", "pam", "pamela", "pat", "patricia", "patrick", "paul", "paula",
    "peggy", "phil", "philip", "phoebe", "rachel", "ralph", "randy", "rebecca", "rex", "rhonda",
    "ricardo", "richard", "rick", "rita", "rob", "robbie", "robert", "robin", "rodney", "roger",
    "ron", "ronald", "rosa", "rose", "roy", "russell", "ruth", "ryan", "sally", "sam",
    "samantha", "sammy", "sandra", "sara", "sarah", "scott", "sean", "seth", "sharon", "sheila",
    "shelly", "sherry", "shirley", "sid", "simon", "sofia", "sonia", "spencer", "stacy", "stan",
    "stanley", "steph", "stephanie", "stephen", "steve", "steven", "stuart", "susan", "suzie", "sydney",
    "tammy", "tanya", "tara", "ted", "teresa", "terry", "tess", "theo", "theresa", "tiffany",
    "tim", "timmy", "tina", "todd", "tom", "tommy", "tony", "tracy", "travis", "trevor",
    "trish", "tyler", "vanessa", "vera", "vicky", "victor", "victoria", "walt", "walter", "wanda",
    "warren", "wayne", "wendy", "wes", "wesley", "will", "william", "yolanda", "zach", "zoe",
]

# Capitalized occurrences of the list are treated as personal names. The
# possessive clitic is intentionally OUTSIDE the pattern: '\b' after the name
# already stops at the apostrophe, so "Dave's" -> "[NAME]'s" and plurals stay.
_CAPITALIZED_NAME = re.compile(
    r"\b(" + "|".join(name.capitalize() for name in _FIRST_NAMES) + r")\b"
)


def anonymize(text: str) -> tuple[str, int]:
    """Replace usernames and personal names with placeholders.

    Usernames match case-insensitively; name matches must be capitalized so
    common words stay untouched when written lowercase. Returns
    (anonymized_text, replacement_count).
    """
    masked = _USERNAME_SLASH.sub(USER_TAG, text)
    masked = _USERNAME_AT.sub(USER_TAG, masked)
    masked, name_count = _CAPITALIZED_NAME.subn(NAME_TAG, masked)
    count = len(_USERNAME_SLASH.findall(text)) + len(_USERNAME_AT.findall(text)) + name_count
    return masked, count
