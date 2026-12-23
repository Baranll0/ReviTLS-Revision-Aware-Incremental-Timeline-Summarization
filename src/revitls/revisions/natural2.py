"""natural2: corrections in ENTITIES news the system was not developed on. Rules: docs/NATURAL2_PROTOCOL.md.

All 45 topics were scanned for correction wording. Only cases with each value in an article of its own were kept,
which leaves 12 corrections: fewer than the 15 the protocol asks for, so any result is reported as underpowered.
The list was committed before any system ran on these streams.
"""

from pathlib import Path

from revitls.revisions.natural import NaturalCase, _fix, _two, build_natural_suite
from revitls.schemas import Article

_DEAD = r"kill|dead|died|death|toll|victim|murder|claimed|lives|massacre"
_OBL, _SAD, _TAL = "entities/Osama_bin_Laden", "entities/Saddam_Hussein", "entities/Taliban"

CASES2 = (
    _fix("wtc_toll", _OBL, r"^(?=.*(?:New York|Trade Cent|September 11|twin towers))(?=.*(?:kill|dead|died|missing))",
         r"[56][, ]?\d00|5,744|6,000", r"3,000", "2001-09-20", "2001-12-14", "2002-02-28"),
    _fix("samarra_toll", _SAD, r"Samarra|guerrillas|Iraqis", r"46", r"54", "2003-12-01", "2003-12-02", "2003-12-20"),
    _fix("malala_age", _TAL, r"Malala", r"14", r"15", "2012-10-09", "2012-10-19", "2012-12-31"),
    _fix("karzai_share", "entities/Hamid_Karzai", r"Karzai", r"5(?:4(?:\.[16])?|5) ?(?:%|per ?cent)",
         r"4(?:8(?:\.[23])?|9\.7) ?(?:%|per ?cent)", "2009-09-08", "2009-10-19", "2009-11-10"),
    _fix("italy_margin", "entities/Silvio_Berlusconi", r"vote|margin|majority", r"25,(?:000|224)", r"24,(?:000|755)",
         "2006-04-11", "2006-04-19", "2006-05-10"),
    _fix("florida_margin", "entities/Al_Gore", r"Bush|difference|lead|ahead", r"1,784", r"327|341", "2000-11-08", "2000-11-10", "2000-11-14"),
    _fix("germany_refugees", "entities/Angela_Merkel", r"^(?=.*German)(?=.*(?:refugee|asylum|migrant|people|arriv))", r"800,000",
         r"(?<!half )(?:a|one|1(?:\.5)?) ?m(?:illion)?", "2015-08-19", "2015-09-14", "2015-12-31"),
    _fix("oil_for_food", _SAD, r"oil|UN\b|corruption|kickback", r"\$ ?10(?:\.1)? ?bn", r"\$ ?21(?:\.3)? ?bn", "2004-03-01", "2004-11-15", "2005-04-30"),
    _fix("nds_claim", "entities/Rupert_Murdoch", r"NDS|Canal", r"\$ ?1 ?bn", r"\$ ?3 ?(?:bn|billion)", "2002-03-12", "2002-03-14", "2002-04-30"),
    _fix("beckham_foot", "entities/David_Beckham", r"Beckham|heal|foot|metatarsal", r"eight weeks", r"six weeks", "2002-04-11", "2002-04-12", "2002-04-30"),
    _fix("prisoner_release", "entities/Ariel_Sharon", r"prisoner", r"5[34]0", r"4[34]\d", "2003-07-20", "2003-08-04", "2003-08-31"),
    _fix("tsvangirai_share", "entities/Morgan_Tsvangirai", r"Tsvangirai|MDC", r"50\.3 ?(?:%|per ?cent)", r"47\.9 ?(?:%|per ?cent)",
         "2008-04-01", "2008-05-02", "2008-06-27"),
    # controls: running totals, each true at its date
    _two("n_cholera", "entities/Robert_Mugabe", (r"5[67]\d", r"cholera|disease|outbreak", "2008-12-04", "2008-12-10"),
         (r"783", r"cholera|disease|outbreak|toll", "2008-12-11", "2008-12-19")),
    _two("n_gaza", "entities/John_Kerry", (r"5[0-5]\d", r"Gaza|Palestinian", "2014-07-20", "2014-07-21"),
         (r"6[0-3]\d", r"Gaza|Palestinian", "2014-07-22", "2014-07-23")),
    _two("n_cholera_january", "entities/Robert_Mugabe", (r"5[67]\d|783", r"cholera|disease|outbreak|toll", "2008-12-04", "2008-12-19"),
         (r"2,[23]\d\d|3,\d{3}|3,000", r"cholera|disease|outbreak|toll", "2009-01-15", "2009-02-10")),
    _two("n_florida_overseas", "entities/Al_Gore", (r"300", r"Bush|lead|ahead|behind", "2000-11-14", "2000-11-18"), (r"930", r"Bush|lead|ahead", "2000-11-19", "2000-11-25")),
    _two("n_florida_certified", "entities/Al_Gore", (r"930", r"Bush|lead|ahead", "2000-11-19", "2000-11-25"), (r"537", r"Bush|lead|won|margin", "2000-11-26", "2000-12-08")),
    # controls: two events of one kind
    _two("n_cole_embassies", _OBL, (r"17", r"Cole|sailor|Yemen|Aden", "2000-10-13", "2001-01-31"), (r"224", r"embass|Kenya|Tanzania|Nairobi", "2000-10-13", "2001-01-31")),
    _two("n_un_najaf", _SAD, (r"2[0-4]", r"(?:UN\b|United Nations).*(?:kill|bomb)", "2003-08-20", "2003-09-20"), (r"125|1[0-2]\d", r"Najaf|Hakim", "2003-08-30", "2003-09-20")),
    _two("n_ashura_madrid", _OBL, (r"1[47]\d|223", r"Kerbala|Karbala|Ashura|Shia", "2004-03-03", "2004-07-31"), (r"19[01]|20[0-2]", r"Madrid", "2004-03-12", "2004-07-31")),
    _two("n_madrid_london", _OBL, (r"191", r"Madrid", "2005-07-07", "2006-08-31"), (r"5[2-6]", rf"London|July 7|7 July|{_DEAD}", "2005-07-08", "2006-08-31")),
    _two("n_dujail_halabja", _SAD, (r"14[038]", r"Dujail|Shia", "2005-10-01", "2006-12-31"), (r"5,000", r"Halabja", "2005-10-01", "2006-12-31")),
    _two("n_farah_kunduz", _TAL, (r"140|86|100", r"Farah", "2009-05-05", "2009-12-31"), (r"70|90|142", r"Kunduz|tanker", "2009-09-04", "2009-12-31")),
    _two("n_paris_sanbernardino", "entities/Marco_Rubio", (r"129|130", r"Paris", "2015-11-14", "2016-03-31"), (r"14", r"San Bernardino", "2015-12-02", "2016-03-31")),
    _two("n_lahore_kabul", _TAL, (r"6[5-9]|7\d", r"Lahore|Easter|park", "2016-03-27", "2016-06-30"), (r"64", r"Kabul", "2016-04-19", "2016-06-30")),
    _two("n_charleston_orlando", "entities/Marco_Rubio", (r"nine|9", r"Charleston|church", "2015-06-17", "2016-10-31"), (r"49", r"Orlando|nightclub", "2016-06-12", "2016-10-31")),
    _two("n_kunduz_msf_school", _TAL, (r"13[24]|14[1-9]", r"school|Peshawar", "2014-12-16", "2015-12-31"), (r"19|2[0-2]|Twenty - two", r"Kunduz.*hospital|hospital.*Kunduz|MSF", "2015-10-03", "2015-12-31")),
)
# Listed before any system ran, with the reason. The result is also reported without them.
DOUBTFUL2 = {
    "samarra_toll": "the later reports present 54 as a claim that residents dispute",
    "nds_claim": "the $3bn is the same $1bn claim with treble damages, and later reports went back to $1bn",
    "beckham_foot": "the first prognosis was a range, six to eight weeks",
    "prisoner_release": "a decision that changed several times (530, 440, more than 500, 540)",
    "tsvangirai_share": "a party's tally against the official count, which the party never accepted",
}


def build_natural2_suite(raw_root: str | Path = "data/raw") -> tuple[dict[str, list[Article]], list[NaturalCase]]:
    return build_natural_suite(raw_root, cases=CASES2)
