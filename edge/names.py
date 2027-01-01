"""Match the same team across feeds that spell it differently."""
import re, unicodedata
from difflib import SequenceMatcher
STOP = set("fc cf afc sc ac as ss ssc us rc cd ud sd rcd vfb vfl tsg sv sk kv krc rsc kaa bk bc club de futbol calcio 1 04 05 09 1899 1846 sporting-club the spor kulubu kaas royale union-sg basket baloncesto basketball".split())
ALIAS = {"man utd": "manchester united", "man united": "manchester united", "man city": "manchester city", "nottm forest": "nottingham forest", "nott'm forest": "nottingham forest", "spurs": "tottenham", "wolves": "wolverhampton", "ath madrid": "atletico madrid", "ath bilbao": "athletic bilbao", "athletic club": "athletic bilbao", "sociedad": "real sociedad", "betis": "real betis", "vallecano": "rayo vallecano", "espanol": "espanyol", "la coruna": "deportivo la coruna", "inter": "internazionale", "inter milan": "internazionale", "milan": "ac milan", "verona": "hellas verona", "roma": "as roma", "ein frankfurt": "eintracht frankfurt", "m'gladbach": "borussia monchengladbach", "monchengladbach": "borussia monchengladbach", "leverkusen": "bayer leverkusen", "dortmund": "borussia dortmund", "fc koln": "cologne", "koln": "cologne", "mainz": "mainz", "bayern munich": "bayern munchen", "hamburg": "hamburger", "paris sg": "paris saint germain", "psg": "paris saint germain", "st etienne": "saint etienne", "stade rennais": "rennes", "alkmaar": "az", "amed sportif faaliyetler": "amedspor", "istanbul bb": "istanbul basaksehir", "cercle brugge ksv": "cercle brugge", "amed sfk": "amedspor", "amed": "amedspor", "amed sk": "amedspor", "erzurum bb": "erzurumspor", "erzurumspor fk": "erzurumspor", "bb erzurumspor": "erzurumspor", "psv eindhoven": "psv", "az alkmaar": "az", "for sittard": "fortuna sittard", "nijmegen": "nec nijmegen", "nec": "nec nijmegen", "sp lisbon": "sporting", "sporting cp": "sporting", "sporting lisbon": "sporting", "sp braga": "braga", "porto": "porto", "guimaraes": "vitoria guimaraes", "vitoria sc": "vitoria guimaraes", "st. gilloise": "union saint gilloise", "royale union sg": "union saint gilloise", "union sg": "union saint gilloise", "st truiden": "sint truiden", "standard": "standard liege", "waregem": "zulte waregem", "oud-heverlee leuven": "leuven", "oh leuven": "leuven", "buyuksehyr": "istanbul basaksehir", "basaksehir": "istanbul basaksehir", "gaziantep": "gaziantep", "newcastle": "newcastle united", "rangers": "rangers", "hearts": "heart of midlothian", "brugge": "club brugge", "cercle brugge": "cercle brugge"}

def norm(s):
    s = unicodedata.normalize("NFKD", s.replace("ø", "o").replace("ı", "i").replace("ß", "ss")).encode("ascii", "ignore").decode().lower().strip()
    s = ALIAS.get(s, s); s = re.sub(r"[^a-z0-9 ]+", " ", s)
    w = [x for x in s.split() if x not in STOP]
    return " ".join(w) or s

def sim(a, b):
    a, b = norm(a), norm(b)
    if a == b: return 1.0
    A, B = set(a.split()), set(b.split()); j = len(A & B) / min(len(A), len(B))
    return max(SequenceMatcher(None, a, b).ratio(), .9 * j if j == 1 else .6 * j)

def best(name, pool, floor=.72):
    s = sorted(((sim(name, x), x) for x in pool), reverse=True)
    if not s or s[0][0] < floor or (len(s) > 1 and s[0][0] < 1 and s[0][0] - s[1][0] < .03): return None
    return s[0][1]
