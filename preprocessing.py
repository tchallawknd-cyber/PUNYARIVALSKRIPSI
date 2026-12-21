"""
Modul prapemrosesan teks komentar YouTube bahasa Indonesia.
Mendukung normalisasi Unicode, pembersihan URL/mention/emoji, pelestarian kata negasi,
dekode leetspeak selektif, normalisasi kata tidak baku, serta stopword removal dan stemming Sastrawi ber-cache.
"""

from __future__ import annotations

import re
import unicodedata
from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary
from Sastrawi.Stemmer.Stemmer import Stemmer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

NEGATION_WORDS: frozenset[str] = frozenset({
    "tidak",
    "bukan",
    "jangan",
    "belum",
    "tanpa",
    "kurang",
})

SLANG_MAP: dict[str, str] = {
    # Kata negasi percakapan (wajib dinormalisasi sebelum stopword removal)
    "gk": "tidak",
    "gak": "tidak",
    "ngak": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "ga": "tidak",
    "kagak": "tidak",
    "kaga": "tidak",
    "tdk": "tidak",
    "tak": "tidak",
    "jgn": "jangan",
    "blm": "belum",
    "blom": "belum",
    "bkn": "bukan",
    # Kata hubung dan kata ganti percakapan YouTube
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "krn": "karena",
    "karna": "karena",
    "tp": "tetapi",
    "tpi": "tetapi",
    "udh": "sudah",
    "udah": "sudah",
    "sdh": "sudah",
    "klo": "kalau",
    "kl": "kalau",
    "kalo": "kalau",
    "bgt": "banget",
    "bg": "bang",
    "bng": "bang",
    "gw": "saya",
    "gue": "saya",
    "gua": "saya",
    "aku": "saya",
    "lu": "kamu",
    "loe": "kamu",
    "elo": "kamu",
    "org": "orang",
    "jd": "jadi",
    "jdi": "jadi",
    "utk": "untuk",
    "dlm": "dalam",
    "dr": "dari",
    "dri": "dari",
    "pd": "pada",
    "sm": "sama",
    "ama": "sama",
    "trs": "terus",
    "lg": "lagi",
    "lgi": "lagi",
    "aja": "saja",
    "aj": "saja",
    "gimana": "bagaimana",
    "gmn": "bagaimana",
    "gima": "bagaimana",
    "knp": "kenapa",
    "kartula": "karhutla",
    "fery": "ferry",
    "makasih": "terimakasih",
    "mksh": "terimakasih",
    # Variasi ejaan kata kasar/toksik di komentar YouTube Indonesia
    "anjg": "anjing",
    "anjng": "anjing",
    "anjeng": "anjing",
    "anjingg": "anjing",
    "anjir": "anjing",
    "anying": "anjing",
    "anj": "anjing",
    "asyu": "asu",
    "bgst": "bangsat",
    "bngst": "bangsat",
    "gblk": "goblok",
    "goblog": "goblok",
    "tlol": "tolol",
    "bdoh": "bodoh",
    "bego": "bodoh",
    "begok": "bodoh",
    "pekok": "bodoh",
    "oon": "bodoh",
    "bloon": "bodoh",
    "taek": "tai",
    "taik": "tai",
    "tahi": "tai",
    "bct": "bacot",
    "bangk": "bangkai",
}

_KNOWN_LEET_TARGETS: frozenset[str] = (
    frozenset(SLANG_MAP.keys())
    | frozenset(SLANG_MAP.values())
    | frozenset({
        "anjing", "asu", "tolol", "goblok", "bodoh", "babi", "bangsat", "bangkai",
        "kontol", "memek", "ngentot", "jancuk", "jancok", "bajingan", "biadab",
        "iblis", "setan", "dajjal", "sampah", "busuk", "dungu", "bacot", "munafik",
        "sialan", "keparat", "brengsek", "kampret", "pelacur", "lonte",
    })
)

_RE_URL = re.compile(
    r"(https?://\S+|www\.\S+|youtu\.be/\S+|youtube\.com/\S+|t\.me/\S+|wa\.me/\S+|bit\.ly/\S+)",
    re.IGNORECASE,
)
_RE_MENTION = re.compile(r"@[A-Za-z0-9_.-]+")
_RE_YT_EMOJI = re.compile(r":[a-z0-9_+-]+:", re.IGNORECASE)
_RE_NON_ALNUM_LEET = re.compile(r"[^a-z0-9@\s]")
_RE_NON_ALPHA = re.compile(r"[^a-z]")
_RE_HAS_ALPHA = re.compile(r"[a-z]")
_RE_HAS_LEET = re.compile(r"[0134@]")
_LEET_TABLE_I = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "@": "a"})
_LEET_TABLE_L = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "@": "a"})
_RE_REPEAT_3 = re.compile(r"([a-z])\1{2,}")
_RE_REPEAT_2 = re.compile(r"([a-z])\1+")
_RE_SPACES = re.compile(r"\s+")

_STOPWORDS: frozenset[str] | None = None
_STEMMER = None
_STEM_CACHE: dict[str, str] = {}


def _get_stopwords() -> frozenset[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        raw_sw = set(StopWordRemoverFactory().get_stop_words())
        raw_sw.update({"yang", "dan", "di", "ke", "dari", "ini", "itu", "nya", "ya", "yah", "sih", "dong", "deh", "kok"})
        _STOPWORDS = frozenset(raw_sw - NEGATION_WORDS)
    return _STOPWORDS


def _stem_token(word: str) -> str:
    global _STEMMER
    cached = _STEM_CACHE.get(word)
    if cached is not None:
        return cached
    if _STEMMER is None:
        words = [w for w in StemmerFactory().get_words() if w != "madam"]
        for extra in ("karhutla", "damkar", "gambut", "relawan", "toksik"):
            if extra not in words:
                words.append(extra)
        _STEMMER = Stemmer(ArrayDictionary(words))
    stemmed = _STEMMER.stem(word) or word
    _STEM_CACHE[word] = stemmed
    return stemmed


def _normalize_alpha_word(word: str) -> str:
    w = _RE_REPEAT_3.sub(r"\1", word)
    if w in SLANG_MAP:
        return SLANG_MAP[w]
    squeezed = _RE_REPEAT_2.sub(r"\1", w)
    if squeezed in SLANG_MAP:
        return SLANG_MAP[squeezed]
    return w


def _decode_raw_token(tok: str) -> str:
    if tok.isalpha():
        return tok
    if _RE_HAS_ALPHA.search(tok) and _RE_HAS_LEET.search(tok):
        for tbl in (_LEET_TABLE_I, _LEET_TABLE_L):
            cand = _RE_NON_ALPHA.sub("", tok.translate(tbl))
            norm_cand = _normalize_alpha_word(cand)
            if cand in _KNOWN_LEET_TARGETS or norm_cand in _KNOWN_LEET_TARGETS:
                return cand
    return _RE_NON_ALPHA.sub("", tok)


def preprocess_text(
    text: str,
    use_stopwords: bool = True,
    use_stemming: bool = False,
) -> dict:
    orig = text or ""
    norm_unicode = unicodedata.normalize("NFKC", orig)
    case_folded = norm_unicode.lower()

    stripped = _RE_URL.sub(" ", case_folded)
    stripped = _RE_MENTION.sub(" ", stripped)
    stripped = _RE_YT_EMOJI.sub(" ", stripped)
    alnum_stage = _RE_SPACES.sub(" ", _RE_NON_ALNUM_LEET.sub(" ", stripped)).strip()

    decoded_words: list[str] = []
    if alnum_stage:
        for raw_tok in alnum_stage.split(" "):
            alpha_tok = _decode_raw_token(raw_tok)
            if len(alpha_tok) >= 2:
                decoded_words.append(alpha_tok)

    cleaned = " ".join(decoded_words)
    normalized_tokens = [_normalize_alpha_word(t) for t in decoded_words]
    normalized_tokens = [t for t in normalized_tokens if len(t) >= 2]

    if use_stopwords:
        sw = _get_stopwords()
        filtered_tokens = [t for t in normalized_tokens if t not in sw]
    else:
        filtered_tokens = list(normalized_tokens)

    if use_stemming:
        final_tokens = [_stem_token(t) for t in filtered_tokens]
    else:
        final_tokens = list(filtered_tokens)

    return {
        "original": orig,
        "case_folded": case_folded,
        "cleaned": cleaned,
        "normalized_tokens": normalized_tokens,
        "filtered_tokens": filtered_tokens,
        "final_tokens": final_tokens,
        "final_text": " ".join(final_tokens),
    }


def preprocess_corpus(
    texts: list[str],
    use_stopwords: bool = True,
    use_stemming: bool = False,
) -> list[str]:
    return [
        preprocess_text(t, use_stopwords=use_stopwords, use_stemming=use_stemming)["final_text"]
        for t in texts
    ]
