from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path


_PUNCT_RE = re.compile(r"[_\-/,।.?!'\"`~:;()\[\]{}]+")

_BN_PHONETIC_CHAR_MAP = str.maketrans({
    "ঁ": "",
    "ং": "ঙ",
    "ী": "ি",
    "ঈ": "ই",
    "ূ": "ু",
    "ঊ": "উ",
    "ো": "ু",
    "ও": "উ",
    "ৌ": "ু",
    "ঔ": "উ",
    "ৈ": "ে",
    "ঐ": "এ",
    "ড়": "র",
    "ঢ়": "র",
    "শ": "স",
    "ষ": "স",
    "ণ": "ন",
    "য": "জ",
})

_BN_ROMAN_CONSONANTS = {
    "ক": "k", "খ": "kh", "গ": "g", "ঘ": "gh", "ঙ": "ng",
    "চ": "ch", "ছ": "ch", "জ": "j", "ঝ": "jh", "ঞ": "n",
    "ট": "t", "ঠ": "th", "ড": "d", "ঢ": "dh", "ণ": "n",
    "ত": "t", "থ": "th", "দ": "d", "ধ": "dh", "ন": "n",
    "প": "p", "ফ": "f", "ব": "b", "ভ": "bh", "ম": "m",
    "য": "j", "র": "r", "ল": "l", "শ": "sh", "ষ": "sh",
    "স": "s", "হ": "h", "ড়": "r", "ঢ়": "r", "য়": "y",
    "ৎ": "t", "ং": "ng", "ঃ": "h",
}

_BN_ROMAN_INDEP_VOWELS = {
    "অ": "o", "আ": "a", "ই": "i", "ঈ": "i", "উ": "u", "ঊ": "u",
    "ঋ": "ri", "এ": "e", "ঐ": "oi", "ও": "o", "ঔ": "ou",
}

_BN_ROMAN_SIGNS = {
    "া": "a", "ি": "i", "ী": "i", "ু": "u", "ূ": "u",
    "ৃ": "ri", "ে": "e", "ৈ": "oi", "ো": "o", "ৌ": "ou",
}

# Canonical directory word mappings for synonyms, spelling variants, Banglish, and English words.
_SIGN_ALIASES = {
    # অফিস
    "office": "অফিস",
    "কার্যালয়": "অফিস",
    "কার্যালয়": "অফিস",
    # আঙ্গুর
    "আঙুর": "আঙ্গুর",
    "angur": "আঙ্গুর",
    "grape": "আঙ্গুর",
    "grapes": "আঙ্গুর",
    # আপেল
    "apple": "আপেল",
    "apel": "আপেল",
    # আম
    "mango": "আম",
    "aam": "আম",
    # আমাদের
    "our": "আমাদের",
    "ours": "আমাদের",
    "amader": "আমাদের",
    # আমার
    "my": "আমার",
    "mine": "আমার",
    "amar": "আমার",
    # আমি
    "i": "আমি",
    "me": "আমি",
    "ami": "আমি",
    # আসা
    "আসো": "আসা",
    "আসুন": "আসা",
    "আসছি": "আসা",
    "come": "আসা",
    "asha": "আসা",
    # ইন্টারনেট
    "internet": "ইন্টারনেট",
    "নেট": "ইন্টারনেট",
    "net": "ইন্টারনেট",
    # ইশারা
    "সাইন": "ইশারা",
    "ইঙ্গিত": "ইশারা",
    "sign": "ইশারা",
    "ishara": "ইশারা",
    # ঈদ
    "ইদ": "ঈদ",
    "eid": "ঈদ",
    # উকিল
    "আইনজীবী": "উকিল",
    "অ্যাডভোকেট": "উকিল",
    "lawyer": "উকিল",
    "advocate": "উকিল",
    "ukil": "উকিল",
    # কথা বলা
    "কথা": "কথা বলা",
    "বলা": "কথা বলা",
    "বলো": "কথা বলা",
    "বলুন": "কথা বলা",
    "talk": "কথা বলা",
    "speak": "কথা বলা",
    "kotha bola": "কথা বলা",
    "kotha": "কথা বলা",
    # কফি
    "coffee": "কফি",
    "kofi": "কফি",
    # কমলা
    "কমলালেবু": "কমলা",
    "orange": "কমলা",
    "komola": "কমলা",
    # কম্পিউটার
    "ল্যাপটপ": "কম্পিউটার",
    "পিসি": "কম্পিউটার",
    "computer": "কম্পিউটার",
    "laptop": "কম্পিউটার",
    "pc": "কম্পিউটার",
    # কলম
    "পেন": "কলম",
    "pen": "কলম",
    "kolom": "কলম",
    # কলা
    "banana": "কলা",
    "kola": "কলা",
    # কলেজ
    "মহাবিদ্যালয়": "কলেজ",
    "মহাবিদ্যালয়": "কলেজ",
    "college": "কলেজ",
    # কাঁঠাল
    "কাঠাল": "কাঁঠাল",
    "jackfruit": "কাঁঠাল",
    "kathal": "কাঁঠাল",
    # কাজ
    "কর্ম": "কাজ",
    "work": "কাজ",
    "kaj": "কাজ",
    # কালো
    "কাল": "কালো",
    "black": "কালো",
    "kalo": "কালো",
    # কোরবানি ঈদ
    "কুরবানি ঈদ": "কোরবানি ঈদ",
    "কোরবানী ঈদ": "কোরবানি ঈদ",
    "কুরবানী ঈদ": "কোরবানি ঈদ",
    "কোরবানি": "কোরবানি ঈদ",
    "কুরবানি": "কোরবানি ঈদ",
    "কোরবানী": "কোরবানি ঈদ",
    "কুরবানী": "কোরবানি ঈদ",
    "ঈদুল আযহা": "কোরবানি ঈদ",
    "ঈদ উল আযহা": "কোরবানি ঈদ",
    "ঈদুল আজহা": "কোরবানি ঈদ",
    "ঈদ উল আজহা": "কোরবানি ঈদ",
    "korbani eid": "কোরবানি ঈদ",
    "kurbani eid": "কোরবানি ঈদ",
    "qurbani eid": "কোরবানি ঈদ",
    "korbani": "কোরবানি ঈদ",
    "kurbani": "কোরবানি ঈদ",
    "qurbani": "কোরবানি ঈদ",
    "eid ul adha": "কোরবানি ঈদ",
    "eid al adha": "কোরবানি ঈদ",
    "bakra eid": "কোরবানি ঈদ",
    # ক্রিকেট
    "cricket": "ক্রিকেট",
    # খাদ্য
    "খাবার": "খাদ্য",
    "খাওয়া": "খাদ্য",
    "খাওয়া": "খাদ্য",
    "food": "খাদ্য",
    "khabar": "খাদ্য",
    "khadya": "খাদ্য",
    # খালা
    "খালাম্মা": "খালা",
    "khala": "খালা",
    # খুলনা
    "khulna": "খুলনা",
    # গৃহিণী
    "গৃহিনী": "গৃহিণী",
    "গৃহবধূ": "গৃহিণী",
    "housewife": "গৃহিণী",
    "homemaker": "গৃহিণী",
    "grihini": "গৃহিণী",
    # ঘুমানো
    "ঘুম": "ঘুমানো",
    "ঘুমাও": "ঘুমানো",
    "ঘুমাই": "ঘুমানো",
    "sleep": "ঘুমানো",
    "ghumano": "ঘুমানো",
    "ghum": "ঘুমানো",
    # চট্টগ্রাম
    "চাটগাঁ": "চট্টগ্রাম",
    "chattogram": "চট্টগ্রাম",
    "chittagong": "চট্টগ্রাম",
    "ctg": "চট্টগ্রাম",
    # চা
    "tea": "চা",
    "cha": "চা",
    # চাচা
    "কাকা": "চাচা",
    "chacha": "চাচা",
    "kaka": "চাচা",
    # ছেলে
    "বালক": "ছেলে",
    "পুত্র": "ছেলে",
    "boy": "ছেলে",
    "son": "ছেলে",
    "chele": "ছেলে",
    # টেলিভিশন
    "টিভি": "টেলিভিশন",
    "television": "টেলিভিশন",
    "tv": "টেলিভিশন",
    # ডাক্তার
    "চিকিৎসক": "ডাক্তার",
    "ডক্টর": "ডাক্তার",
    "doctor": "ডাক্তার",
    "daktar": "ডাক্তার",
    # ডাল
    "ডাইল": "ডাল",
    "lentils": "ডাল",
    "dal": "ডাল",
    # ঢাকা
    "dhaka": "ঢাকা",
    "dacca": "ঢাকা",
    # তুমি_আপনি
    "তুমি": "তুমি_আপনি",
    "আপনি": "তুমি_আপনি",
    "তোমরা": "তুমি_আপনি",
    "আপনারা": "তুমি_আপনি",
    "তুই": "তুমি_আপনি",
    "you": "তুমি_আপনি",
    "tumi": "তুমি_আপনি",
    "apni": "তুমি_আপনি",
    # দিন
    "দিবস": "দিন",
    "day": "দিন",
    "din": "দিন",
    # দুধ
    "মিল্ক": "দুধ",
    "milk": "দুধ",
    "dudh": "দুধ",
    # দেখা
    "দেখো": "দেখা",
    "দেখুন": "দেখা",
    "দেখি": "দেখা",
    "see": "দেখা",
    "look": "দেখা",
    "watch": "দেখা",
    "dekha": "দেখা",
    # নীল
    "নিল": "নীল",
    "blue": "নীল",
    "nil": "নীল",
    "neel": "নীল",
    # পরিবার
    "ফ্যামিলি": "পরিবার",
    "family": "পরিবার",
    "poribar": "পরিবার",
    # পাখা
    "ফ্যান": "পাখা",
    "fan": "পাখা",
    "pakha": "পাখা",
    # পানি
    "জল": "পানি",
    "water": "পানি",
    "pani": "পানি",
    "jol": "পানি",
    # পুলিশ
    "পুলিস": "পুলিশ",
    "police": "পুলিশ",
    # পেপে
    "পেঁপে": "পেপে",
    "papaya": "পেপে",
    "pepe": "পেপে",
    # পেশা
    "বৃত্তি": "পেশা",
    "চাকরি": "পেশা",
    "profession": "পেশা",
    "occupation": "পেশা",
    "job": "পেশা",
    "pesha": "পেশা",
    # প্রকৌশলী
    "ইঞ্জিনিয়ার": "প্রকৌশলী",
    "ইঞ্জিনিয়ার": "প্রকৌশলী",
    "engineer": "প্রকৌশলী",
    "prokousholi": "প্রকৌশলী",
    # ফল
    "ফলমূল": "ফল",
    "fruit": "ফল",
    "fruits": "ফল",
    "fol": "ফল",
    "phol": "ফল",
    # ফুটবল
    "football": "ফুটবল",
    "soccer": "ফুটবল",
    # ফুফু
    "ফুপু": "ফুফু",
    "fufu": "ফুফু",
    "phuphu": "ফুফু",
    # বই
    "পুস্তক": "বই",
    "কিতাব": "বই",
    "book": "বই",
    "boi": "বই",
    # বন্ধু
    "দোস্ত": "বন্ধু",
    "ফ্রেন্ড": "বন্ধু",
    "friend": "বন্ধু",
    "bondhu": "বন্ধু",
    # বরিশাল
    "barishal": "বরিশাল",
    "barisal": "বরিশাল",
    # বাংলা
    "বেঙ্গলি": "বাংলা",
    "bangla": "বাংলা",
    "bengali": "বাংলা",
    # বাতি
    "লাইট": "বাতি",
    "আলো": "বাতি",
    "বাল্ব": "বাতি",
    "light": "বাতি",
    "lamp": "বাতি",
    "bulb": "বাতি",
    "bati": "বাতি",
    # বাবা
    "আব্বা": "বাবা",
    "আব্বু": "বাবা",
    "পিতা": "বাবা",
    "father": "বাবা",
    "dad": "বাবা",
    "papa": "বাবা",
    "baba": "বাবা",
    "abba": "বাবা",
    # বিভাগ
    "division": "বিভাগ",
    "department": "বিভাগ",
    "bibhag": "বিভাগ",
    # বিশ্ববিদ্যালয়
    "বিশ্ববিদ্যালয়": "বিশ্ববিদ্যালয়",
    "ভার্সিটি": "বিশ্ববিদ্যালয়",
    "ইউনিভার্সিটি": "বিশ্ববিদ্যালয়",
    "university": "বিশ্ববিদ্যালয়",
    "varsity": "বিশ্ববিদ্যালয়",
    # বুধ
    "বুধবার": "বুধ",
    "wednesday": "বুধ",
    "budh": "বুধ",
    "budhbar": "বুধ",
    # বৃহস্পতিবার
    "বৃহস্পতি": "বৃহস্পতিবার",
    "thursday": "বৃহস্পতিবার",
    "brihospotibar": "বৃহস্পতিবার",
    # বোন
    "ভগিনী": "বোন",
    "আপু": "বোন",
    "sister": "বোন",
    "bon": "বোন",
    # ভাই
    "ভাইয়া": "ভাই",
    "ভাইয়া": "ভাই",
    "দাদা": "ভাই",
    "ভ্রাতা": "ভাই",
    "brother": "ভাই",
    "bhai": "ভাই",
    # ভাত
    "অন্ন": "ভাত",
    "rice": "ভাত",
    "bhat": "ভাত",
    "vat": "ভাত",
    # ভাষা
    "ল্যাঙ্গুয়েজ": "ভাষা",
    "ল্যাঙ্গুয়েজ": "ভাষা",
    "language": "ভাষা",
    "bhasha": "ভাষা",
    "vasa": "ভাষা",
    # মঙ্গল
    "মঙ্গলবার": "মঙ্গল",
    "tuesday": "মঙ্গল",
    "mongol": "মঙ্গল",
    "mongolbar": "মঙ্গল",
    # মা
    "আম্মা": "মা",
    "আম্মু": "মা",
    "মাতা": "মা",
    "জননী": "মা",
    "mother": "মা",
    "mom": "মা",
    "maa": "মা",
    "amma": "মা",
    # মাংস
    "গোশত": "মাংস",
    "গোস্ত": "মাংস",
    "meat": "মাংস",
    "mangsho": "মাংস",
    # মাছ
    "মৎস্য": "মাছ",
    "fish": "মাছ",
    "mach": "মাছ",
    "machh": "মাছ",
    # মামা
    "মামু": "মামা",
    "mama": "মামা",
    # মিষ্টি
    "মিঠাই": "মিষ্টি",
    "sweet": "মিষ্টি",
    "mishti": "মিষ্টি",
    # মুরগি
    "মুরগী": "মুরগি",
    "চিকেন": "মুরগি",
    "chicken": "মুরগি",
    "hen": "মুরগি",
    "murgi": "মুরগি",
    # মেয়ে
    "মেয়ে": "মেয়ে",
    "কন্যা": "মেয়ে",
    "বালিকা": "মেয়ে",
    "girl": "মেয়ে",
    "daughter": "মেয়ে",
    "meye": "মেয়ে",
    # মোবাইল
    "ফোন": "মোবাইল",
    "সেলফোন": "মোবাইল",
    "মুঠোফোন": "মোবাইল",
    "স্মার্টফোন": "মোবাইল",
    "mobile": "মোবাইল",
    "phone": "মোবাইল",
    "cellphone": "মোবাইল",
    "smartphone": "মোবাইল",
    # ম্যাডাম
    "ম্যাম": "ম্যাডাম",
    "madam": "ম্যাডাম",
    "maam": "ম্যাডাম",
    # ময়মনসিংহ
    "ময়মনসিংহ": "ময়মনসিংহ",
    "mymensingh": "ময়মনসিংহ",
    # যাওয়া
    "যাওয়া": "যাওয়া",
    "যাও": "যাওয়া",
    "যান": "যাওয়া",
    "যাই": "যাওয়া",
    "go": "যাওয়া",
    "jaoa": "যাওয়া",
    "jawa": "যাওয়া",
    # রংপুর
    "rangpur": "রংপুর",
    # রজশাহী
    "রাজশাহী": "রজশাহী",
    "rajshahi": "রজশাহী",
    # রবি
    "রবিবার": "রবি",
    "sunday": "রবি",
    "robibar": "রবি",
    # রুটি
    "bread": "রুটি",
    "roti": "রুটি",
    "ruti": "রুটি",
    # রোজা
    "রোযা": "রোজা",
    "সিয়াম": "রোজা",
    "সিয়াম": "রোজা",
    "fasting": "রোজা",
    "roza": "রোজা",
    "roja": "রোজা",
    # লাখ
    "লক্ষ": "লাখ",
    "lakh": "লাখ",
    "lac": "লাখ",
    # লাল
    "red": "লাল",
    "lal": "লাল",
    # শনি
    "শনিবার": "শনি",
    "saturday": "শনি",
    "shoni": "শনি",
    "shonibar": "শনি",
    # শুক্রবার
    "শুক্র": "শুক্রবার",
    "friday": "শুক্রবার",
    "shukrobar": "শুক্রবার",
    # শ্রমিক
    "মজুর": "শ্রমিক",
    "লেবার": "শ্রমিক",
    "worker": "শ্রমিক",
    "labor": "শ্রমিক",
    "labour": "শ্রমিক",
    "shromik": "শ্রমিক",
    # সবজি
    "সবজী": "সবজি",
    "তরকারি": "সবজি",
    "শাকসবজি": "সবজি",
    "vegetable": "সবজি",
    "vegetables": "সবজি",
    "sobji": "সবজি",
    # সবুজ
    "হরিৎ": "সবুজ",
    "green": "সবুজ",
    "sobuj": "সবুজ",
    # সম্পর্ক
    "আত্মীয়তা": "সম্পর্ক",
    "আত্মীয়তা": "সম্পর্ক",
    "রিলেশন": "সম্পর্ক",
    "relationship": "সম্পর্ক",
    "relation": "সম্পর্ক",
    "shomporko": "সম্পর্ক",
    # সাংবাদিক
    "রিপোর্টার": "সাংবাদিক",
    "journalist": "সাংবাদিক",
    "reporter": "সাংবাদিক",
    "shangbadik": "সাংবাদিক",
    # সাদা
    "শুভ্র": "সাদা",
    "হোয়াইট": "সাদা",
    "হোয়াইট": "সাদা",
    "white": "সাদা",
    "shada": "সাদা",
    "sada": "সাদা",
    # সিলেট
    "sylhet": "সিলেট",
    # সোম
    "সোমবার": "সোম",
    "monday": "সোম",
    "shom": "সোম",
    "shombar": "সোম",
    "sombar": "সোম",
    # স্কুল
    "বিদ্যালয়": "স্কুল",
    "বিদ্যালয়": "স্কুল",
    "পাঠশালা": "স্কুল",
    "school": "স্কুল",
    # স্ত্রী
    "বউ": "স্ত্রী",
    "বৌ": "স্ত্রী",
    "ওয়াইফ": "স্ত্রী",
    "ওয়াইফ": "স্ত্রী",
    "wife": "স্ত্রী",
    "stri": "স্ত্রী",
    # স্বামী
    "বর": "স্বামী",
    "হাজব্যান্ড": "স্বামী",
    "husband": "স্বামী",
    "shami": "স্বামী",
    "swami": "স্বামী",
    # স্যার
    "জনাব": "স্যার",
    "sir": "স্যার",
    # হলুদ
    "yellow": "হলুদ",
    "holud": "হলুদ",
    # হাঁটা
    "হাটা": "হাঁটা",
    "হাঁটো": "হাঁটা",
    "হাঁটুন": "হাঁটা",
    "walk": "হাঁটা",
    "hata": "হাঁটা",
    # হাজার
    "সহস্র": "হাজার",
    "thousand": "হাজার",
    "hajar": "হাজার",
}


def _fold_bengali_nukta(value: str) -> str:
    # Unicode NFC leaves ড+়, ঢ+়, য+় decomposed (CompositionExclusions), so fold them explicitly.
    return (
        unicodedata.normalize("NFC", value or "")
        .replace("\u09a1\u09bc", "\u09dc")
        .replace("\u09a2\u09bc", "\u09dd")
        .replace("\u09af\u09bc", "\u09df")
    )


def normalize_word(value: str) -> str:
    value = _fold_bengali_nukta(value)
    return " ".join(value.casefold().strip().split())


def clean_lookup_text(value: str) -> str:
    value = _fold_bengali_nukta(value)
    value = _PUNCT_RE.sub(" ", value)
    return " ".join(value.casefold().strip().split())


def phonetic_bn(value: str) -> str:
    text = clean_lookup_text(value)
    text = text.replace("ঙ্গ", "ঙ")
    return text.translate(_BN_PHONETIC_CHAR_MAP)


def strip_bn_suffixes(text: str) -> str:
    tokens = []
    for token in text.split():
        for suffix in ("গুলো", "গুলি", "য়ের", "য়ের", "বার", "ের", "কে", "তে", "র", "টা", "টি"):
            if len(token) > len(suffix) + 1 and token.endswith(suffix):
                token = token[: -len(suffix)]
                break
        tokens.append(token)
    return " ".join(tokens)


_NORMALIZED_SIGN_ALIASES: dict[str, str] = {}
for _alias, _target in _SIGN_ALIASES.items():
    _NORMALIZED_SIGN_ALIASES.setdefault(clean_lookup_text(_alias), normalize_word(_target))
    _NORMALIZED_SIGN_ALIASES.setdefault(phonetic_bn(_alias), normalize_word(_target))


def _resolve_alias(query_text: str) -> str | None:
    cleaned = clean_lookup_text(query_text)
    if cleaned in _NORMALIZED_SIGN_ALIASES:
        return _NORMALIZED_SIGN_ALIASES[cleaned]
    ph = phonetic_bn(query_text)
    if ph in _NORMALIZED_SIGN_ALIASES:
        return _NORMALIZED_SIGN_ALIASES[ph]
    return None


def bn_to_roman(value: str) -> str:
    text = clean_lookup_text(value)
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _BN_ROMAN_INDEP_VOWELS:
            out.append(_BN_ROMAN_INDEP_VOWELS[ch])
        elif ch in _BN_ROMAN_CONSONANTS:
            out.append(_BN_ROMAN_CONSONANTS[ch])
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt == "্":
                i += 1
            elif nxt == "্য":
                out.append("y")
                i += 1
            elif nxt in _BN_ROMAN_SIGNS:
                out.append(_BN_ROMAN_SIGNS[nxt])
                i += 1
            elif nxt != "" and nxt != " " and ch != "ৎ":
                if nxt in _BN_ROMAN_CONSONANTS:
                    out.append("a")
        elif ch in _BN_ROMAN_SIGNS:
            out.append(_BN_ROMAN_SIGNS[ch])
        elif ch == "ঁ":
            pass
        elif ch.isascii() and (ch.isalnum() or ch == " "):
            out.append(ch)
        i += 1
    return " ".join("".join(out).split())


def roman_skeleton(value: str) -> str:
    text = bn_to_roman(value).lower()
    for src, dst in (
        ("ph", "f"),
        ("bh", "b"),
        ("v", "b"),
        ("kh", "k"),
        ("gh", "g"),
        ("th", "t"),
        ("dh", "d"),
        ("sh", "s"),
        ("q", "k"),
        ("w", "u"),
        ("z", "j"),
        ("ee", "i"),
        ("oo", "u"),
    ):
        text = text.replace(src, dst)
    collapsed: list[str] = []
    for ch in text:
        if ch.isalnum() or ch == " ":
            if not collapsed or collapsed[-1] != ch or ch == " ":
                collapsed.append(ch)
    return "".join(collapsed).strip()


def _ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _score_pair(query: str, candidate: str) -> float:
    q_clean = clean_lookup_text(query)
    c_clean = clean_lookup_text(candidate)
    if not q_clean or not c_clean:
        return 0.0
    if q_clean == c_clean:
        return 1.0

    q_ph = phonetic_bn(q_clean)
    c_ph = phonetic_bn(c_clean)
    if q_ph == c_ph:
        return 0.97

    q_strip = strip_bn_suffixes(q_ph)
    c_strip = strip_bn_suffixes(c_ph)
    if q_strip and c_strip and (q_strip == c_ph or q_strip == c_strip or q_ph == c_strip):
        return 0.94

    same_script = q_clean.isascii() == c_clean.isascii()
    q_rom = roman_skeleton(q_clean)
    c_rom = roman_skeleton(c_clean)
    if (
        same_script
        and q_rom
        and c_rom
        and q_rom == c_rom
        and len(q_rom) >= 5
        and abs(len(q_clean) - len(c_clean)) <= 2
    ):
        return 0.90

    score = max(
        _ratio(q_clean, c_clean),
        _ratio(q_ph, c_ph) * 0.96,
        _ratio(q_strip, c_strip) * 0.94,
        _ratio(q_rom, c_rom) * 0.85 if same_script else 0.0,
    )

    q_tokens = q_strip.split()
    c_tokens = c_strip.split()
    if q_tokens and c_tokens:
        shared = set(q_tokens) & set(c_tokens)
        if shared and len(q_tokens) == len(c_tokens):
            overlap = len(shared) / len(q_tokens)
            score = max(score, 0.78 + 0.16 * overlap)

    return score


def find_best_sign_matches(
    query_text: str,
    sign_videos: dict[str, Path],
    min_match_score: float = 0.88,
    max_suggestions: int = 8,
) -> tuple[Path | None, list[Path], bool]:
    """Return (best_path, suggestion_paths, is_exact_match) using exact, alias, and strict Bengali phonetic matching."""
    raw_norm = normalize_word(query_text)
    if not raw_norm:
        return None, [], False

    if raw_norm in sign_videos:
        return sign_videos[raw_norm], [], True

    alias_target = _resolve_alias(query_text)
    if alias_target is not None:
        if alias_target in sign_videos:
            return sign_videos[alias_target], [], False
        alias_norm = normalize_word(alias_target)
        for key, path in sign_videos.items():
            if normalize_word(path.stem) == alias_norm or key == alias_norm:
                return path, [], False

    cleaned = clean_lookup_text(query_text)
    if cleaned in sign_videos:
        return sign_videos[cleaned], [], False

    scored: list[tuple[float, Path]] = []
    seen_paths: set[Path] = set()
    for key, path in sorted(sign_videos.items()):
        if path in seen_paths:
            continue
        seen_paths.add(path)

        aliases = [path.stem, key]
        if "_" in path.stem:
            aliases.extend(part.strip() for part in path.stem.split("_") if part.strip())

        best_alias_score = max(_score_pair(query_text, alias) for alias in aliases)
        scored.append((best_alias_score, path))

    scored.sort(key=lambda item: (-item[0], item[1].stem))
    if not scored:
        return None, [], False

    top_score, top_path = scored[0]
    if top_score >= min_match_score:
        suggestions = [
            path
            for score, path in scored[1 : max_suggestions + 1]
            if score >= 0.45
        ]
        return top_path, suggestions, False

    suggestions = [path for _, path in scored[:max_suggestions]]
    return None, suggestions, False
