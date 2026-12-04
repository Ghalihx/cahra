import re


# ============================================================
# KNOWLEDGE BASE ASPEK
# ============================================================

aspect_keywords = {
    "Kebersihan": [
        "sampah", "kotor", "bersih",
        "bau", "limbah"
    ],
    "Keindahan": [
        "indah", "cantik", "pemandangan",
        "bagus", "menarik"
    ],
    "Fasilitas": [
        "toilet", "parkir", "gazebo",
        "mushola", "fasilitas"
    ],
    "Aksesibilitas": [
        "jalan", "akses", "macet",
        "transportasi"
    ],
    "Keamanan": [
        "aman", "bahaya", "ombak",
        "penjaga", "pelampung"
    ],
    "Pelayanan": [
        "ramah", "pelayanan",
        "petugas", "pemandu"
    ],
    "Harga": [
        "mahal", "murah",
        "harga", "tiket", "biaya"
    ],
    "Keramaian": [
        "ramai", "sepi",
        "padat", "sesak"
    ]
}


# ============================================================
# KAMUS SENTIMEN
# ============================================================

positive_words = [
    "indah", "cantik", "bagus",
    "bersih", "nyaman", "aman",
    "ramah", "murah", "puas",
    "menarik", "mudah",
    "senyum", "senang", "suka", "cinta",
    "keren", "kagum", "terima kasih",
    "mantap", "cakep", "seru", "adem",
    "sejuk", "asri", "syahdu", "juara",
    "oke", "enak", "top", "terbaik",
    "memukau", "mengagumkan", "luar biasa",
    "menghibur", "mulus", "rapi", "recommended"
]

negative_words = [
    "sampah", "kotor", "bau",
    "mahal", "macet", "bahaya",
    "rusak", "sesak", "kecewa",
    "sedih", "menangis", "marah", "takut",
    "buruk", "jijik",
    "ancur", "hancur", "parah", "jelek",
    "males", "malas", "preman", "pungli",
    "berlubang", "lubang", "becek", "kumuh",
    "jorok", "gelap", "angker", "seram",
    "rawan", "banjir", "longsor", "rugi",
    "kapok", "bosan", "zonk", "ekstrim",
    "ekstrem", "licin", "ngerusak", "merusak",
    "sempit", "terjal", "curam", "berbahaya",
    "lelah", "capek", "payah", "serakah"
]

NEGATION_PREFIXES = ("tidak", "kurang", "bukan", "belum", "jangan")


# ============================================================
# PEMISAH KLAUSA
# ============================================================

def split_clauses(text):
    clauses = re.split(
        r"\b(?:tetapi|tapi|namun|sedangkan)\b",
        text
    )

    return [
        clause.strip()
        for clause in clauses
        if clause.strip()
    ]


# ============================================================
# DETEKSI ASPEK
# ============================================================

def detect_aspects(clause):
    detected = []

    for aspect, keywords in aspect_keywords.items():
        if any(
            keyword in clause
            for keyword in keywords
        ):
            detected.append(aspect)

    return detected


# ============================================================
# SENTIMEN PER KLAUSA
# ============================================================

def _has_term(clause, term):
    return re.search(rf"\b{re.escape(term)}\b", clause) is not None


def detect_sentiment(clause):
    positive_score = 0
    negative_score = 0

    for word in positive_words:
        if _has_term(clause, word):
            # Cek apakah kata positif didahului negasi (mis. "tidak bagus", "kurang nyaman")
            negated = any(
                re.search(rf"\b{neg}\s+{re.escape(word)}\b", clause)
                for neg in NEGATION_PREFIXES
            )
            if negated:
                negative_score += 1
            else:
                positive_score += 1

    for word in negative_words:
        if _has_term(clause, word):
            negated = any(
                re.search(rf"\b{neg}\s+{re.escape(word)}\b", clause)
                for neg in NEGATION_PREFIXES
            )
            if negated:
                positive_score += 1
            else:
                negative_score += 1

    # Frasa negasi umum di luar kamus positif (mis. "kurang maju")
    if re.search(r"\b(?:tidak|kurang)\s+maju\b", clause):
        negative_score += 1

    # Kalimat tanya tanpa keluhan negatif biasanya bersifat informatif (Netral)
    if "?" in clause and negative_score == 0:
        return "Netral"

    if positive_score > negative_score:
        return "Positif"
    elif negative_score > positive_score:
        return "Negatif"
    else:
        return "Netral"


# ============================================================
# ABSA ENGINE
# ============================================================

def analyze_absa(clean_text):
    """Analisis aspek + sentimen pada teks yang sudah dipreprocess."""
    clauses = split_clauses(clean_text)
    results = []

    for clause in clauses:
        aspects = detect_aspects(clause)
        sentiment = detect_sentiment(clause)

        for aspect in aspects:
            results.append({
                "Aspek": aspect,
                "Sentimen": sentiment,
                "Evidence": clause
            })

    return results
