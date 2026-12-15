"""Write digits as Arabic words before speech synthesis: voices read raw digits unclearly.

Only the spoken text changes; the message still carries the digits. Covers room numbers,
prices, counts and clock times, not the whole of Arabic number grammar.
"""
import re

ONES = ["صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة",
        "أحد عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر", "خمسة عشر", "ستة عشر", "سبعة عشر",
        "ثمانية عشر", "تسعة عشر"]
TENS = {2: "عشرون", 3: "ثلاثون", 4: "أربعون", 5: "خمسون", 6: "ستون", 7: "سبعون", 8: "ثمانون", 9: "تسعون"}
HUNDREDS = ["", "مئة", "مئتان", "ثلاثمئة", "أربعمئة", "خمسمئة", "ستمئة", "سبعمئة", "ثمانمئة", "تسعمئة"]
HOURS = ["الثانية عشرة", "الواحدة", "الثانية", "الثالثة", "الرابعة", "الخامسة", "السادسة", "السابعة",
         "الثامنة", "التاسعة", "العاشرة", "الحادية عشرة"]
# 3-10 drop the ending before a feminine noun: خمس دقائق, but خمسة جنيهات.
FEMININE_NOUNS = ("دقائق", "ساعات", "ثوان", "ليال", "سنوات", "غرف", "سيارات", "مرات")
FEMININE = {3: "ثلاث", 4: "أربع", 5: "خمس", 6: "ست", 7: "سبع", 8: "ثماني", 9: "تسع", 10: "عشر"}


def words(n: int) -> str:
    """0 to 99999."""
    if n < 20:
        return ONES[n]
    if n < 100:
        tens, one = divmod(n, 10)
        return f"{ONES[one]} و{TENS[tens]}" if one else TENS[tens]
    if n < 1000:
        head, rest = HUNDREDS[n // 100], n % 100
    else:
        thousands, rest = divmod(n, 1000)
        if thousands == 1:
            head = "ألف"
        elif thousands == 2:
            head = "ألفان"
        elif thousands <= 10:
            head = f"{ONES[thousands]} آلاف"
        else:
            head = f"{words(thousands)} ألف"
    return f"{head} و{words(rest)}" if rest else head


def _number(digits: str) -> str:
    # Long or zero-led strings are phone or code numbers: read digit by digit.
    if len(digits) > 5 or (len(digits) > 1 and int(digits[0]) == 0):
        return " ".join(ONES[int(d)] for d in digits)
    return words(int(digits))


def _clock(match: re.Match) -> str:
    hour, minute = int(match[2]), int(match[3] or 0)
    if hour > 23 or minute > 59:
        return match[0]
    spoken = HOURS[hour % 12]
    if minute == 30:
        spoken += " والنصف"
    elif minute == 15:
        spoken += " والربع"
    elif minute:
        spoken += f" و{words(minute)} دقيقة"
    return f"{match[1]} {spoken}"


def _counted(match: re.Match) -> str:
    n = int(match[1])
    spoken = FEMININE[n] if n in FEMININE else _number(match[1])
    return f"{spoken} {match[2]}"


def spell_numbers(text: str) -> str:
    text = re.sub(r"(?<=\d)[,٬](?=\d{3})", "", text)  # 1,000
    text = re.sub(r"(الساعة)\s+(\d{1,2})(?::(\d{2}))?(?!\d)", _clock, text)
    text = re.sub(rf"(?<!\d)(\d{{1,2}})\s+({'|'.join(FEMININE_NOUNS)})", _counted, text)
    text = re.sub(r"(\d+)[.٫](\d+)", lambda m: f"{_number(m[1])} فاصلة {_number(m[2])}", text)
    text = re.sub(r"(\d+)\s*[%٪]", lambda m: f"{_number(m[1])} بالمئة", text)
    return re.sub(r"\d+", lambda m: f" {_number(m[0])} ", text).replace("  ", " ").strip()
