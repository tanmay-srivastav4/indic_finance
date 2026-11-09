"""Hinglish (romanised Hindi + English terms) templates. Same placeholders as en.py.
Compounding frequency is in words (no digits), so the numeric gate's multiset check stays exact. Needs review."""

ITEMS = ["shirt", "laptop", "phone", "joote", "washing machine", "ghadi", "sofa", "cycle", "TV", "saree"]
FREQ = {1: "har saal", 2: "half-yearly", 4: "quarterly"}


def years(x: str) -> str:
    return f"{x} saal"


def months(x: str) -> str:
    return f"{x} mahine"


QUESTIONS = {
    "gst_add": [
        "{item} ka price GST se pehle {price} hai. GST {rate} hai toh final price kitna hoga?",
        "{item} ka base price {price} hai aur {rate} GST lagta hai. Total kitna dena padega?",
        "Restaurant ka bill tax se pehle {price} aaya. GST {rate} lagta hai. Total kitna pay karna hai?",
        "Price {price}, GST {rate}. Total amount kitna hai?",
        "{item} ka price {price} hai, GST alag se {rate}. GST ke saath kitna hua?",
    ],
    "disc_single": [
        "{item} ka MRP {mrp} hai aur shop {d} discount de rahi hai. Selling price kitna hoga?",
        "MRP {mrp}, discount {d}. Mujhe kitna dena hoga?",
        "Sale mein {item} pe {d} off hai, MRP {mrp} hai. Discount ke baad price kya hai?",
        "{mrp} ke marked price pe {d} discount ke baad {item} kitne ka padega?",
    ],
    "si": [
        "{P} pe {r} per annum ki dar se {t} ka simple interest kitna hoga?",
        "Maine {P} ek scheme mein dale jo {r} saalana simple interest deti hai. {t} mein kitna interest milega?",
        "{P} ke loan pe {r} p.a. se {t} ka simple interest batao.",
        "Ravi ne dost ko {P} udhaar diye {r} saalana simple interest pe. {t} baad usko kitna interest milega?",
    ],
    "gst_inc_base": [
        "{item} ki price {rate} GST ke saath {total} hai. GST se pehle price kya tha?",
        "Maine {item} ke liye {total} diye, isme {rate} GST included hai. Base price kitna tha?",
        "{total} ka bill {rate} GST inclusive hai. GST ke bina amount nikalo.",
        "{total} mein {rate} GST included hai. Base price kitna hai?",
    ],
    "disc_succ": [
        "{item} ka MRP {mrp} hai, pehle {d1} discount aur phir {d2} ka extra discount milta hai. Final price kya hoga?",
        "{item} ka MRP {mrp} hai aur {d1} aur {d2} ke successive discounts hain. Selling price nikalo.",
        "Shop {item} pe {d1} off deti hai (MRP {mrp}), aur checkout pe reduced price pe {d2} aur off. "
        "Kitna pay karna hoga?",
        "MRP {mrp}; pehla discount {d1}, phir discounted price pe {d2} aur. Final amount kitna hai?",
    ],
    "ci": [
        "{P} pe {r} per annum se {n} ka compound interest nikalo, interest {freq} compound hota hai.",
        "Maine {P} ki FD {r} p.a. pe karayi, interest {freq} compound hota hai. {n} mein kitna interest milega?",
        "{P} pe {n} ke liye {r} saalana rate se, {freq} compounding ke saath, compound interest kitna hoga?",
        "{P} ko {n} ke liye {r} annual interest pe deposit kiya, compounding {freq}. Kitna interest earn hoga "
        "(total amount nahi)?",
    ],
    "emi": [
        "{P} ke loan pe {r} saalana interest aur {n} ke tenure ke liye monthly EMI kitni hogi?",
        "Main {P} ka home loan {r} p.a. pe {n} ke liye le raha hoon. Meri EMI calculate karo.",
        "{P} ke car loan pe interest rate {r} per annum hai aur tenure {n}. Monthly installment kitni hogi?",
        "{r} saalana interest pe {P} ka personal loan {n} mein chukana hai. EMI kitni banegi?",
    ],
    "disc_then_gst": [
        "{item} ka MRP {mrp} hai. {d} discount ke baad {rate} GST lagta hai. Final price kya hoga?",
        "Shop {item} pe {d} off deti hai (MRP {mrp}), phir discounted price pe {rate} GST lagati hai. Kitna dena hoga?",
        "Marked price {mrp}, discount {d}, discounted amount pe GST {rate}. Bill ka total nikalo.",
        "{item} ka price {mrp} hai; {d} discount ke baad {rate} GST lagne pe total bill kitna hoga?",
    ],
    "loan_total_interest": [
        "Maine {P} ka loan {r} per annum pe {n} ke liye liya. Poore loan mein total kitna interest dena padega?",
        "{r} p.a. pe {n} ke liye {P} ke loan pe saari EMIs milakar total interest kitna hoga?",
        "{P} ka home loan {r} saalana interest pe {n} ke liye liya gaya. Total interest nikalo "
        "(total EMIs minus principal).",
        "{P} ko {r} saalana rate pe {n} ke liye udhaar lene pe total kitna interest dena padega?",
    ],
}

UNANSWERABLE = {
    "gst_add": {
        "rate": [
            "{item} ka price GST se pehle {price} hai. GST ke saath final price kitna hoga?",
            "{item} ka base price {price} hai. GST lagne ke baad total kitna dena padega?",
        ],
    },
    "disc_single": {
        "d": [
            "{item} ka MRP {mrp} hai aur sale chal rahi hai. Selling price kitna hoga?",
            "Sale mein {item} pe discount hai, MRP {mrp} hai. Discount ke baad price kya hai?",
        ],
    },
    "si": {
        "t": [
            "{P} pe {r} per annum ki dar se simple interest kitna hoga?",
            "Maine {P} ek scheme mein dale jo {r} saalana simple interest deti hai. Kitna interest milega?",
        ],
        "r": ["{P} ke loan pe {t} ka simple interest batao."],
    },
    "gst_inc_base": {
        "rate": [
            "Maine {item} ke liye {total} diye, isme GST included hai. Base price kitna tha?",
            "{total} ka bill GST inclusive hai. GST ke bina amount nikalo.",
        ],
    },
    "disc_succ": {
        "d2": [
            "{item} ka MRP {mrp} hai, pehle {d1} discount aur phir ek aur discount milta hai. Final price kya hoga?"
        ],
    },
    "ci": {
        "n": [
            "{P} pe {r} per annum se compound interest nikalo, interest {freq} compound hota hai.",
            "Maine {P} ki FD {r} p.a. pe karayi, interest {freq} compound hota hai. Kitna interest milega?",
        ],
        "r": ["{P} pe {n} ke liye, {freq} compounding ke saath, compound interest kitna hoga?"],
    },
    "emi": {
        "n": [
            "{P} ke loan pe {r} saalana interest ke liye monthly EMI kitni hogi?",
            "Main {P} ka home loan {r} p.a. pe le raha hoon. Meri EMI calculate karo.",
        ],
        "r": ["{P} ke loan pe {n} ke tenure ke liye monthly EMI kitni hogi?"],
    },
}

MISSING = {
    "rate": "GST rate",
    "d": "discount percentage",
    "d2": "doosra discount percentage",
    "r": "interest rate",
    "t": "time period",
    "n": "time period",
    ("emi", "n"): "loan tenure",
}
INSUFFICIENT_LINE = "Question mein {missing} nahi diya gaya hai, isliye answer calculate nahi ho sakta."

STEP_LABELS = {
    "gst_amount": "GST amount",
    "total": "Total price",
    "discount_amount": "Discount",
    "final_price": "Discount ke baad price",
    "yearly_interest": "Saal ka interest",
    "total_interest": "Total interest",
    "divisor": "1 + GST rate",
    "base_price": "GST se pehle price",
    "after_first_discount": "Pehle discount ke baad price",
    "after_second_discount": "Doosre discount ke baad price",
    "periods": "Compounding periods",
    "growth_factor": "Growth factor",
    "amount": "Maturity amount",
    "ci_interest": "Compound interest",
    "monthly_rate": "Monthly interest rate",
    "emi": "EMI",
    "discounted_price": "Discount ke baad price",
    "total_paid": "Total paid amount",
}
