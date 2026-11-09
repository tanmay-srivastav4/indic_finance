"""English templates. Placeholders are param names; amounts/percents/durations arrive pre-formatted.
{item} is a random item; {freq} is the compounding frequency word; {t}/{n} include their unit ("3 years")."""

ITEMS = ["shirt", "laptop", "phone", "pair of shoes", "washing machine", "watch", "sofa", "bicycle", "TV", "saree"]
FREQ = {1: "annually", 2: "half-yearly", 4: "quarterly"}


def years(x: str) -> str:
    return f"{x} year" if x == "1" else f"{x} years"


def months(x: str) -> str:
    return f"{x} months"


QUESTIONS = {
    "gst_add": [
        "A {item} costs {price} before GST. If GST is {rate}, what is the final price?",
        "The base price of a {item} is {price} and {rate} GST applies. How much will I pay in total?",
        "I bought a {item} for {price} excluding GST. With GST at {rate}, what is the price including GST?",
        "A restaurant bill comes to {price} before tax. GST is charged at {rate}. What is the total payable?",
        "Price {price}, GST {rate}. What is the total amount?",
    ],
    "disc_single": [
        "A {item} has an MRP of {mrp}. The shop gives a {d} discount. What is the selling price?",
        "MRP {mrp}, discount {d}. How much do I pay?",
        "During a sale, a {item} marked at {mrp} is offered at {d} off. What is the price after discount?",
        "What will a {item} cost after a {d} discount on its marked price of {mrp}?",
    ],
    "si": [
        "Find the simple interest on {P} at {r} per annum for {t}.",
        "I deposit {P} in a scheme paying {r} simple interest per year. How much interest will I earn in {t}?",
        "What is the simple interest on a loan of {P} at {r} p.a. for {t}?",
        "Ravi lends {P} to a friend at {r} simple interest per year. How much interest does he get after {t}?",
    ],
    "gst_inc_base": [
        "The price of a {item} including {rate} GST is {total}. What is the price before GST?",
        "I paid {total} for a {item}, and this includes GST at {rate}. What was the base price?",
        "A bill of {total} is inclusive of {rate} GST. Find the amount excluding GST.",
        "{total} is the GST-inclusive price of a {item} ({rate} GST). What is the price without GST?",
    ],
    "disc_succ": [
        "A {item} with MRP {mrp} gets a {d1} discount, followed by a further {d2} discount. What is the final price?",
        "Successive discounts of {d1} and {d2} are given on a {item} marked at {mrp}. Find the selling price.",
        "The shop offers {d1} off on a {item} priced {mrp}, and an extra {d2} off the reduced price at checkout. "
        "How much do I pay?",
        "MRP {mrp}; first discount {d1}, then another {d2} on the discounted price. What is the final amount?",
    ],
    "ci": [
        "Find the compound interest on {P} at {r} per annum for {n}, compounded {freq}.",
        "I invest {P} in a fixed deposit at {r} p.a., compounded {freq}. How much interest will I earn in {n}?",
        "What is the compound interest earned on {P} for {n} at {r} per year, compounded {freq}?",
        "{P} is deposited for {n} at {r} annual interest compounded {freq}. Find the interest earned "
        "(not the total amount).",
    ],
    "emi": [
        "What is the monthly EMI on a loan of {P} at {r} annual interest for {n}?",
        "I am taking a home loan of {P} at {r} p.a. for a tenure of {n}. Calculate my EMI.",
        "A car loan of {P} has an interest rate of {r} per annum and a tenure of {n}. What will the monthly "
        "instalment be?",
        "Calculate the EMI for a {P} personal loan at {r} yearly interest, repaid over {n}.",
    ],
    "disc_then_gst": [
        "A {item} has an MRP of {mrp}. After a {d} discount, GST of {rate} is added. What is the final price?",
        "The shop gives {d} off on a {item} priced {mrp}, then charges {rate} GST on the discounted price. "
        "How much do I pay?",
        "Marked price {mrp}, discount {d}, GST {rate} on the discounted amount. Find the bill total.",
        "What is the final bill for a {item} priced at {mrp} with a {d} discount and {rate} GST applied after "
        "the discount?",
    ],
    "loan_total_interest": [
        "I take a loan of {P} at {r} per annum for {n}. How much total interest will I pay over the loan?",
        "For a {P} loan at {r} p.a. over {n}, what is the total interest paid across all EMIs?",
        "A home loan of {P} is taken at {r} annual interest for {n}. Find the total interest paid "
        "(total EMIs minus principal).",
        "How much interest in total does a borrower pay on {P} borrowed at {r} yearly for {n}?",
    ],
}

# Unanswerable variants: family -> missing param -> templates (that param never appears).
UNANSWERABLE = {
    "gst_add": {
        "rate": [
            "A {item} costs {price} before GST. What is the final price including GST?",
            "The base price of a {item} is {price}. How much will I pay after adding GST?",
        ],
    },
    "disc_single": {
        "d": [
            "A {item} has an MRP of {mrp} and is on sale. What is the selling price?",
            "During a sale, a {item} marked at {mrp} is offered at a discount. What is the price after discount?",
        ],
    },
    "si": {
        "t": [
            "Find the simple interest on {P} at {r} per annum.",
            "I deposit {P} in a scheme paying {r} simple interest per year. How much interest will I earn?",
        ],
        "r": ["What is the simple interest on a loan of {P} for {t}?"],
    },
    "gst_inc_base": {
        "rate": [
            "I paid {total} for a {item}, including GST. What was the price before GST?",
            "A bill of {total} is inclusive of GST. Find the amount excluding GST.",
        ],
    },
    "disc_succ": {
        "d2": [
            "A {item} with MRP {mrp} gets a {d1} discount, followed by a further discount. What is the final price?",
        ],
    },
    "ci": {
        "n": [
            "Find the compound interest on {P} at {r} per annum, compounded {freq}.",
            "I invest {P} in a fixed deposit at {r} p.a., compounded {freq}. How much interest will I earn?",
        ],
        "r": ["What is the compound interest earned on {P} for {n}, compounded {freq}?"],
    },
    "emi": {
        "n": [
            "What is the monthly EMI on a loan of {P} at {r} annual interest?",
            "I am taking a home loan of {P} at {r} p.a. Calculate my EMI.",
        ],
        "r": ["What is the monthly EMI on a loan of {P} for {n}?"],
    },
}

MISSING = {
    "rate": "the GST rate",
    "d": "the discount percentage",
    "d2": "the second discount percentage",
    "r": "the interest rate",
    "t": "the time period",
    "n": "the time period",
    ("emi", "n"): "the loan tenure",
}
INSUFFICIENT_LINE = "The question does not give {missing}, so the answer cannot be calculated."

STEP_LABELS = {
    "gst_amount": "GST amount",
    "total": "Total price",
    "discount_amount": "Discount",
    "final_price": "Price after discount",
    "yearly_interest": "Interest per year",
    "total_interest": "Total interest",
    "divisor": "1 + GST rate",
    "base_price": "Price before GST",
    "after_first_discount": "Price after first discount",
    "after_second_discount": "Price after second discount",
    "periods": "Number of compounding periods",
    "growth_factor": "Growth factor",
    "amount": "Maturity amount",
    "ci_interest": "Compound interest",
    "monthly_rate": "Monthly interest rate",
    "emi": "EMI",
    "discounted_price": "Discounted price",
    "total_paid": "Total amount paid",
}
