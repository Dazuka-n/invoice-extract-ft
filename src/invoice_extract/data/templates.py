"""Plain-text invoice layouts rendered from a gold ``Invoice``.

Rendering the text locally from the gold JSON (instead of asking the LLM for both) makes
text/gold consistency true by construction and halves the generation cost: ADR-003. Each
renderer is a pure function of ``(invoice, rng)``; the rng only picks labels, date formats
and spacing so one gold record can appear in many surface forms.

Run ``python -m invoice_extract.data.templates`` to print one sample (smoke test).
"""

import random
from collections.abc import Callable
from datetime import date
from decimal import Decimal

from invoice_extract.data.noise import add_ocr_noise
from invoice_extract.domain.schema import Currency, Invoice, LineItem, Party

Renderer = Callable[[Invoice, random.Random], str]

_SYMBOL = {Currency.INR: "Rs.", Currency.USD: "$", Currency.EUR: "EUR", Currency.GBP: "GBP"}
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _money(x: Decimal, cur: Currency, style: str = "prefix") -> str:
    if style == "eu":  # 1.234,56 EUR
        body = f"{x:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
        return f"{body} {_SYMBOL[cur]}"
    if style == "code":  # USD 1,234.56
        return f"{cur.value} {x:,.2f}"
    if style == "bare":
        return f"{x:,.2f}"
    return f"{_SYMBOL[cur]}{x:,.2f}"  # $1,234.56 / Rs.1,234.56


def _fmt_date(d: date, style: str) -> str:
    if style == "iso":
        return d.isoformat()
    if style == "dmy":
        return d.strftime("%d/%m/%Y")
    if style == "mdy":
        return d.strftime("%m/%d/%Y")
    if style == "dots":
        return d.strftime("%d.%m.%Y")
    if style == "long":
        return f"{d.day} {_MONTHS[d.month - 1]} {d.year}"
    return f"{_MONTHS[d.month - 1]} {d.day}, {d.year}"  # "mon"


def _party(p: Party, tax_label: str) -> list[str]:
    lines = [p.name]
    if p.address:
        lines.extend(p.address.split(", "))
    if p.tax_id:
        lines.append(f"{tax_label}: {p.tax_id}")
    return lines


def _rows(
    items: tuple[LineItem, ...], cur: Currency, money_style: str, widths: tuple[int, ...]
) -> list[str]:
    w_desc, w_qty, w_rate, w_amt = widths
    out = []
    for n, li in enumerate(items, 1):
        desc = li.description[: w_desc - 1]
        out.append(
            f"{n:<3}{desc:<{w_desc}}{li.quantity.normalize():>{w_qty}}"
            f"{_money(li.unit_price, cur, money_style):>{w_rate}}"
            f"{_money(li.amount, cur, money_style):>{w_amt}}"
        )
    return out


def _indian_gst(inv: Invoice, rng: random.Random) -> str:
    cur, ms = inv.currency, "prefix"
    half = (inv.tax_amount / 2).quantize(Decimal("0.01"))
    rest = inv.tax_amount - half
    ds = rng.choice(["dmy", "long"])
    lines = [
        rng.choice(["TAX INVOICE", "GST TAX INVOICE", "Tax Invoice (Original for Recipient)"]),
        "",
        *_party(inv.vendor, "GSTIN"),
        "",
        f"Invoice No: {inv.invoice_number}        Invoice Date: {_fmt_date(inv.invoice_date, ds)}",
    ]
    if inv.due_date:
        lines.append(f"Due Date: {_fmt_date(inv.due_date, ds)}")
    lines += [
        "",
        rng.choice(["Bill To:", "Details of Receiver (Billed to):"]),
        *_party(inv.customer, "GSTIN"),
        "",
    ]
    lines.append(
        f"{'#':<3}{'Description of Goods/Services':<40}{'Qty':>8}{'Rate':>16}{'Amount':>16}"
    )
    lines.append("-" * 83)
    lines += _rows(inv.line_items, cur, ms, (40, 8, 16, 16))
    lines.append("-" * 83)
    lines.append(f"{'Taxable Value':>67}{_money(inv.subtotal, cur, ms):>16}")
    lines.append(f"{'CGST':>67}{_money(half, cur, ms):>16}")
    lines.append(f"{'SGST':>67}{_money(rest, cur, ms):>16}")
    lines.append(f"{'Grand Total':>67}{_money(inv.total, cur, ms):>16}")
    lines += [
        "",
        rng.choice(
            [
                "E. & O.E.",
                "Subject to Mumbai jurisdiction.",
                "This is a computer generated invoice.",
            ]
        ),
    ]
    return "\n".join(lines)


def _us_services(inv: Invoice, rng: random.Random) -> str:
    cur, ms = inv.currency, "prefix"
    ds = rng.choice(["mdy", "mon"])
    num_label = rng.choice(["Invoice #", "Invoice Number", "INVOICE NO."])
    lines = [
        "INVOICE",
        "",
        *_party(inv.vendor, rng.choice(["EIN", "Tax ID"])),
        "",
        f"{num_label}: {inv.invoice_number}",
        f"Date: {_fmt_date(inv.invoice_date, ds)}",
    ]
    if inv.due_date:
        due_label = rng.choice(["Due Date", "Payment Due", "Terms: Net, due"])
        lines.append(f"{due_label}: {_fmt_date(inv.due_date, ds)}")
    lines += ["", "BILL TO", *_party(inv.customer, "Tax ID"), ""]
    lines.append(f"{'':<3}{'DESCRIPTION':<44}{'QTY':>6}{'RATE':>14}{'AMOUNT':>14}")
    lines += _rows(inv.line_items, cur, ms, (44, 6, 14, 14))
    lines += [
        "",
        f"{'Subtotal':>67}{_money(inv.subtotal, cur, ms):>14}",
        f"{rng.choice(['Sales Tax', 'Tax']):>67}{_money(inv.tax_amount, cur, ms):>14}",
        f"{rng.choice(['TOTAL DUE', 'Balance Due', 'Total']):>67}{_money(inv.total, cur, ms):>14}",
        "",
        rng.choice(
            [
                "Thank you for your business.",
                "Please remit payment to the address above.",
                "Questions? billing@vendor.example",
            ]
        ),
    ]
    return "\n".join(lines)


def _eu_vat(inv: Invoice, rng: random.Random) -> str:
    cur, ms = inv.currency, "eu"
    ds = rng.choice(["dots", "iso"])
    lines = [
        rng.choice(["RECHNUNG / INVOICE", "FACTURE", "INVOICE"]),
        "",
        *_party(inv.vendor, rng.choice(["VAT ID", "USt-IdNr.", "TVA"])),
        "",
        f"Invoice No.   {inv.invoice_number}",
        f"Invoice date  {_fmt_date(inv.invoice_date, ds)}",
    ]
    if inv.due_date:
        lines.append(f"Payable by    {_fmt_date(inv.due_date, ds)}")
    lines += ["", "Customer:", *_party(inv.customer, "VAT ID"), ""]
    lines.append(f"{'Pos':<3}{'Description':<40}{'Qty':>6}{'Unit price':>18}{'Net amount':>18}")
    lines += _rows(inv.line_items, cur, ms, (40, 6, 18, 18))
    lines += [
        "",
        f"{'Net total':>67}{_money(inv.subtotal, cur, ms):>18}",
        f"{'VAT':>67}{_money(inv.tax_amount, cur, ms):>18}",
        f"{'Gross total':>67}{_money(inv.total, cur, ms):>18}",
        "",
        rng.choice(
            [
                "Reverse charge does not apply.",
                "Payment by bank transfer within the stated term.",
                "Vielen Dank fuer Ihren Auftrag.",
            ]
        ),
    ]
    return "\n".join(lines)


def _uk(inv: Invoice, rng: random.Random) -> str:
    cur, ms = inv.currency, "prefix"
    ds = rng.choice(["dmy", "long"])
    lines = [
        "INVOICE",
        "",
        *_party(inv.vendor, "VAT Reg No"),
        "",
        f"Invoice number: {inv.invoice_number}",
        f"Invoice date:   {_fmt_date(inv.invoice_date, ds)}",
    ]
    if inv.due_date:
        lines.append(f"Payment due:    {_fmt_date(inv.due_date, ds)}")
    lines += ["", "Invoice to:", *_party(inv.customer, "VAT Reg No"), ""]
    lines.append(f"{'':<3}{'Description':<44}{'Qty':>6}{'Unit':>14}{'Total':>14}")
    lines += _rows(inv.line_items, cur, ms, (44, 6, 14, 14))
    lines += [
        "",
        f"{'Net total':>67}{_money(inv.subtotal, cur, ms):>14}",
        f"{'VAT':>67}{_money(inv.tax_amount, cur, ms):>14}",
        f"{'Amount due':>67}{_money(inv.total, cur, ms):>14}",
        "",
        rng.choice(
            [
                "Please quote the invoice number with your payment.",
                "Registered in England and Wales.",
                "Payment terms: 30 days.",
            ]
        ),
    ]
    return "\n".join(lines)


def _proforma(inv: Invoice, rng: random.Random) -> str:
    cur, ms = inv.currency, "code"
    ds = rng.choice(["iso", "long"])
    lines = [
        rng.choice(
            ["PRO FORMA INVOICE", "PROFORMA INVOICE", "Pro-Forma Invoice (not a tax invoice)"]
        ),
        "",
        f"Reference: {inv.invoice_number}",
        f"Issued: {_fmt_date(inv.invoice_date, ds)}",
    ]
    if inv.due_date:
        lines.append(f"Valid until / payment by: {_fmt_date(inv.due_date, ds)}")
    lines += [
        "",
        "Seller:",
        *_party(inv.vendor, "Tax ID"),
        "",
        "Buyer:",
        *_party(inv.customer, "Tax ID"),
        "",
    ]
    for n, li in enumerate(inv.line_items, 1):
        lines.append(f"{n}. {li.description}")
        unit, amount = _money(li.unit_price, cur, ms), _money(li.amount, cur, ms)
        lines.append(f"     {li.quantity.normalize()} x {unit} = {amount}")
    lines += [
        "",
        f"Subtotal:        {_money(inv.subtotal, cur, ms)}",
        f"Estimated tax:   {_money(inv.tax_amount, cur, ms)}",
        f"Total payable:   {_money(inv.total, cur, ms)}",
        "",
        "Goods/services will be released on receipt of payment.",
    ]
    return "\n".join(lines)


def _ocr_noisy(inv: Invoice, rng: random.Random) -> str:
    # A clean layout, then what a bad scan does to it: lost alignment, extra breaks, confusables.
    base = rng.choice([_us_services, _uk, _indian_gst])(inv, rng)
    broken = []
    for line in base.splitlines():
        collapsed = " ".join(line.split())  # column alignment never survives OCR
        if len(collapsed) > 50 and rng.random() < 0.4:
            cut = collapsed.rfind(" ", 0, len(collapsed) // 2)
            broken += [collapsed[:cut], collapsed[cut + 1 :]]
        else:
            broken.append(collapsed)
    anchors = (inv.invoice_number, f"{inv.total:,.2f}", inv.vendor.name)
    return add_ocr_noise("\n".join(broken), rng, rate=0.015, protect=anchors)


def _table_heavy(inv: Invoice, rng: random.Random) -> str:
    cur, ms = inv.currency, "bare"
    ds = "iso"
    sep = "+-----+" + "-" * 42 + "+" + "-" * 10 + "+" + "-" * 16 + "+" + "-" * 16 + "+"
    due = _fmt_date(inv.due_date, ds) if inv.due_date else "on receipt"
    blank = f"| {'':<3} | {{}} | {'':>8} | {'':>14} | {{}} |"  # label, amount cells filled later
    lines = [
        f"| INVOICE {inv.invoice_number:<30} | DATE {_fmt_date(inv.invoice_date, ds)} "
        f"| DUE {due:<10} |",
        "",
        f"| SELLER: {inv.vendor.name:<40} | BUYER: {inv.customer.name:<40} |",
        f"| {inv.vendor.address or '':<48} | {inv.customer.address or '':<47} |",
        f"| TAX ID: {inv.vendor.tax_id or '-':<40} | TAX ID: {inv.customer.tax_id or '-':<39} |",
        "",
        f"| CURRENCY: {inv.currency.value} |",
        "",
        sep,
        f"| {'No.':<3} | {'Item / Service description':<40} | {'Quantity':>8} "
        f"| {'Unit price':>14} | {'Line amount':>14} |",
        sep,
    ]
    for n, li in enumerate(inv.line_items, 1):
        desc = li.description
        first, rest = desc[:40], desc[40:]
        lines.append(
            f"| {n:<3} | {first:<40} | {li.quantity.normalize():>8} "
            f"| {_money(li.unit_price, cur, ms):>14} | {_money(li.amount, cur, ms):>14} |"
        )
        while rest:
            lines.append(blank.format(f"{rest[:40]:<40}", f"{'':>14}"))
            rest = rest[40:]
    lines += [
        sep,
        blank.format(f"{'SUBTOTAL':<40}", f"{_money(inv.subtotal, cur, ms):>14}"),
        blank.format(
            f"{rng.choice(['TAX', 'VAT', 'GST']):<40}", f"{_money(inv.tax_amount, cur, ms):>14}"
        ),
        blank.format(f"{'TOTAL':<40}", f"{_money(inv.total, cur, ms):>14}"),
        sep,
    ]
    return "\n".join(lines)


def _minimal_receipt(inv: Invoice, rng: random.Random) -> str:
    cur, ms = inv.currency, "bare"
    lines = [inv.vendor.name.upper()]
    if inv.vendor.tax_id:
        lines.append(f"Tax# {inv.vendor.tax_id}")
    lines += [
        f"#{inv.invoice_number}  {_fmt_date(inv.invoice_date, rng.choice(['dmy', 'iso']))}",
        f"To: {inv.customer.name}",
        "",
    ]
    for li in inv.line_items:
        unit, amount = _money(li.unit_price, cur, ms), _money(li.amount, cur, ms)
        lines.append(f"{li.description[:26]:<26} {li.quantity.normalize()}@{unit}  {amount}")
    lines += [
        "",
        f"SUB   {_money(inv.subtotal, cur, ms)} {cur.value}",
        f"TAX   {_money(inv.tax_amount, cur, ms)}",
        f"TOTAL {_money(inv.total, cur, ms)}",
    ]
    if inv.due_date:
        lines.append(f"Pay by {_fmt_date(inv.due_date, 'iso')}")
    return "\n".join(lines)


TEMPLATES: dict[str, Renderer] = {
    "indian_gst": _indian_gst,
    "us_services": _us_services,
    "eu_vat": _eu_vat,
    "uk": _uk,
    "proforma": _proforma,
    "ocr_noisy": _ocr_noisy,
    "table_heavy": _table_heavy,
    "minimal_receipt": _minimal_receipt,
}


def render(template: str, invoice: Invoice, rng: random.Random) -> str:
    """Render ``invoice`` with the named template. Deterministic for a given rng state."""
    return TEMPLATES[template](invoice, rng)


SAMPLE_INVOICE = Invoice(
    invoice_number="INV-2024-0117",
    invoice_date=date(2024, 3, 15),
    due_date=date(2024, 4, 14),
    currency=Currency.INR,
    vendor=Party(
        name="Meridian Tech Solutions Pvt Ltd",
        address="4th Floor, Prestige Towers, Bengaluru 560001",
        tax_id="29AABCM1234F1Z5",
    ),
    customer=Party(
        name="Ganga Retail LLP", address="12 MG Road, Pune 411001", tax_id="27AAGFG5678K1ZQ"
    ),
    line_items=(
        LineItem(
            description="Cloud hosting - March 2024",
            quantity=Decimal("1"),
            unit_price=Decimal("45000.00"),
            amount=Decimal("45000.00"),
        ),
        LineItem(
            description="Support hours",
            quantity=Decimal("12.5"),
            unit_price=Decimal("2400.00"),
            amount=Decimal("30000.00"),
        ),
    ),
    subtotal=Decimal("75000.00"),
    tax_amount=Decimal("13500.00"),
    total=Decimal("88500.00"),
)

if __name__ == "__main__":
    rng = random.Random(0)
    for name in TEMPLATES:
        print(f"===== {name} =====")
        print(render(name, SAMPLE_INVOICE, rng))
        print()
