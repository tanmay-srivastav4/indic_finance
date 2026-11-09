from . import ci, disc_single, disc_succ, disc_then_gst, emi, gst_add, gst_inc_base, loan_total_interest, si
from .base import Family, Params, Step

FAMILIES: dict[str, Family] = {
    m.FAMILY.id: m.FAMILY
    for m in (gst_add, disc_single, si, gst_inc_base, disc_succ, ci, emi, disc_then_gst, loan_total_interest)
}
TRAIN = [k for k, v in FAMILIES.items() if not v.held_out]
HELD_OUT = [k for k, v in FAMILIES.items() if v.held_out]

__all__ = ["FAMILIES", "HELD_OUT", "TRAIN", "Family", "Params", "Step"]
