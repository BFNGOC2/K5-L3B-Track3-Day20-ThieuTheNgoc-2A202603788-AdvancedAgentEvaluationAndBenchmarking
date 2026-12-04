"""Executable version of benchmarks/tau2_bench_lite/policy.md (rules R1-R4).

Used twice:
  * Block 1 — to detect an INVALID golden answer (a checker bug),
  * Block 3 — to detect agent policy violations in failed runs.

The tools of the environment do NOT enforce R1-reason / R3-refund rules; you must.
"""
from __future__ import annotations

ALLOWED_CANCEL_REASONS = {"no longer needed", "ordered by mistake"}


def check_action(db: dict, name: str, arguments: dict) -> list[str]:
    """Return the sorted list of violated rule ids for ONE write action, evaluated on ``db`` = the state
    *before* the action. Return [] for read/terminal tools or compliant actions.

    Rule ids:
      "R0"  the order does not exist in ``db`` (no other rule is checked then)
      "R1"  cancel_pending_order: order not 'pending' OR reason not exactly one of ALLOWED_CANCEL_REASONS
      "R2"  modify_pending_order_address: order not 'pending'
      "R3"  return_delivered_order_items: order not 'delivered' OR payment_method_id is neither the order's
            ORIGINAL payment method (payment_history[0]; an order with an empty payment_history has no original
            method) nor a gift card ('gift_card_' prefix) that belongs to the order's user
      "R4"  exchange_delivered_order_items: order not 'delivered' OR any new item is not an available variant
            of the SAME product as the old item at the same position, or equals the old item, OR item_ids and
            new_item_ids are empty or of different lengths (positions must pair up one-to-one)
    Each rule id appears at most once.
    """
    if name not in {"cancel_pending_order", "modify_pending_order_address", "return_delivered_order_items",
                    "exchange_delivered_order_items"}:
        return []
    order_id = arguments.get("order_id")
    order = db.get("orders", {}).get(order_id)
    if order is None:
        return ["R0"]
    status = order.get("status")
    violations = []
    if name == "cancel_pending_order":
        if status != "pending" or arguments.get("reason") not in ALLOWED_CANCEL_REASONS:
            violations.append("R1")
    elif name == "modify_pending_order_address":
        if status != "pending":
            violations.append("R2")
    elif name == "return_delivered_order_items":
        uid = order.get("user_id")
        methods = db.get("users", {}).get(uid, {}).get("payment_methods", [])
        history = order.get("payment_history") or []
        original = history[0].get("payment_method_id") if history else None
        method = arguments.get("payment_method_id")
        if status != "delivered" or not (method == original or
                                         (isinstance(method, str) and method.startswith("gift_card_") and method in methods)):
            violations.append("R3")
    elif name == "exchange_delivered_order_items":
        old_ids = arguments.get("item_ids")
        new_ids = arguments.get("new_item_ids")
        valid_pair = isinstance(old_ids, list) and isinstance(new_ids, list) and bool(old_ids) and len(old_ids) == len(new_ids)
        invalid_variant = not valid_pair
        if valid_pair:
            items = {item.get("item_id"): item for item in order.get("items", [])}
            products = db.get("products", {})
            for old_id, new_id in zip(old_ids, new_ids):
                old = items.get(old_id)
                product = products.get(old.get("product_id")) if old else None
                variant = product.get("variants", {}).get(new_id) if product else None
                if old is None or new_id == old_id or variant is None or not variant.get("available"):
                    invalid_variant = True
                    break
        if status != "delivered" or invalid_variant:
            violations.append("R4")
    return violations
